# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Streaming Transformer building blocks for PyTorch / CUDA.

Matches the exact numerics of ``sequence_layers`` + ``magenta_rt.mlx.transformer``
while using fixed-shape rolling KV caches that are 100% compatible with
``torch.cuda.CUDAGraph`` capture and replay (zero dynamic allocations or
host-device syncs inside ``step()``).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
  import magenta_rt_cuda as _cuda_ops
except ImportError:
  _cuda_ops = None


# 1.0 / softplus(0.0) = 1.0 / ln(2) — matches sequence_layers.jax.attention.common
_R_SOFTPLUS_0 = 1.442695041


class RMSNorm(nn.Module):
  """T5-style RMSNormalization matching ``sequence_layers.RMSNormalization``."""

  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if _cuda_ops is not None and x.is_cuda and x.dtype == torch.float32:
      magentart_ns = getattr(torch.ops, "magentart", None)
      if magentart_ns is not None and hasattr(magentart_ns, "rmsnorm"):
        return magentart_ns.rmsnorm(x, self.scale, self.eps)
      if hasattr(_cuda_ops, "rmsnorm"):
        return _cuda_ops.rmsnorm(x, self.scale, self.eps)
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    y = x_f32 * rms * self.scale.to(torch.float32)
    return y.to(orig_dtype)


class Fp32LayerNorm(nn.Module):
  """LayerNormalization computed in float32 matching ``Fp32LayerNormalization``."""

  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
    self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    y = F.layer_norm(
        x.to(torch.float32),
        (x.shape[-1],),
        self.scale.to(torch.float32),
        self.bias.to(torch.float32),
        self.eps,
    )
    return y.to(orig_dtype)


class MultiChannelEmbedding(nn.Module):
  """Multi-channel token embedding matching ``magenta_rt.mlx.transformer.MultiChannelEmbedding``."""

  def __init__(
      self,
      num_embeddings_per_channel: Sequence[int],
      dimension: int,
      num_reserved_embeddings: int = 0,
      round_to_128: bool = True,
      reduce_mean: bool = True,
  ):
    super().__init__()
    self.num_channels = len(num_embeddings_per_channel)
    self.dimension = dimension
    self.num_reserved_embeddings = num_reserved_embeddings
    self.reduce_mean = reduce_mean

    total = num_reserved_embeddings + sum(num_embeddings_per_channel)
    if round_to_128:
      total = ((total + 127) // 128) * 128

    self.embedding = nn.Parameter(torch.zeros(total, dimension, dtype=torch.float32))

    offsets = [0]
    for n in num_embeddings_per_channel[:-1]:
      offsets.append(offsets[-1] + n)
    self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Embeds ``x`` of shape ``[B, T, C]`` -> ``[B, T, D]`` (if reduce_mean)."""
    idx = x.to(torch.long)
    offsets = self.offsets.view(1, 1, -1)
    if self.num_reserved_embeddings > 0:
      eff_offsets = torch.where(
          idx < self.num_reserved_embeddings,
          torch.zeros_like(offsets),
          offsets,
      )
    else:
      eff_offsets = offsets
    emb = F.embedding(idx + eff_offsets, self.embedding)
    if self.reduce_mean:
      emb = emb.to(torch.float32).mean(dim=-2).to(emb.dtype)
    return emb


@dataclasses.dataclass
class KVCache:
  """Fixed-shape rolling KV cache for CUDA-Graph-safe streaming attention.

  Shapes:
    k:    ``[B, max_past_horizon, H, D_h]``
    v:    ``[B, max_past_horizon, H, D_h]``
    mask: ``[B, max_past_horizon]`` (bool, True = valid cached position)
    pos:  ``[1]`` int64 (current timestep counter, used when RoPE is enabled)
  """

  k: torch.Tensor
  v: torch.Tensor
  mask: torch.Tensor
  pos: torch.Tensor

  def clone(self) -> "KVCache":
    return KVCache(
        k=self.k.clone(),
        v=self.v.clone(),
        mask=self.mask.clone(),
        pos=self.pos.clone(),
    )

  def copy_(self, other: "KVCache") -> None:
    if self.k.data_ptr() != other.k.data_ptr():
      self.k.copy_(other.k)
    if self.v.data_ptr() != other.v.data_ptr():
      self.v.copy_(other.v)
    if self.mask.data_ptr() != other.mask.data_ptr():
      self.mask.copy_(other.mask)
    if self.pos.data_ptr() != other.pos.data_ptr():
      self.pos.copy_(other.pos)


def _apply_rope_step(
    x: torch.Tensor,
    pos: torch.Tensor,
    max_wavelength: float = 10000.0,
) -> torch.Tensor:
  """Applies Rotary Positional Encoding to ``x`` of shape ``[B, T, H, D_h]``."""
  D_h = x.shape[-1]
  half = D_h // 2
  device = x.device
  freq_exponents = (2.0 / D_h) * torch.arange(half, device=device, dtype=torch.float32)
  timescale = max_wavelength ** freq_exponents
  T = x.shape[1]
  positions = (pos.to(torch.float32) + torch.arange(T, device=device, dtype=torch.float32))
  radians = positions.view(1, T, 1, 1) / timescale.view(1, 1, 1, half)
  sin = torch.sin(radians)
  cos = torch.cos(radians)
  x_f32 = x.to(torch.float32)
  x1, x2 = x_f32[..., :half], x_f32[..., half:]
  out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
  return out.to(x.dtype)


class StreamingAttentionResidual(nn.Module):
  """Pre/post-RMSNorm residual streaming local self- or cross-attention.

  Matches ``SLSelfAttention`` / ``SLStreamingCrossAttention`` in
  ``magenta_rt.mlx.transformer``.
  """

  def __init__(
      self,
      model_dim: int,
      num_heads: int,
      dim_per_head: int,
      max_past_horizon: int,
      is_cross_attention: bool = False,
      kv_input_dim: int | None = None,
      per_dim_scale: bool = True,
      use_rope: bool = False,
      num_sink_embeddings: int = 0,
      use_sink_scalars: bool = False,
      logits_soft_cap: float | None = None,
      zero_fully_masked: bool = False,
      use_bias: bool = False,
      distance_aware_dropout_rate: float | None = None,
      distance_aware_dropout_alpha: float | None = None,
  ):
    super().__init__()
    self.model_dim = model_dim
    self.num_heads = num_heads
    self.dim_per_head = dim_per_head
    self.max_past_horizon = max_past_horizon
    self.is_cross_attention = is_cross_attention
    self.kv_input_dim = kv_input_dim or model_dim
    self.use_rope = use_rope
    self.num_sink_embeddings = num_sink_embeddings
    self.use_sink_scalars = use_sink_scalars
    self.logits_soft_cap = logits_soft_cap
    self.zero_fully_masked = zero_fully_masked
    self.dad_rate = distance_aware_dropout_rate
    self.dad_alpha = distance_aware_dropout_alpha

    proj_dim = num_heads * dim_per_head
    self.pre_norm = RMSNorm(model_dim)
    self.q_proj = nn.Linear(model_dim, proj_dim, bias=use_bias)
    self.k_proj = nn.Linear(self.kv_input_dim, proj_dim, bias=use_bias)
    self.v_proj = nn.Linear(self.kv_input_dim, proj_dim, bias=use_bias)
    self.out_proj = nn.Linear(proj_dim, model_dim, bias=use_bias)
    self.post_norm = RMSNorm(model_dim)

    if per_dim_scale:
      self.per_dim_scale = nn.Parameter(torch.zeros(dim_per_head, dtype=torch.float32))
    else:
      self.per_dim_scale = None

    if num_sink_embeddings > 0:
      self.sink_key_embeddings = nn.Parameter(
          torch.zeros(num_sink_embeddings, num_heads, dim_per_head, dtype=torch.float32)
      )
      self.sink_value_embeddings = nn.Parameter(
          torch.zeros(num_sink_embeddings, num_heads, dim_per_head, dtype=torch.float32)
      )
    else:
      self.sink_key_embeddings = None
      self.sink_value_embeddings = None

    if use_sink_scalars:
      self.sink_scalars = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
    else:
      self.sink_scalars = None

  def init_cache(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> KVCache:
    capacity = self.max_past_horizon + 1
    # Store directly in [B, H, C, D_h] layout so attention uses zero-permute matmul!
    return KVCache(
        k=torch.zeros(
            batch_size, self.num_heads, capacity, self.dim_per_head,
            device=device, dtype=dtype,
        ),
        v=torch.zeros(
            batch_size, self.num_heads, capacity, self.dim_per_head,
            device=device, dtype=dtype,
        ),
        mask=torch.zeros(batch_size, capacity, device=device, dtype=torch.bool),
        pos=torch.zeros(1, device=device, dtype=torch.long),
    )

  def _scale_queries(self, q: torch.Tensor) -> torch.Tensor:
    # q: [B, H, 1, D_h]
    inv_sqrt = 1.0 / math.sqrt(self.dim_per_head)
    if self.per_dim_scale is not None:
      scale = (_R_SOFTPLUS_0 * inv_sqrt) * F.softplus(self.per_dim_scale.to(torch.float32))
      return (q.to(torch.float32) * scale.view(1, 1, 1, -1)).to(q.dtype)
    return q * inv_sqrt

  def step(
      self,
      x: torch.Tensor,
      cache: KVCache,
      source: torch.Tensor | None = None,
      dropout_alpha: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, KVCache]:
    """Single-frame streaming step: ``x`` is ``[B, 1, D]``.

    Uses [B, H, C, D_h] circular ring buffer + fused CUDA update + direct
    ``torch.matmul`` (zero einsum, zero permute, CUDA-Graph safe).
    """
    B, T, _ = x.shape
    assert T == 1, f"Streaming step expects T=1, got T={T}"

    h = self.pre_norm(x)
    kv_in = source if self.is_cross_attention else h
    assert kv_in is not None

    # Directly view [B, 1, H*D_h] -> [B, H, 1, D_h] (zero transpose/permute for T=1!)
    q = self.q_proj(h).view(B, self.num_heads, 1, self.dim_per_head)
    k_new = self.k_proj(kv_in).view(B, self.num_heads, 1, self.dim_per_head)
    v_new = self.v_proj(kv_in).view(B, self.num_heads, 1, self.dim_per_head)

    if self.use_rope:
      # _apply_rope_step expects [B, T, H, D_h]; for T=1, view is zero-copy!
      q = _apply_rope_step(q.view(B, 1, self.num_heads, self.dim_per_head), cache.pos).view(
          B, self.num_heads, 1, self.dim_per_head
      )
      k_new = _apply_rope_step(k_new.view(B, 1, self.num_heads, self.dim_per_head), cache.pos).view(
          B, self.num_heads, 1, self.dim_per_head
      )

    capacity = self.max_past_horizon + 1
    write_idx = torch.remainder(cache.pos, capacity) if (self.dad_rate is not None and self.dad_rate > 0.0) else None

    if _cuda_ops is not None and cache.k.is_cuda and cache.k.dtype == torch.float32:
      magentart_ns = getattr(torch.ops, "magentart", None)
      if magentart_ns is not None and hasattr(magentart_ns, "kv_cache_update"):
        magentart_ns.kv_cache_update(cache.k, cache.v, cache.mask, cache.pos, k_new, v_new)
      elif hasattr(_cuda_ops, "kv_cache_update"):
        _cuda_ops.kv_cache_update(cache.k, cache.v, cache.mask, cache.pos, k_new, v_new)
      else:
        slot = torch.remainder(cache.pos, capacity)
        new_valid = torch.ones((B, 1), device=x.device, dtype=torch.bool)
        cache.k.index_copy_(2, slot, k_new)
        cache.v.index_copy_(2, slot, v_new)
        cache.mask.index_copy_(1, slot, new_valid)
        cache.pos.add_(1)
    else:
      slot = torch.remainder(cache.pos, capacity)
      new_valid = torch.ones((B, 1), device=x.device, dtype=torch.bool)
      cache.k.index_copy_(2, slot, k_new)
      cache.v.index_copy_(2, slot, v_new)
      cache.mask.index_copy_(1, slot, new_valid)
      cache.pos.add_(1)

    # Direct batched matmul: [B, H, 1, D_h] @ [B, H, D_h, C] -> [B, H, 1, C]
    q_scaled = self._scale_queries(q).to(torch.float32)
    k_f32 = cache.k.to(torch.float32)
    v_f32 = cache.v.to(torch.float32)

    logits = torch.matmul(q_scaled, k_f32.transpose(-2, -1))

    if self.logits_soft_cap is not None:
      logits = torch.tanh(logits / self.logits_soft_cap) * self.logits_soft_cap

    neg_inf = torch.finfo(torch.float32).min * 0.5
    logits = logits.masked_fill(~cache.mask.view(B, 1, 1, capacity), neg_inf)

    # Optional attention sinks (zero einsum: transpose sink_k to [1, H, D_h, S]).
    if self.num_sink_embeddings > 0:
      sink_k_t = self.sink_key_embeddings.to(torch.float32).permute(1, 2, 0).unsqueeze(0)  # [1, H, D_h, S]
      sink_v = self.sink_value_embeddings.to(torch.float32).permute(1, 0, 2).unsqueeze(0)  # [1, H, S, D_h]
      sink_logits = torch.matmul(q_scaled, sink_k_t)  # [B, H, 1, S]
      logits_all = torch.cat([sink_logits, logits], dim=-1)
      probs_all = F.softmax(logits_all, dim=-1)
      probs_sink = probs_all[..., : self.num_sink_embeddings]
      probs = probs_all[..., self.num_sink_embeddings :]
    elif self.use_sink_scalars:
      sink_logits = self.sink_scalars.to(torch.float32).view(1, self.num_heads, 1, 1).expand(B, -1, 1, 1)
      logits_all = torch.cat([sink_logits, logits], dim=-1)
      probs_all = F.softmax(logits_all, dim=-1)
      probs_sink = None
      probs = probs_all[..., 1:]
    else:
      probs_sink = None
      probs = F.softmax(logits, dim=-1)

    if self.dad_rate is not None and self.dad_rate > 0.0:
      alpha = dropout_alpha if dropout_alpha is not None else self.dad_alpha
      if alpha is not None:
        slot_ids = torch.arange(capacity, device=x.device, dtype=torch.long)
        dist = torch.remainder(write_idx - slot_ids, capacity).to(torch.float32)
        if isinstance(alpha, torch.Tensor):
          alpha_t = alpha.to(torch.float32).view(-1, 1, 1, 1)
        else:
          alpha_t = float(alpha)
        keep_prob = 1.0 - torch.clamp(self.dad_rate - (alpha_t ** dist), min=0.0)
        probs = probs * keep_prob

    # Context vector: [B, H, 1, C] @ [B, H, C, D_h] -> [B, H, 1, D_h]
    ctx = torch.matmul(probs, v_f32)
    if probs_sink is not None:
      ctx = ctx + torch.matmul(probs_sink, sink_v)

    # For T=1, [B, H, 1, D_h] reshaped to [B, 1, H*D_h] is zero-copy!
    ctx_flat = ctx.reshape(B, 1, self.num_heads * self.dim_per_head).to(x.dtype)
    out = self.out_proj(ctx_flat)
    out = self.post_norm(out)
    return x + out, cache


class TransformerFFNResidual(nn.Module):
  """Pre/post-RMSNorm residual FFN matching ``SLTransformerFFN``."""

  def __init__(
      self,
      model_dim: int,
      hidden_dim: int,
      gated: bool = False,
      use_bias: bool = True,
  ):
    super().__init__()
    self.gated = gated
    self.pre_norm = RMSNorm(model_dim)
    out1 = hidden_dim * 2 if gated else hidden_dim
    self.ffn_layer1 = nn.Linear(model_dim, out1, bias=use_bias)
    self.ffn_layer2 = nn.Linear(hidden_dim, model_dim, bias=use_bias)
    self.post_norm = RMSNorm(model_dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.pre_norm(x)
    h = self.ffn_layer1(h)
    if self.gated:
      feat, gate = h.chunk(2, dim=-1)
      h = feat * F.gelu(gate, approximate="tanh")
    else:
      h = F.gelu(h, approximate="tanh")
    h = self.ffn_layer2(h)
    h = self.post_norm(h)
    return x + h


class TransformerBlock(nn.Module):
  """Single transformer block: self-attn -> optional cross-attn -> FFN."""

  def __init__(
      self,
      model_dim: int,
      ffn_dim: int,
      num_heads: int,
      dim_per_head: int,
      max_past_horizon: int,
      use_cross_attention: bool = False,
      cross_kv_dim: int | None = None,
      cross_max_past_horizon: int | None = None,
      ffn_gated: bool = False,
      per_dim_scale: bool = True,
      use_rope: bool = False,
      num_sink_embeddings: int = 0,
      use_sink_scalars: bool = False,
      distance_aware_dropout_rate: float | None = None,
      distance_aware_dropout_alpha: float | None = None,
  ):
    super().__init__()
    self.self_attention = StreamingAttentionResidual(
        model_dim=model_dim,
        num_heads=num_heads,
        dim_per_head=dim_per_head,
        max_past_horizon=max_past_horizon,
        is_cross_attention=False,
        per_dim_scale=per_dim_scale,
        use_rope=use_rope,
        num_sink_embeddings=num_sink_embeddings,
        use_sink_scalars=use_sink_scalars,
        distance_aware_dropout_rate=distance_aware_dropout_rate,
        distance_aware_dropout_alpha=distance_aware_dropout_alpha,
    )
    if use_cross_attention:
      self.cross_attention = StreamingAttentionResidual(
          model_dim=model_dim,
          num_heads=num_heads,
          dim_per_head=dim_per_head,
          max_past_horizon=(
              cross_max_past_horizon
              if cross_max_past_horizon is not None
              else max_past_horizon
          ),
          is_cross_attention=True,
          kv_input_dim=cross_kv_dim,
          per_dim_scale=per_dim_scale,
          use_rope=use_rope,
          num_sink_embeddings=num_sink_embeddings,
          use_sink_scalars=use_sink_scalars,
      )
    else:
      self.cross_attention = None
    self.ffn = TransformerFFNResidual(
        model_dim=model_dim,
        hidden_dim=ffn_dim,
        gated=ffn_gated,
        use_bias=True,
    )

  def init_cache(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> tuple[KVCache, KVCache | None]:
    sa_cache = self.self_attention.init_cache(batch_size, device, dtype)
    ca_cache = (
        self.cross_attention.init_cache(batch_size, device, dtype)
        if self.cross_attention is not None
        else None
    )
    return (sa_cache, ca_cache)

  def step(
      self,
      x: torch.Tensor,
      cache: tuple[KVCache, KVCache | None],
      source: torch.Tensor | None = None,
      dropout_alpha: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, tuple[KVCache, KVCache | None]]:
    sa_cache, ca_cache = cache
    x, sa_cache = self.self_attention.step(x, sa_cache, dropout_alpha=dropout_alpha)
    if self.cross_attention is not None:
      assert ca_cache is not None and source is not None
      x, ca_cache = self.cross_attention.step(x, ca_cache, source=source)
    x = self.ffn(x)
    return x, (sa_cache, ca_cache)


class TransformerStack(nn.Module):
  """Stack of ``TransformerBlock`` layers matching ``SLTransformer``."""

  def __init__(
      self,
      num_layers: int,
      model_dim: int,
      ffn_dim: int,
      num_heads: int,
      dim_per_head: int,
      max_past_horizon: int,
      use_cross_attention: bool = False,
      cross_kv_dim: int | None = None,
      cross_max_past_horizon: int | None = None,
      ffn_gated: bool = False,
      per_dim_scale: bool = True,
      use_rope: bool = False,
      num_sink_embeddings: int = 0,
      use_sink_scalars: bool = False,
      distance_aware_dropout_rate: float | None = None,
      distance_aware_dropout_alpha: float | None = None,
  ):
    super().__init__()
    self.layers = nn.ModuleList([
        TransformerBlock(
            model_dim=model_dim,
            ffn_dim=ffn_dim,
            num_heads=num_heads,
            dim_per_head=dim_per_head,
            max_past_horizon=max_past_horizon,
            use_cross_attention=use_cross_attention,
            cross_kv_dim=cross_kv_dim,
            cross_max_past_horizon=cross_max_past_horizon,
            ffn_gated=ffn_gated,
            per_dim_scale=per_dim_scale,
            use_rope=use_rope,
            num_sink_embeddings=num_sink_embeddings,
            use_sink_scalars=use_sink_scalars,
            distance_aware_dropout_rate=distance_aware_dropout_rate,
            distance_aware_dropout_alpha=distance_aware_dropout_alpha,
        )
        for _ in range(num_layers)
    ])

  def init_cache(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> list[tuple[KVCache, KVCache | None]]:
    return [layer.init_cache(batch_size, device, dtype) for layer in self.layers]

  def step(
      self,
      x: torch.Tensor,
      caches: list[tuple[KVCache, KVCache | None]],
      source: torch.Tensor | None = None,
      dropout_alpha: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, list[tuple[KVCache, KVCache | None]]]:
    new_caches = []
    for layer, cache in zip(self.layers, caches):
      x, new_cache = layer.step(x, cache, source=source, dropout_alpha=dropout_alpha)
      new_caches.append(new_cache)
    return x, new_caches
