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

"""Streaming Depthformer Encoder-Decoder in PyTorch / CUDA.

Supports MRT2 (``mrt2_small``, ``mrt2_base``, ``mrt2_tiny``) and MRT3
(``mrt3_base``) model specs, matching the exact conditioning layout, shared
embedder, temporal/depth transformer stacks, logit soft-capping, and Gumbel
top-k temperature sampling of ``magenta_rt.mlx.depthformer``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from magenta_rt.config import (
    CFG_CONDITIONING_A2A_AUDIO_0TO2,
    CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4,
    CFG_CONDITIONING_A2A_ROLE_M1TO4,
    CFG_CONDITIONING_DRUMS,
    CFG_CONDITIONING_MUSICCOCA_NOTES,
    DRUM_PIANOROLL,
    INPUT_SPECTROSTREAM,
    L_SHALLOW_TPU_OPTIMIZED,
    L_SHALLOW_TPU_OPTIMIZED_6,
    L_TPU_OPTIMIZED,
    M_SHALLOW_TPU_OPTIMIZED,
    MUSICCOCA,
    ModelSpec,
    NUM_RESERVED_TOKENS,
    PIANOROLL_WITH_ONSETS,
    ROLE,
    S,
    SPECTROSTREAM,
    TokensConfig,
    XS,
    XXL_SHALLOW,
    XXL_SHALLOW_10,
)
from . import cuda_ops
from .quantize import QuantizedLinear
from .transformer import (
    Fp32LayerNorm,
    KVCache,
    MultiChannelEmbedding,
    StreamingAttentionResidual,
    TransformerStack,
)


@dataclasses.dataclass(frozen=True)
class DepthformerConfig:
  """Architecture specification for a PyTorch Depthformer model."""

  name: str
  encoder_spec: ModelSpec
  temporal_spec: ModelSpec
  depth_spec: ModelSpec
  input_configs: tuple[TokensConfig, ...]
  target_config: TokensConfig = SPECTROSTREAM
  use_encoder_transformer: bool = False
  use_pretrained_musiccoca_embedder: bool = True
  encoder_max_past_horizon: int = 25
  temporal_self_max_past_horizon: int = 25
  temporal_cross_max_past_horizon: int = 25
  num_attention_sink_embeddings: int = 1
  use_attention_sink_scalars: bool = False
  use_rope: bool = False
  attention_per_dim_scale: bool = True
  temporal_self_dropout_rate: float | None = None
  temporal_dropout_alpha: float | None = None
  soft_cap_logits: float | None = 30.0
  sos_id: int = 0
  num_active_codebooks: int | None = None

  @property
  def input_num_channels(self) -> int:
    return sum(c.rvq_truncation_level for c in self.input_configs)

  @property
  def num_codebooks(self) -> int:
    return self.target_config.rvq_truncation_level

  @property
  def codebook_size(self) -> int:
    return self.target_config.codebook_size

  @property
  def num_reserved_tokens(self) -> int:
    return self.target_config.num_extra_tokens

  @property
  def target_vocab_size(self) -> int:
    return self.target_config.vocab_size


def get_depthformer_config(model_name: str) -> DepthformerConfig:
  """Returns the ``DepthformerConfig`` for a named Magenta RealTime model."""
  mrt2_inputs = (
      MUSICCOCA,
      PIANOROLL_WITH_ONSETS,
      DRUM_PIANOROLL,
      CFG_CONDITIONING_MUSICCOCA_NOTES,
      CFG_CONDITIONING_DRUMS,
  )
  mrt3_inputs = (
      MUSICCOCA,
      INPUT_SPECTROSTREAM,
      ROLE,
      CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4,
      CFG_CONDITIONING_A2A_AUDIO_0TO2,
      CFG_CONDITIONING_A2A_ROLE_M1TO4,
  )
  if model_name == "mrt2_base":
    return DepthformerConfig(
        name="mrt2_base",
        encoder_spec=L_SHALLOW_TPU_OPTIMIZED,
        temporal_spec=XXL_SHALLOW,
        depth_spec=L_SHALLOW_TPU_OPTIMIZED_6,
        input_configs=mrt2_inputs,
        use_encoder_transformer=False,
        encoder_max_past_horizon=25,
        temporal_self_max_past_horizon=25,
        temporal_cross_max_past_horizon=25,
        num_attention_sink_embeddings=1,
        use_attention_sink_scalars=False,
        use_rope=False,
        attention_per_dim_scale=True,
    )
  if model_name == "mrt2_small":
    return DepthformerConfig(
        name="mrt2_small",
        encoder_spec=S,
        temporal_spec=L_TPU_OPTIMIZED,
        depth_spec=M_SHALLOW_TPU_OPTIMIZED,
        input_configs=mrt2_inputs,
        use_encoder_transformer=False,
        encoder_max_past_horizon=41,
        temporal_self_max_past_horizon=41,
        temporal_cross_max_past_horizon=41,
        num_attention_sink_embeddings=1,
        use_attention_sink_scalars=False,
        use_rope=False,
        attention_per_dim_scale=True,
    )
  if model_name == "mrt2_tiny":
    return DepthformerConfig(
        name="mrt2_tiny",
        encoder_spec=XS,
        temporal_spec=XS,
        depth_spec=XS,
        input_configs=mrt2_inputs,
        use_encoder_transformer=False,
        encoder_max_past_horizon=25,
        temporal_self_max_past_horizon=25,
        temporal_cross_max_past_horizon=25,
        num_attention_sink_embeddings=1,
        use_attention_sink_scalars=False,
        use_rope=False,
        attention_per_dim_scale=True,
    )
  if model_name == "mrt3_base":
    return DepthformerConfig(
        name="mrt3_base",
        encoder_spec=XXL_SHALLOW_10,
        temporal_spec=XXL_SHALLOW_10,
        depth_spec=L_SHALLOW_TPU_OPTIMIZED_6,
        input_configs=mrt3_inputs,
        use_encoder_transformer=True,
        encoder_max_past_horizon=50,
        temporal_self_max_past_horizon=50,
        temporal_cross_max_past_horizon=50,
        num_attention_sink_embeddings=0,
        use_attention_sink_scalars=True,
        use_rope=True,
        attention_per_dim_scale=False,
        temporal_self_dropout_rate=0.999,
        temporal_dropout_alpha=0.9,
    )
  raise ValueError(
      f"Unknown model {model_name!r}. Supported: mrt2_small, mrt2_base, mrt2_tiny, mrt3_base."
  )


class BranchedEncoder(nn.Module):
  """Conditioning encoder matching ``depthformer.Encoder`` + ``branch_config``."""

  def __init__(self, config: DepthformerConfig):
    super().__init__()
    self.config = config
    enc_dim = config.encoder_spec.model_dims
    self.use_branched = config.use_pretrained_musiccoca_embedder

    if self.use_branched:
      musiccoca_cfg = config.input_configs[0]
      self.mulan_channels = musiccoca_cfg.rvq_truncation_level
      self.mulan_dequantizer = nn.Embedding(
          musiccoca_cfg.rvq_levels * musiccoca_cfg.per_rvq_vocab_size,
          musiccoca_cfg.embedding_size,
      )
      offsets = [
          i * musiccoca_cfg.per_rvq_vocab_size
          for i in range(self.mulan_channels)
      ]
      self.register_buffer("mulan_offsets", torch.tensor(offsets, dtype=torch.long))
      self.mulan_adapter = nn.Linear(musiccoca_cfg.embedding_size, enc_dim, bias=False)

      num_emb_per_ch = []
      for c in config.input_configs[1:]:
        num_emb_per_ch.extend([c.per_rvq_vocab_size] * c.rvq_truncation_level)
      self.regular_embedder = MultiChannelEmbedding(
          num_embeddings_per_channel=num_emb_per_ch,
          dimension=enc_dim,
          num_reserved_embeddings=0,
          round_to_128=True,
          reduce_mean=True,
      )
    else:
      self.mulan_channels = 0
      num_emb_per_ch = []
      for c in config.input_configs:
        num_emb_per_ch.extend([c.per_rvq_vocab_size] * c.rvq_truncation_level)
      self.encoder_embedding = MultiChannelEmbedding(
          num_embeddings_per_channel=num_emb_per_ch,
          dimension=enc_dim,
          num_reserved_embeddings=0,
          round_to_128=True,
          reduce_mean=True,
      )

    if config.use_encoder_transformer:
      self.transformer = TransformerStack(
          num_layers=config.encoder_spec.num_layers,
          model_dim=enc_dim,
          ffn_dim=config.encoder_spec.hidden_dims,
          num_heads=config.encoder_spec.num_heads,
          dim_per_head=config.encoder_spec.dim_per_head,
          max_past_horizon=config.encoder_max_past_horizon,
          use_cross_attention=False,
          ffn_gated=config.encoder_spec.ffn_use_gated_activation,
          per_dim_scale=config.attention_per_dim_scale,
          use_rope=config.use_rope,
          num_sink_embeddings=config.num_attention_sink_embeddings,
          use_sink_scalars=config.use_attention_sink_scalars,
      )
    else:
      self.transformer = None

    self.encoder_ln = Fp32LayerNorm(enc_dim, eps=1e-6)

  def init_cache(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> list[tuple[KVCache, KVCache | None]]:
    if self.transformer is None:
      return []
    return self.transformer.init_cache(batch_size, device, dtype)

  def step(
      self,
      tokens: torch.Tensor,
      caches: list[tuple[KVCache, KVCache | None]],
  ) -> tuple[torch.Tensor, list[tuple[KVCache, KVCache | None]]]:
    """Encodes a single frame of conditioning tokens ``[B, 1, C_in]`` -> ``[B, 1, D_enc]``."""
    if self.use_branched:
      mulan_tok = tokens[..., : self.mulan_channels].to(torch.long)
      reg_tok = tokens[..., self.mulan_channels :]
      mulan_emb = self.mulan_dequantizer(mulan_tok + self.mulan_offsets.view(1, 1, -1))
      mulan_sum = mulan_emb.sum(dim=-2)
      branch0 = self.mulan_adapter(mulan_sum)
      branch1 = self.regular_embedder(reg_tok)
      # branch_config uses CombinationMode.MEAN across the 2 branches.
      h = 0.5 * (branch0 + branch1)
    else:
      h = self.encoder_embedding(tokens)

    if self.transformer is not None:
      h, caches = self.transformer.step(h, caches)

    h = self.encoder_ln(h)
    return h, caches


@dataclasses.dataclass
class DepthformerState:
  """Complete streaming state for ``Depthformer.step``."""

  encoder_caches: list[tuple[KVCache, KVCache | None]]
  temporal_caches: list[tuple[KVCache, KVCache | None]]
  previous_frame: torch.Tensor  # [B, 1, Q] int32 (starts at SOS=0)
  step_index: torch.Tensor      # [1] int64

  def clone(self) -> "DepthformerState":
    return DepthformerState(
        encoder_caches=[
            (sa.clone(), None if ca is None else ca.clone())
            for sa, ca in self.encoder_caches
        ],
        temporal_caches=[
            (sa.clone(), None if ca is None else ca.clone())
            for sa, ca in self.temporal_caches
        ],
        previous_frame=self.previous_frame.clone(),
        step_index=self.step_index.clone(),
    )

  def copy_(self, other: "DepthformerState") -> None:
    for (sa_d, ca_d), (sa_s, ca_s) in zip(self.encoder_caches, other.encoder_caches):
      sa_d.copy_(sa_s)
      if ca_d is not None and ca_s is not None:
        ca_d.copy_(ca_s)
    for (sa_d, ca_d), (sa_s, ca_s) in zip(self.temporal_caches, other.temporal_caches):
      sa_d.copy_(sa_s)
      if ca_d is not None and ca_s is not None:
        ca_d.copy_(ca_s)
    self.previous_frame.copy_(other.previous_frame)
    self.step_index.copy_(other.step_index)


class Depthformer(nn.Module):
  """Streaming Depthformer Encoder-Decoder in PyTorch."""

  def __init__(self, config: DepthformerConfig):
    super().__init__()
    self.config = config
    enc_dim = config.encoder_spec.model_dims
    temp_dim = config.temporal_spec.model_dims
    depth_dim = config.depth_spec.model_dims

    self.encoder = BranchedEncoder(config)

    # Shared decoder embedding (scaled by sqrt(temp_dim))
    self.decoder_embedding = nn.Embedding(config.target_vocab_size, temp_dim)
    self.embed_scale = math.sqrt(temp_dim)

    self.temporal_transformer = TransformerStack(
        num_layers=config.temporal_spec.num_layers,
        model_dim=temp_dim,
        ffn_dim=config.temporal_spec.hidden_dims,
        num_heads=config.temporal_spec.num_heads,
        dim_per_head=config.temporal_spec.dim_per_head,
        max_past_horizon=config.temporal_self_max_past_horizon,
        use_cross_attention=True,
        cross_kv_dim=enc_dim,
        cross_max_past_horizon=config.temporal_cross_max_past_horizon,
        ffn_gated=config.temporal_spec.ffn_use_gated_activation,
        per_dim_scale=config.attention_per_dim_scale,
        use_rope=config.use_rope,
        num_sink_embeddings=config.num_attention_sink_embeddings,
        use_sink_scalars=config.use_attention_sink_scalars,
        distance_aware_dropout_rate=config.temporal_self_dropout_rate,
        distance_aware_dropout_alpha=config.temporal_dropout_alpha,
    )

    if temp_dim != depth_dim:
      self.depth_input_adapter: nn.Module = nn.Linear(temp_dim, depth_dim, bias=False)
    else:
      self.depth_input_adapter = nn.Identity()

    self.depth_transformer = TransformerStack(
        num_layers=config.depth_spec.num_layers,
        model_dim=depth_dim,
        ffn_dim=config.depth_spec.hidden_dims,
        num_heads=config.depth_spec.num_heads,
        dim_per_head=config.depth_spec.dim_per_head,
        max_past_horizon=config.num_codebooks,
        use_cross_attention=False,
        ffn_gated=config.depth_spec.ffn_use_gated_activation,
        per_dim_scale=config.attention_per_dim_scale,
        use_rope=config.use_rope,
        num_sink_embeddings=0,
        use_sink_scalars=False,
    )
    self.final_ln = Fp32LayerNorm(depth_dim, eps=1e-6)
    self.to_logits = nn.Linear(depth_dim, config.target_vocab_size, bias=True)

  def _embed_target_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
    return self.decoder_embedding(tokens) * self.embed_scale  # int32 or int64

  def finalize_for_inference(self) -> "Depthformer":
    """Prepares a loaded (and optionally quantized) model for streaming.

    Must run after weights are loaded and quantized, and before any state is
    created, CUDA Graph captured, or TorchScript traced.
    """
    for module in self.modules():
      if isinstance(module, StreamingAttentionResidual):
        module.finalize_for_inference()
    return self

  def _logits_window(self, hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Computes only the active codebook rows ``[start, end)`` of ``to_logits``."""
    if isinstance(self.to_logits, QuantizedLinear):
      return self.to_logits.forward_rows(hidden, start, end)
    w = self.to_logits.weight[start:end]
    b = None if self.to_logits.bias is None else self.to_logits.bias[start:end]
    return F.linear(hidden, w, b)

  def init_state(
      self,
      batch_size: int,
      device: torch.device,
      dtype: torch.dtype = torch.float32,
  ) -> DepthformerState:
    sos = torch.full(
        (batch_size, 1, self.config.num_codebooks),
        self.config.sos_id,
        device=device,
        dtype=torch.int32,
    )
    return DepthformerState(
        encoder_caches=self.encoder.init_cache(batch_size, device, dtype),
        temporal_caches=self.temporal_transformer.init_cache(batch_size, device, dtype),
        previous_frame=sos,
        step_index=torch.zeros(1, device=device, dtype=torch.long),
    )

  def _sample_window_logits(
      self,
      logits: torch.Tensor,
      min_valid: int,
      temperature: torch.Tensor,
      top_k: torch.Tensor,
      gumbel_noise: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Samples token index in ``[min_valid, min_valid + codebook_size)``.

    ``logits`` has shape ``[B, 1, codebook_size]`` in float32, before soft-capping.
    CUDA-Graph safe (no data-dependent control flow or Python scalar `.item()`).
    """
    V = logits.shape[-1]
    if gumbel_noise is None:
      u = torch.rand_like(logits).clamp_(min=1e-6, max=1.0 - 1e-6)
      gumbel_noise = -torch.log(-torch.log(u))

    cap = self.config.soft_cap_logits
    ops = cuda_ops.fused_ops(logits)
    if ops is not None and V <= cuda_ops.MAX_SAMPLE_VOCAB:
      return ops.sample_topk(
          logits, gumbel_noise, temperature, top_k, float(cap or 0.0), min_valid
      )

    if cap is not None:
      logits = torch.tanh(logits / cap) * cap
    # Top-k masking using sort (works for dynamic tensor top_k inside CUDA Graphs).
    sorted_logits, _ = torch.sort(logits, dim=-1, descending=False)
    k_clamped = torch.clamp(top_k.to(torch.long), min=1, max=V)
    idx = (V - k_clamped).view(-1, 1, 1).expand(logits.shape[0], 1, 1)
    kth = torch.gather(sorted_logits, dim=-1, index=idx)
    neg_large = torch.finfo(torch.float32).min * 0.5
    filtered = torch.where(logits >= kth, logits, torch.full_like(logits, neg_large))

    temp = temperature.to(torch.float32).view(-1, 1, 1)
    noisy = filtered + gumbel_noise * temp
    return (torch.argmax(noisy, dim=-1) + min_valid).to(torch.int32)

  def step(
      self,
      conditioning_tokens: torch.Tensor,
      state: DepthformerState,
      temperature: torch.Tensor | float = 1.1,
      top_k: torch.Tensor | int = 50,
      gumbel_noise: torch.Tensor | None = None,
      forced_output: torch.Tensor | None = None,
      dropout_alpha: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, DepthformerState]:
    """Runs one 25 Hz frame step.

    Args:
      conditioning_tokens: ``[B, 1, C_in]`` int32.
      state: Previous ``DepthformerState``.
      temperature: Scalar or ``[B]`` float32 tensor.
      top_k: Scalar or ``[B]`` int32 tensor.
      gumbel_noise: Optional pre-generated Gumbel noise ``[Q, B, 1, codebook_size]``
        for deterministic parity testing or CUDA-graph replay.
      forced_output: Optional ``[B, Q]`` int32 tensor; entries != -1 override
        sampled tokens (used for audio prefill).
      dropout_alpha: Optional per-frame distance-aware dropout alpha (MRT3).

    Returns:
      ``(sampled_tokens, next_state)`` where ``sampled_tokens`` is ``[B, 1, Q]``
      int32 in Depthformer's unique-code indexing scheme.
    """
    B = conditioning_tokens.shape[0]
    device = conditioning_tokens.device
    dtype = self.decoder_embedding.weight.dtype

    if not isinstance(temperature, torch.Tensor):
      temp_t = torch.full((B,), float(temperature), device=device, dtype=torch.float32)
    else:
      temp_t = temperature.to(device=device, dtype=torch.float32).expand(B)

    if not isinstance(top_k, torch.Tensor):
      topk_t = torch.full((B,), int(top_k), device=device, dtype=torch.int32)
    else:
      topk_t = top_k.to(device=device, dtype=torch.int32).expand(B)

    # 1. Encode conditioning frame
    encoded, next_enc_caches = self.encoder.step(
        conditioning_tokens, state.encoder_caches
    )

    # 2. Temporal decoder step on previous frame's mean embedding
    prev_emb = self._embed_target_tokens(state.previous_frame)  # [B, 1, Q, D]
    temporal_in = prev_emb.to(torch.float32).mean(dim=-2).to(dtype)  # [B, 1, D]
    temporal_out, next_temp_caches = self.temporal_transformer.step(
        temporal_in,
        state.temporal_caches,
        source=encoded,
        dropout_alpha=dropout_alpha,
    )

    # 3. Depth decoder autoregressive loop over Q codebooks
    depth_caches = self.depth_transformer.init_static_cache(B, device, dtype)
    depth_in = temporal_out  # [B, 1, D_temp]
    num_active = self.config.num_active_codebooks or self.config.num_codebooks
    samples: list[torch.Tensor] = []

    for q in range(num_active):
      min_valid = self.config.num_reserved_tokens + q * self.config.codebook_size
      max_valid = min_valid + self.config.codebook_size

      h = self.depth_input_adapter(depth_in)
      h, depth_caches = self.depth_transformer.step(h, depth_caches, static_pos=q)
      h = self.final_ln(h)
      logits = self._logits_window(h, min_valid, max_valid).to(torch.float32)

      noise_q = None if gumbel_noise is None else gumbel_noise[q]
      tok_q = self._sample_window_logits(logits, min_valid, temp_t, topk_t, noise_q)

      if forced_output is not None:
        fo_q = forced_output[:, q : q + 1]
        tok_q = torch.where(fo_q == -1, tok_q, fo_q.to(torch.int32))

      samples.append(tok_q)
      if q + 1 < num_active:
        depth_in = self._embed_target_tokens(tok_q)  # [B, 1, D_temp]

    for q in range(num_active, self.config.num_codebooks):
      dummy_val = self.config.num_reserved_tokens + q * self.config.codebook_size
      samples.append(torch.full((B, 1), dummy_val, device=device, dtype=torch.int32))

    # [B, 1, Q]
    sampled_frame = torch.stack(samples, dim=-1)
    next_state = DepthformerState(
        encoder_caches=next_enc_caches,
        temporal_caches=next_temp_caches,
        previous_frame=sampled_frame,
        step_index=state.step_index + 1,
    )
    return sampled_frame, next_state


def convert_from_unique_codes(
    tokens: torch.Tensor,
    codebook_size: int = 1024,
    num_reserved_tokens: int = NUM_RESERVED_TOKENS,
) -> torch.Tensor:
  """Converts Depthformer unique token IDs to per-codebook ``[0, codebook_size)`` IDs."""
  return torch.remainder(tokens - num_reserved_tokens, codebook_size)
