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

"""Pascal-friendly W4A32 / W8A32 group-wise affine weight-only quantization.

NVIDIA Pascal (sm_61, e.g., Quadro P4000) lacks Tensor Cores and executes FP16
at 1/64th of FP32 throughput. Quantizing weights to 4-bit or 8-bit unsigned
integers with FP32 scales and additive zero-points (``w = scale * q + zero``)
cuts VRAM bandwidth by 4x–8x while keeping all activation and accumulation math
in full-speed FP32.

When the compiled ``magenta_rt_cuda`` extension (built from ``core/cuda/``) is
installed and tensors are on CUDA, ``QuantizedLinear`` dispatches directly to
the warp-cooperative ``w4a32_linear`` / ``w8a32_linear`` CUDA kernels. On CPU
(or if the extension is not built yet), it falls back to an exact PyTorch
dequantize + matmul implementation for testing and parity checks.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ops
from .cuda_ops import has_cuda_extension

logger = logging.getLogger(__name__)

# Logit and style-conditioning fidelity matter most, and these layers are small.
_KEEP_FP32_AT_4_BIT = frozenset({"to_logits", "mulan_adapter"})


def fit_affine_groups(
    w_g: torch.Tensor, qmax: float, refine: bool
) -> tuple[torch.Tensor, torch.Tensor]:
  """Chooses per-group ``(scale, zero)`` for ``w ~= scale * q + zero``.

  Without ``refine`` this is plain min/max. With it, several clipping ranges are
  each polished by alternating "round q" with a least-squares fit of
  ``(scale, zero)``, and every group keeps its lowest-error candidate. Min/max is
  one of the candidates, so no group ever gets worse.
  """
  w_min = w_g.amin(dim=-1, keepdim=True)
  span = w_g.amax(dim=-1, keepdim=True) - w_min
  minmax_scale = torch.where(span > 0, span / qmax, torch.ones_like(span))
  if not refine:
    return minmax_scale, w_min

  def _round(scale, zero):
    return torch.clamp(torch.round((w_g - zero) / scale), 0.0, qmax)

  def _error(q, scale, zero):
    return (q * scale + zero - w_g).pow(2).sum(dim=-1, keepdim=True)

  best_scale, best_zero = minmax_scale, w_min
  best_err = _error(_round(minmax_scale, w_min), minmax_scale, w_min)
  w_mean = w_g.mean(dim=-1, keepdim=True)
  for shrink in (1.0, 0.94, 0.88, 0.82):
    scale = minmax_scale * shrink
    zero = w_min + 0.5 * (1.0 - shrink) * span
    for _ in range(3):
      q = _round(scale, zero)
      q_mean = q.mean(dim=-1, keepdim=True)
      var = (q - q_mean).pow(2).sum(dim=-1, keepdim=True)
      cov = ((q - q_mean) * (w_g - w_mean)).sum(dim=-1, keepdim=True)
      ok = (var > 0) & (cov > 0)
      scale = torch.where(ok, cov / var.clamp(min=1e-12), scale)
      zero = torch.where(ok, w_mean - scale * q_mean, zero)
      err = _error(_round(scale, zero), scale, zero)
      better = err < best_err
      best_err = torch.where(better, err, best_err)
      best_scale = torch.where(better, scale, best_scale)
      best_zero = torch.where(better, zero, best_zero)
  return best_scale, best_zero


def pack_quantized(q: torch.Tensor, bits: int) -> torch.Tensor:
  """Packs codes ``[N, K]`` LSB-first into int32 words (same bits as uint32)."""
  elems_per_word = 32 // bits
  q = q.to(torch.int32).reshape(q.shape[0], -1, elems_per_word)
  packed = torch.zeros(q.shape[:2], dtype=torch.int32, device=q.device)
  for i in range(elems_per_word):
    packed |= q[:, :, i] << (i * bits)
  return packed


def pack_affine_weights(
    weight: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    refine: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantizes and packs a 2D weight matrix [N, K] into uint32-in-int32 words.

  Formula: ``w_approx = scales * q + zeros`` with ``q in [0, 2^bits - 1]``.

  Args:
    weight: Float tensor of shape ``[N, K]``.
    bits: 4 or 8.
    group_size: Number of input features per quantization group. Must divide K
      and be a multiple of ``32 // bits`` (8 for 4-bit, 4 for 8-bit).
    refine: Search for the per-group scale/zero with the lowest squared error
      instead of using min/max (slower to quantize, same speed at inference).

  Returns:
    ``(qweight, scales, zeros)`` where:
      - ``qweight``: ``int32`` tensor of shape ``[N, K // (32 // bits)]``
        holding packed LSB-first unsigned nibbles/bytes.
      - ``scales``: ``float32`` tensor of shape ``[N, K // group_size]``.
      - ``zeros``: ``float32`` tensor of shape ``[N, K // group_size]``.
  """
  if bits not in (4, 8):
    raise ValueError(f"Unsupported quantization bits={bits}; expected 4 or 8.")
  if weight.ndim != 2:
    raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}.")

  N, K = weight.shape
  elems_per_word = 32 // bits
  if K % group_size != 0 or group_size % elems_per_word != 0:
    raise ValueError(
        f"K={K} must be divisible by group_size={group_size}, and group_size "
        f"must be divisible by {elems_per_word}."
    )

  w = weight.detach().to(torch.float32)
  num_groups = K // group_size
  w_g = w.reshape(N, num_groups, group_size)

  qmax = float((1 << bits) - 1)
  scales, zeros = fit_affine_groups(w_g, qmax, refine)
  q = torch.clamp(torch.round((w_g - zeros) / scales), 0.0, qmax).to(torch.int32)
  scales, zeros = scales.squeeze(-1), zeros.squeeze(-1)
  return pack_quantized(q.reshape(N, K), bits), scales.contiguous(), zeros.contiguous()


def unpack_affine_weights(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
  """Dequantizes packed ``(qweight, scales, zeros)`` back to float32 ``[N, K]``."""
  elems_per_word = 32 // bits
  mask = (1 << bits) - 1
  N, k_words = qweight.shape
  K = k_words * elems_per_word

  parts = []
  for i in range(elems_per_word):
    q_i = (qweight >> (i * bits)) & mask
    parts.append(q_i)
  q = torch.stack(parts, dim=-1).reshape(N, K // group_size, group_size).to(torch.float32)
  w = q * scales.unsqueeze(-1) + zeros.unsqueeze(-1)
  return w.reshape(N, K)


class QuantizedLinear(nn.Module):
  """Drop-in replacement for ``nn.Linear`` using W4A32 or W8A32 weights."""

  def __init__(
      self,
      in_features: int,
      out_features: int,
      bits: int = 4,
      group_size: int = 64,
      bias: bool = False,
  ):
    super().__init__()
    self.in_features = in_features
    self.out_features = out_features
    self.bits = bits
    self.group_size = group_size
    elems_per_word = 32 // bits

    self.register_buffer(
        "qweight",
        torch.zeros((out_features, in_features // elems_per_word), dtype=torch.int32),
    )
    self.register_buffer(
        "scales",
        torch.ones((out_features, in_features // group_size), dtype=torch.float32),
    )
    self.register_buffer(
        "zeros",
        torch.zeros((out_features, in_features // group_size), dtype=torch.float32),
    )
    if bias:
      self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
    else:
      self.bias = None

  @classmethod
  def from_linear(
      cls,
      linear: nn.Linear,
      bits: int = 4,
      group_size: int = 64,
      packed: tuple[torch.Tensor, ...] | None = None,
  ) -> "QuantizedLinear":
    """``packed`` replaces the default rounding with ``(qweight, scales, zeros)``."""
    qweight, scales, zeros = packed or pack_affine_weights(
        linear.weight, bits=bits, group_size=group_size, refine=(bits == 4)
    )
    mod = cls(
        in_features=linear.in_features,
        out_features=linear.out_features,
        bits=bits,
        group_size=group_size,
        bias=linear.bias is not None,
    )
    mod.qweight.copy_(qweight)
    mod.scales.copy_(scales)
    mod.zeros.copy_(zeros)
    if linear.bias is not None:
      mod.bias.copy_(linear.bias.detach().to(torch.float32))
    return mod.to(linear.weight.device)

  def _run_gemv(
      self,
      x: torch.Tensor,
      qweight: torch.Tensor,
      scales: torch.Tensor,
      zeros: torch.Tensor,
      bias: torch.Tensor | None,
  ) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32) if orig_dtype != torch.float32 else x

    ops = cuda_ops.basic_ops(x_f32)
    if ops is not None:
      linear = ops.w4a32_linear if self.bits == 4 else ops.w8a32_linear
      out = linear(x_f32, qweight, scales, zeros, bias, self.group_size)
    else:
      w = unpack_affine_weights(
          qweight, scales, zeros, bits=self.bits, group_size=self.group_size
      )
      out = F.linear(x_f32, w, bias)

    return out.to(orig_dtype) if orig_dtype != torch.float32 else out

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self._run_gemv(x, self.qweight, self.scales, self.zeros, self.bias)

  def forward_gelu(self, x: torch.Tensor) -> torch.Tensor:
    """Computes ``gelu(linear(x), approximate="tanh")``, in one kernel on CUDA."""
    ops = cuda_ops.fused_ops(x)
    if ops is not None:
      return ops.quantized_linear_gelu(
          x, self.qweight, self.scales, self.zeros, self.bias, self.group_size, self.bits
      )
    return F.gelu(self.forward(x), approximate="tanh")

  def forward_rows(self, x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Computes linear projection for output rows ``[start, end)`` only."""
    bias_slice = None if self.bias is None else self.bias[start:end]
    return self._run_gemv(
        x,
        self.qweight[start:end],
        self.scales[start:end],
        self.zeros[start:end],
        bias_slice,
    )


def concat_linears(
    linears: Sequence[nn.Linear | QuantizedLinear],
) -> nn.Linear | QuantizedLinear | None:
  """Stacks projections of the same input into one with concatenated outputs.

  Returns ``None`` when the layers are not compatible (mixed types or formats).
  """
  first = linears[0]
  if any(type(m) is not type(first) for m in linears) or any(
      m.in_features != first.in_features or (m.bias is None) != (first.bias is None)
      for m in linears
  ):
    return None
  out_features = sum(m.out_features for m in linears)

  def _cat(name: str) -> torch.Tensor:
    return torch.cat([getattr(m, name).detach() for m in linears], dim=0)

  if isinstance(first, QuantizedLinear):
    if any((m.bits, m.group_size) != (first.bits, first.group_size) for m in linears):
      return None
    merged = QuantizedLinear(1, 1, bits=8, group_size=1)
    merged.in_features, merged.out_features = first.in_features, out_features
    merged.bits, merged.group_size = first.bits, first.group_size
    merged.qweight, merged.scales, merged.zeros = _cat("qweight"), _cat("scales"), _cat("zeros")
    if first.bias is not None:
      del merged.bias
      merged.register_buffer("bias", _cat("bias"))
    return merged

  merged = nn.Linear(1, 1, bias=first.bias is not None)
  merged.in_features, merged.out_features = first.in_features, out_features
  merged.weight = nn.Parameter(_cat("weight"), requires_grad=False)
  if first.bias is not None:
    merged.bias = nn.Parameter(_cat("bias"), requires_grad=False)
  return merged


def model_format(model_name: str) -> tuple[int, int]:
  """The ``(bits, group_size)`` that sounds best within the P4000's 40 ms per frame.

  ``mrt2_small`` is fast enough for 8-bit, which follows the prompt as well as FP32
  does; 4-bit clearly hurts it. The base models only reach real time in 4-bit.
  """
  return {"mrt2_small": (8, 64), "mrt2_tiny": (4, 32)}.get(model_name, (4, 64))


def default_group_size(bits: int) -> int:
  return 32 if bits == 4 else 64


def calibrated_path(checkpoint: str | Path, bits: int, group_size: int) -> Path:
  """Where ``magenta_rt.torch.gptq`` stores the calibrated weights of a checkpoint.

  A folder of its own, because every file next to the checkpoint is listed as a model.
  """
  checkpoint = Path(checkpoint)
  name = f"{checkpoint.stem}_w{bits}_g{group_size}.safetensors"
  return checkpoint.parent / "calibrated" / name


def load_calibrated(
    checkpoint: str | Path, bits: int, group_size: int
) -> dict[str, torch.Tensor] | None:
  """Loads calibrated weights, or returns ``None`` if there are none that fit."""
  path = calibrated_path(checkpoint, bits, group_size)
  if not path.exists():
    if bits == 4 and Path(checkpoint).stem != "mrt3_base":  # gptq can't calibrate MRT3
      logger.info(
          "Using plain 4-bit rounding. For better sound at the same speed, run "
          "`python -m magenta_rt.torch.gptq` once for this model."
      )
    return None
  from safetensors import safe_open

  with safe_open(str(path), framework="pt") as f:
    if (f.metadata() or {}).get("checkpoint_bytes") != str(Path(checkpoint).stat().st_size):
      logger.warning("Ignoring %s: it was made from a different checkpoint", path)
      return None
    tuned = {key: f.get_tensor(key) for key in f.keys()}
  logger.info("Using calibrated %d-bit weights from %s", bits, path)
  return tuned


def is_skipped(name: str, bits: int) -> bool:
  """Whether ``quantize_model`` keeps the layer called ``name`` in FP32 by default."""
  return bits == 4 and not _KEEP_FP32_AT_4_BIT.isdisjoint(name.split("."))


def quantize_model(
    module: nn.Module,
    bits: int = 4,
    group_size: int | None = None,
    skip_names: Iterable[str] | None = None,
    device: torch.device | str | None = None,
    tuned: Mapping[str, torch.Tensor] | None = None,
) -> int:
  """Replaces eligible ``nn.Linear`` submodules in-place with ``QuantizedLinear``.

  Skips linear layers whose ``in_features`` is not divisible by ``group_size``
  or whose full name matches ``skip_names``. By default skips ``to_logits`` and
  ``mulan_adapter`` at 4-bit to preserve logit and style-conditioning fidelity.

  When ``device`` is given, layers are moved there one at a time, quantized, and
  freed, so the full-precision model never has to fit in VRAM: ``mrt2_base`` is
  9.8 GB in FP32, more than an 8 GB card holds. Everything that is not quantized
  is moved afterwards.

  ``tuned`` holds calibrated weights from ``gptq.calibrate`` with the same ``bits``
  and ``group_size``; layers it doesn't contain are rounded normally.

  Returns:
    Number of replaced ``nn.Linear`` layers.
  """
  if group_size is None:
    group_size = default_group_size(bits)
  if skip_names is None:
    skip_set = set(_KEEP_FP32_AT_4_BIT) if bits == 4 else set()
  else:
    skip_set = set(skip_names)
  replaced = 0

  def _recurse(parent: nn.Module, prefix: str) -> None:
    nonlocal replaced
    for name, child in list(parent.named_children()):
      full_name = f"{prefix}.{name}" if prefix else name
      if full_name in skip_set or name in skip_set:
        continue
      if isinstance(child, nn.Linear):
        if child.in_features % group_size == 0:
          if device is not None:
            child.to(device)
          packed = None
          if tuned is not None and f"{full_name}.qweight" in tuned:
            packed = tuple(tuned[f"{full_name}.{k}"] for k in ("qweight", "scales", "zeros"))
          setattr(
              parent,
              name,
              QuantizedLinear.from_linear(
                  child, bits=bits, group_size=group_size, packed=packed
              ),
          )
          replaced += 1
      else:
        _recurse(child, full_name)

  _recurse(module, "")
  if device is not None:
    module.to(device)
    if torch.device(device).type == "cuda":
      torch.cuda.empty_cache()
  logger.info(
      "Quantized %d Linear layers to W%dA32 (group_size=%d, cuda_ext=%s)",
      replaced,
      bits,
      group_size,
      has_cuda_extension(),
  )
  return replaced
