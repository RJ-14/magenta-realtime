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
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

try:
  import magenta_rt_cuda as _cuda_ops
except ImportError:
  _cuda_ops = None


def has_cuda_extension() -> bool:
  """Returns True if the compiled magenta_rt_cuda extension is available."""
  return _cuda_ops is not None


def pack_affine_weights(
    weight: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Quantizes and packs a 2D weight matrix [N, K] into uint32-in-int32 words.

  Formula: ``w_approx = scales * q + zeros`` with ``q in [0, 2^bits - 1]``.

  Args:
    weight: Float tensor of shape ``[N, K]``.
    bits: 4 or 8.
    group_size: Number of input features per quantization group. Must divide K
      and be a multiple of ``32 // bits`` (8 for 4-bit, 4 for 8-bit).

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

  w_min = w_g.amin(dim=-1)
  w_max = w_g.amax(dim=-1)
  qmax = float((1 << bits) - 1)

  span = w_max - w_min
  scales = torch.where(span > 0, span / qmax, torch.ones_like(span))
  zeros = w_min

  q = torch.round((w_g - zeros.unsqueeze(-1)) / scales.unsqueeze(-1))
  q = torch.clamp(q, 0.0, qmax).to(torch.int32)
  q = q.reshape(N, K // elems_per_word, elems_per_word)

  # Pack LSB-first into int32 (bit-identical to uint32 bit pattern).
  packed = torch.zeros((N, K // elems_per_word), dtype=torch.int32, device=w.device)
  for i in range(elems_per_word):
    packed = packed | (q[:, :, i] << (i * bits))

  return packed.contiguous(), scales.contiguous(), zeros.contiguous()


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
  ) -> "QuantizedLinear":
    qweight, scales, zeros = pack_affine_weights(
        linear.weight, bits=bits, group_size=group_size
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

    if _cuda_ops is not None and x_f32.is_cuda:
      magentart_ns = getattr(torch.ops, "magentart", None)
      if self.bits == 4:
        if magentart_ns is not None and hasattr(magentart_ns, "w4a32_linear"):
          out = magentart_ns.w4a32_linear(
              x_f32, qweight, scales, zeros, bias, self.group_size
          )
        else:
          out = _cuda_ops.w4a32_linear(
              x_f32, qweight, scales, zeros, bias, self.group_size
          )
      else:
        if magentart_ns is not None and hasattr(magentart_ns, "w8a32_linear"):
          out = magentart_ns.w8a32_linear(
              x_f32, qweight, scales, zeros, bias, self.group_size
          )
        else:
          out = _cuda_ops.w8a32_linear(
              x_f32, qweight, scales, zeros, bias, self.group_size
          )
    else:
      w = unpack_affine_weights(
          qweight, scales, zeros, bits=self.bits, group_size=self.group_size
      )
      out = F.linear(x_f32, w, bias)

    return out.to(orig_dtype) if orig_dtype != torch.float32 else out

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self._run_gemv(x, self.qweight, self.scales, self.zeros, self.bias)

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


def quantize_model(
    module: nn.Module,
    bits: int = 4,
    group_size: int | None = None,
    skip_names: Iterable[str] | None = None,
) -> int:
  """Replaces eligible ``nn.Linear`` submodules in-place with ``QuantizedLinear``.

  Skips linear layers whose ``in_features`` is not divisible by ``group_size``
  or whose full name matches ``skip_names``. By default skips ``to_logits`` and
  ``mulan_adapter`` at 4-bit to preserve logit and style-conditioning fidelity.

  Returns:
    Number of replaced ``nn.Linear`` layers.
  """
  if group_size is None:
    group_size = 32 if bits == 4 else 64
  if skip_names is None:
    skip_set = {"to_logits", "mulan_adapter"} if bits == 4 else set()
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
          setattr(
              parent,
              name,
              QuantizedLinear.from_linear(child, bits=bits, group_size=group_size),
          )
          replaced += 1
      else:
        _recurse(child, full_name)

  _recurse(module, "")
  logger.info(
      "Quantized %d Linear layers to W%dA32 (group_size=%d, cuda_ext=%s)",
      replaced,
      bits,
      group_size,
      has_cuda_extension(),
  )
  return replaced
