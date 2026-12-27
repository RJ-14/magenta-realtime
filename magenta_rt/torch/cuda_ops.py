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

"""Single access point for the compiled ``torch.ops.magentart`` CUDA kernels.

Callers ask ``fused_ops(x)`` / ``basic_ops(x)`` for an op namespace and fall back
to plain PyTorch when it returns ``None`` (CPU tensors, non-float32 tensors, or
an extension that is missing or older than this checkout).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

_BASIC_OPS = ("w4a32_linear", "w8a32_linear", "rmsnorm", "kv_cache_update")
_FUSED_OPS = ("attention_step", "sample_topk", "rmsnorm_add", "quantized_linear_gelu")

# Limits of the fused kernels (kAttnMaxDim / kAttnMaxRows / kSampleMaxVocab in
# core/cuda/w4a32_gemv.cuh).
MAX_ATTENTION_DIM = 256
MAX_ATTENTION_ROWS = 128
MAX_SAMPLE_VOCAB = 1024


def _load(names: tuple[str, ...]) -> Any | None:
  try:
    import magenta_rt_cuda  # noqa: F401  (importing registers torch.ops.magentart)
  except ImportError:
    return None
  namespace = torch.ops.magentart
  return namespace if all(hasattr(namespace, n) for n in names) else None


_basic = _load(_BASIC_OPS)
_fused = _load(_FUSED_OPS)
if _basic is not None and _fused is None:
  logger.warning(
      "The installed magenta_rt_cuda extension predates the fused attention and "
      "sampling kernels, so inference will run slower than it could. Rebuild it: "
      "pip install --no-build-isolation --force-reinstall --no-deps ./core/cuda"
  )


def has_cuda_extension() -> bool:
  """Returns True if the compiled magenta_rt_cuda extension is available."""
  return _basic is not None


def has_fused_ops() -> bool:
  """Returns True if the extension also provides the fused per-step kernels."""
  return _fused is not None


def _usable(x: torch.Tensor) -> bool:
  return x.is_cuda and x.dtype == torch.float32


def basic_ops(x: torch.Tensor) -> Any | None:
  return _basic if _basic is not None and _usable(x) else None


def fused_ops(x: torch.Tensor) -> Any | None:
  return _fused if _fused is not None and _usable(x) else None
