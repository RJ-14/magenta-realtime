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

"""PyTorch / CUDA streaming inference backend for Magenta RealTime.

Designed for Windows and Linux NVIDIA GPUs, including Pascal (sm_61 / Quadro
P4000) via W4A32/W8A32 group-wise weight-only quantization and CUDA Graphs.
"""

from .depthformer import Depthformer, DepthformerConfig, DepthformerState
from .load_weights import (
    load_checkpoint_weights,
    load_jax_safetensors_dict,
    load_spectrostream_encoder_weights,
)
from .quantize import QuantizedLinear, quantize_model
from .spectrostream import (
    SpectroStreamDecoder,
    SpectroStreamEncoder,
    SpectroStreamEncoderState,
    SpectroStreamState,
)
from .system import (
    MagentaRTA2ATorchSystem,
    MagentaRTTorchSampler,
    MagentaRTTorchSystem,
    MidiNoteTracker,
    TorchRealtimeEngine,
    build_mrt2_conditioning_frame,
    build_mrt3_conditioning_frame,
)

__all__ = [
    "Depthformer",
    "DepthformerConfig",
    "DepthformerState",
    "MagentaRTA2ATorchSystem",
    "MagentaRTTorchSampler",
    "MagentaRTTorchSystem",
    "MidiNoteTracker",
    "QuantizedLinear",
    "SpectroStreamDecoder",
    "SpectroStreamEncoder",
    "SpectroStreamEncoderState",
    "SpectroStreamState",
    "TorchRealtimeEngine",
    "build_mrt2_conditioning_frame",
    "build_mrt3_conditioning_frame",
    "load_checkpoint_weights",
    "load_jax_safetensors_dict",
    "load_spectrostream_encoder_weights",
    "quantize_model",
]
