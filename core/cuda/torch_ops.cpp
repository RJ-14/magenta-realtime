// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// @file torch_ops.cpp
/// @brief The `magenta_rt_cuda` Python module. Importing it registers
/// `torch.ops.magentart.*`; the basic ops are also exposed as plain functions.

#include <torch/extension.h>

#include "torch_library_ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Magenta RealTime Pascal-friendly W4A32/W8A32 + fused CUDA kernels";
  m.def("w4a32_linear", &magentart::ops::w4a32_linear, "W4A32 quantized linear (CUDA)");
  m.def("w8a32_linear", &magentart::ops::w8a32_linear, "W8A32 quantized linear (CUDA)");
  m.def("rmsnorm", &magentart::ops::rmsnorm, "Fused RMSNorm (CUDA)");
  m.def("kv_cache_update", &magentart::ops::kv_cache_update,
        "Fused circular KV-cache update (CUDA)");
}
