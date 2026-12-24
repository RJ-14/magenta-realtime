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
#pragma once

/// @file kernel_common.cuh
/// @brief Helpers shared by the Magenta RealTime CUDA kernels.
///
/// Kernels are launched through ``MAGENTART_LAUNCH`` instead of the raw
/// ``<<<...>>>`` syntax so that ``core/cuda/tests/`` can compile the exact same
/// kernel sources with a plain C++ compiler and check them on machines without
/// an NVIDIA GPU (see ``tests/cuda_host_sim.h``).

#include <cstdint>

#ifdef MAGENTART_HOST_SIM
#include "cuda_host_sim.h"
#else
#include <cuda_runtime.h>
#define MAGENTART_LAUNCH(kernel, grid, block, stream, ...) \
  kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)
#endif

namespace magentart {
namespace cuda {

constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

/// Butterfly reductions: every lane receives the result (no broadcast needed).
__device__ __forceinline__ float warp_all_sum(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_all_max(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
  }
  return val;
}

__device__ __forceinline__ float gelu_tanh(float v) {
  // 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))
  const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
  return 0.5f * v * (1.0f + tanhf(inner));
}

}  // namespace cuda
}  // namespace magentart
