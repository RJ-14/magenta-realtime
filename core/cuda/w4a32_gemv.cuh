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

#include <cstdint>
#include <cuda_runtime.h>

namespace magentart {
namespace cuda {

/// Launch W4A32 (4-bit affine weight-only, FP32 activation/accumulation) GEMV.
///
/// Designed for NVIDIA Pascal (sm_61, e.g., Quadro P4000) and newer GPUs:
/// avoids FP16 Tensor Core instructions and uses pure FP32 FMA + warp-shuffle
/// reductions so batch=1..4 streaming inference is memory-bandwidth bound.
///
/// Tensor layouts:
///   x:        [M, K]                float32 (contiguous)
///   qweight:  [N, K / 8]            uint32  (8 unsigned 4-bit nibbles, LSB-first)
///   scales:   [N, K / group_size]   float32
///   zeros:    [N, K / group_size]   float32 (additive bias: w = scale * q + zero)
///   bias:     [N] or nullptr        float32 (optional linear bias)
///   y:        [M, N]                float32 (output)
///
/// Constraints:
///   - K must be a multiple of group_size
///   - group_size must be a multiple of 8 (typically 32 or 64)
void launch_w4a32_gemv(
    const float* x,
    const uint32_t* qweight,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

/// Launch W8A32 (8-bit affine weight-only, FP32 activation/accumulation) GEMV.
///
/// Tensor layouts:
///   x:        [M, K]                float32 (contiguous)
///   qweight:  [N, K / 4]            uint32  (4 unsigned 8-bit bytes, LSB-first)
///   scales:   [N, K / group_size]   float32
///   zeros:    [N, K / group_size]   float32 (additive bias: w = scale * q + zero)
///   bias:     [N] or nullptr        float32 (optional linear bias)
///   y:        [M, N]                float32 (output)
void launch_w8a32_gemv(
    const float* x,
    const uint32_t* qweight,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    cudaStream_t stream = nullptr);

/// Fused single-pass RMSNorm: y[m, d] = x[m, d] * rsqrt(mean(x[m]^2) + eps) * scale[d].
void launch_rmsnorm(
    const float* x,
    const float* scale,
    float* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream = nullptr);

/// Fused circular KV-cache update for [B, H, C, D_h] caches.
/// Writes k_new/v_new [B, H, 1, D_h] into slot (pos % C), sets mask[b, slot] = true,
/// and increments *pos in-place (100% CUDA-Graph safe, replaces 3x index_copy_ + add_).
void launch_kv_cache_update(
    float* k_cache,
    float* v_cache,
    bool* mask_cache,
    int64_t* pos,
    const float* k_new,
    const float* v_new,
    int B,
    int H,
    int C,
    int D_h,
    cudaStream_t stream = nullptr);

}  // namespace cuda
}  // namespace magentart
