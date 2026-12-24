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
#ifdef MAGENTART_HOST_SIM
#include "cuda_host_sim.h"
#else
#include <cuda_runtime.h>
#endif

namespace magentart {
namespace cuda {

/// Activation applied to the GEMV output inside the kernel.
enum Activation : int {
  kActivationNone = 0,
  kActivationGeluTanh = 1,
};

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
///   - group_size must be a power of two spanning 1 to 32 packed words: [8, 256]
///     for 4-bit, [4, 128] for 8-bit (typically 32 or 64)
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
    cudaStream_t stream = nullptr,
    int activation = kActivationNone);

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
    cudaStream_t stream = nullptr,
    int activation = kActivationNone);

/// Fused single-pass RMSNorm: y[m, d] = x[m, d] * rsqrt(mean(x[m]^2) + eps) * scale[d].
/// When ``residual`` is set, y[m, d] = residual[m, d] + rmsnorm(x)[m, d].
void launch_rmsnorm(
    const float* x,
    const float* scale,
    float* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream = nullptr,
    const float* residual = nullptr);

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

/// One streaming attention step fused into a single kernel (plus a one-thread
/// position increment). For every head it applies RoPE and query scaling, writes
/// k_new/v_new into the circular cache, and computes
/// ``ctx = softmax([sinks, q . K]) @ [sink_v, V]``.
///
/// The cache mask is written (so state stays interchangeable with the unfused
/// PyTorch path) but never read: filling is strictly sequential, so slot ``c``
/// is valid iff ``pos >= C || c <= pos``.
struct AttentionStepArgs {
  const float* q;        // [B, H, D]
  const float* k_new;    // [B, H, D]
  const float* v_new;    // [B, H, D]
  float* k_cache;        // [B, H, C, D]
  float* v_cache;        // [B, H, C, D]
  bool* mask;            // [B, C] or nullptr
  int64_t* pos;          // [1], incremented; unused when static_pos >= 0
  const float* q_scale;  // [D]
  const float* sink_k;   // [S, H, D] or nullptr
  const float* sink_v;   // [S, H, D] or nullptr
  const float* sink_scalars;    // [H] or nullptr (one extra logit, no value)
  const double* rope_inv_freq;  // [D / 2] or nullptr
  float* ctx;            // [B, H, D]
  int B;
  int H;
  int C;
  int D;
  int S;                 // number of sink embeddings
  float dad_rate;        // distance-aware dropout; <= 0 disables
  float dad_alpha;
  int static_pos;        // >= 0: position known at capture time (depth decoder)
};
constexpr int kAttnMaxDim = 256;
constexpr int kAttnMaxRows = 128;  // S (or 1 sink scalar) + C
void launch_attention_step(const AttentionStepArgs& args, cudaStream_t stream = nullptr);

/// Fused soft-cap + top-k + Gumbel-argmax sampling over [B, V] logits:
///   l = cap * tanh(l / cap);  keep l >= kth_largest(l);  argmax(l + T * gumbel)
/// Writes ``argmax + min_valid`` to out[B]. ``cap <= 0`` disables soft-capping.
constexpr int kSampleMaxVocab = 1024;
void launch_sample_topk(
    const float* logits,
    const float* gumbel,
    const float* temperature,
    const int32_t* top_k,
    int32_t* out,
    int B,
    int V,
    float cap,
    int min_valid,
    cudaStream_t stream = nullptr);

}  // namespace cuda
}  // namespace magentart
