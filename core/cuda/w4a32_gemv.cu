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

#include "w4a32_gemv.cuh"

namespace magentart {
namespace cuda {

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;  // 256
// Pascal sm_61 has 48 KB shared memory per SM; 12288 floats = 48 KB max,
// so keep shared-memory x cache <= 8192 floats (32 KB) to allow high occupancy.
constexpr int kMaxSmemK = 8192;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

/// Fast power-of-two log2 on host (returns -1 if not a power of two).
inline int log2_pow2(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while ((v >>= 1) != 0) ++s;
  return s;
}

/// Unpack 8 x 4-bit unsigned nibbles from one uint32_t and accumulate:
///   dot_q += sum_{i=0..7} x_i * q_i
///   sum_x += sum_{i=0..7} x_i
/// Factoring scale & zero out of the 8-element inner loop cuts FP32 FMAs in
/// half on Pascal (sm_61).
__device__ __forceinline__ void accum_8x4bit(
    uint32_t packed,
    const float4 x0,
    const float4 x1,
    float scale,
    float zero,
    float& acc) {
  float dot_q = 0.0f;
  dot_q = fmaf(x0.x, static_cast<float>(packed & 0xFu), dot_q);
  dot_q = fmaf(x0.y, static_cast<float>((packed >> 4) & 0xFu), dot_q);
  dot_q = fmaf(x0.z, static_cast<float>((packed >> 8) & 0xFu), dot_q);
  dot_q = fmaf(x0.w, static_cast<float>((packed >> 12) & 0xFu), dot_q);
  dot_q = fmaf(x1.x, static_cast<float>((packed >> 16) & 0xFu), dot_q);
  dot_q = fmaf(x1.y, static_cast<float>((packed >> 20) & 0xFu), dot_q);
  dot_q = fmaf(x1.z, static_cast<float>((packed >> 24) & 0xFu), dot_q);
  dot_q = fmaf(x1.w, static_cast<float>((packed >> 28) & 0xFu), dot_q);

  const float sum_x =
      (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
  acc = fmaf(scale, dot_q, fmaf(zero, sum_x, acc));
}

/// Optimized Pascal (sm_61) W4A32 GEMV kernel:
/// - Cooperatively caches x[m, 0..K) in shared memory across 8 warps (eliminates
///   8x redundant global reads of x).
/// - Uses vectorized 128-bit (uint4 = 32 x 4-bit weights) coalesced loads from
///   qweight whenever k_words is a multiple of 4 (true for all K multiple of 32).
/// - Replaces 32-bit integer division by words_per_group with a 1-cycle bitshift.
/// - Factors scale and zero outside the 8-nibble inner FMA loop.
template <bool kUseSmem, bool kUseVec4>
__global__ void w4a32_gemv_opt_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int group_shift,
    int words_per_group) {
  extern __shared__ float s_x[];

  const int m = blockIdx.y;
  if (m >= M) return;

  const float* x_row = x + static_cast<size_t>(m) * K;

  if constexpr (kUseSmem) {
    // Cooperative vectorized float4 load of x_row into shared memory.
    const int k_vec4 = K >> 2;
    const float4* x_v4 = reinterpret_cast<const float4*>(x_row);
    float4* sx_v4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < k_vec4; i += kThreadsPerBlock) {
      sx_v4[i] = x_v4[i];
    }
    __syncthreads();
  }

  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  if (n >= N) return;

  const float* x_src = kUseSmem ? s_x : x_row;
  const int k_words = K >> 3;
  const int num_groups = k_words >> group_shift;

  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;

  float acc = 0.0f;

  if constexpr (kUseVec4) {
    // Each lane loads 1 x uint4 = 4 uint32_t words = 32 x 4-bit weights (16 bytes).
    // Since group_size >= 32 (words_per_group >= 4), all 4 words in a uint4
    // belong to the EXACT same quantization group -> 1 scale + 1 zero load per 32 weights!
    const int k_u4 = k_words >> 2;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x_f4 = reinterpret_cast<const float4*>(x_src);
    const int u4_group_shift = group_shift - 2;

    for (int idx = lane_id; idx < k_u4; idx += kWarpSize) {
      const uint4 w4 = w_u4[idx];
      const int g = idx >> u4_group_shift;
      const float scale = s_row[g];
      const float zero = z_row[g];

      const int f4_base = idx << 3;  // 32 floats = 8 x float4
      accum_8x4bit(w4.x, x_f4[f4_base + 0], x_f4[f4_base + 1], scale, zero, acc);
      accum_8x4bit(w4.y, x_f4[f4_base + 2], x_f4[f4_base + 3], scale, zero, acc);
      accum_8x4bit(w4.z, x_f4[f4_base + 4], x_f4[f4_base + 5], scale, zero, acc);
      accum_8x4bit(w4.w, x_f4[f4_base + 6], x_f4[f4_base + 7], scale, zero, acc);
    }
  } else {
    const float4* x_f4 = reinterpret_cast<const float4*>(x_src);
    for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
      const uint32_t packed = w_row[w_idx];
      const int g = (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);
      const float scale = s_row[g];
      const float zero = z_row[g];
      const int f4_base = w_idx << 1;
      accum_8x4bit(packed, x_f4[f4_base], x_f4[f4_base + 1], scale, zero, acc);
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    if (bias != nullptr) {
      acc += bias[n];
    }
    y[static_cast<size_t>(m) * N + n] = acc;
  }
}

/// Optimized Pascal (sm_61) W8A32 GEMV kernel with shared-memory x cache,
/// bit-shift group indexing, and factored scale/zero accumulation.
template <bool kUseSmem>
__global__ void w8a32_gemv_opt_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int group_shift,
    int words_per_group) {
  extern __shared__ float s_x[];

  const int m = blockIdx.y;
  if (m >= M) return;

  const float* x_row = x + static_cast<size_t>(m) * K;
  if constexpr (kUseSmem) {
    const int k_vec4 = K >> 2;
    const float4* x_v4 = reinterpret_cast<const float4*>(x_row);
    float4* sx_v4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < k_vec4; i += kThreadsPerBlock) {
      sx_v4[i] = x_v4[i];
    }
    __syncthreads();
  }

  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  if (n >= N) return;

  const float* x_src = kUseSmem ? s_x : x_row;
  const int k_words = K >> 2;
  const int num_groups = K / (words_per_group << 2);

  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;
  const float4* x_f4 = reinterpret_cast<const float4*>(x_src);

  float acc = 0.0f;

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const uint32_t packed = w_row[w_idx];
    const int g = (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);
    const float scale = s_row[g];
    const float zero = z_row[g];
    const float4 xv = x_f4[w_idx];

    float dot_q = 0.0f;
    dot_q = fmaf(xv.x, static_cast<float>(packed & 0xFFu), dot_q);
    dot_q = fmaf(xv.y, static_cast<float>((packed >> 8) & 0xFFu), dot_q);
    dot_q = fmaf(xv.z, static_cast<float>((packed >> 16) & 0xFFu), dot_q);
    dot_q = fmaf(xv.w, static_cast<float>((packed >> 24) & 0xFFu), dot_q);
    const float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
    acc = fmaf(scale, dot_q, fmaf(zero, sum_x, acc));
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    if (bias != nullptr) {
      acc += bias[n];
    }
    y[static_cast<size_t>(m) * N + n] = acc;
  }
}

}  // namespace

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
    cudaStream_t stream) {
  dim3 block(kThreadsPerBlock);
  dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);

  const int words_per_group = group_size >> 3;
  const int group_shift = log2_pow2(words_per_group);
  const int k_words = K >> 3;
  const bool can_smem = (K <= kMaxSmemK) && ((K & 3) == 0);
  // uint4 path requires group_size >= 32 (words_per_group >= 4, power of 2) and K % 32 == 0.
  const bool can_vec4 = (group_shift >= 2) && ((k_words & 3) == 0);
  const size_t smem_bytes = can_smem ? static_cast<size_t>(K) * sizeof(float) : 0;

  if (can_smem && can_vec4) {
    w4a32_gemv_opt_kernel<true, true><<<grid, block, smem_bytes, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  } else if (can_smem) {
    w4a32_gemv_opt_kernel<true, false><<<grid, block, smem_bytes, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  } else if (can_vec4) {
    w4a32_gemv_opt_kernel<false, true><<<grid, block, 0, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  } else {
    w4a32_gemv_opt_kernel<false, false><<<grid, block, 0, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  }
}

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
    cudaStream_t stream) {
  dim3 block(kThreadsPerBlock);
  dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);

  const int words_per_group = group_size >> 2;
  const int group_shift = log2_pow2(words_per_group);
  const bool can_smem = (K <= kMaxSmemK) && ((K & 3) == 0);
  const size_t smem_bytes = can_smem ? static_cast<size_t>(K) * sizeof(float) : 0;

  if (can_smem) {
    w8a32_gemv_opt_kernel<true><<<grid, block, smem_bytes, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  } else {
    w8a32_gemv_opt_kernel<false><<<grid, block, 0, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  }
}

}  // namespace cuda
}  // namespace magentart
