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
// 4 warps/block (128 threads) with ZERO shared memory gives maximum SM
// occupancy on Pascal (sm_61 / Quadro P4000, 64 warps/SM).
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

inline int log2_pow2(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while ((v >>= 1) != 0) ++s;
  return s;
}

/// Fast exact uint4/uint8 -> float32 conversion without slow I2F on Pascal.
/// IEEE-754 float32 0x4B000000 = 2^23 = 8388608.0f; OR'ing an integer n in
/// [0, 255] into the low mantissa bits gives exact (8388608.0f + n).
__device__ __forceinline__ float u4_to_f32(uint32_t nibble) {
  return __uint_as_float(0x4B000000u | nibble) - 8388608.0f;
}

/// Unpack 8 x 4-bit unsigned nibbles using dual accumulators (breaks FMA
/// latency chains on Pascal) and zero I2F instructions.
__device__ __forceinline__ void accum_8x4bit(
    uint32_t packed,
    const float4 x0,
    const float4 x1,
    float scale,
    float zero,
    float& acc) {
  float d0 = x0.x * u4_to_f32(packed & 0xFu);
  float d1 = x0.y * u4_to_f32((packed >> 4) & 0xFu);
  d0 = fmaf(x0.z, u4_to_f32((packed >> 8) & 0xFu), d0);
  d1 = fmaf(x0.w, u4_to_f32((packed >> 12) & 0xFu), d1);
  d0 = fmaf(x1.x, u4_to_f32((packed >> 16) & 0xFu), d0);
  d1 = fmaf(x1.y, u4_to_f32((packed >> 20) & 0xFu), d1);
  d0 = fmaf(x1.z, u4_to_f32((packed >> 24) & 0xFu), d0);
  d1 = fmaf(x1.w, u4_to_f32((packed >> 28) & 0xFu), d1);

  const float sum_x =
      (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
  acc = fmaf(scale, d0 + d1, fmaf(zero, sum_x, acc));
}

/// High-bandwidth Pascal (sm_61) W4A32 GEMV kernel:
/// - Zero shared memory & zero __syncthreads() -> full SM occupancy; x (12-32 KB)
///   stays resident in GP104's 2 MB L2 + L1 read-only cache via __ldg().
/// - 128-bit uint4 coalesced weight loads (32 x 4-bit weights per load).
/// - Zero I2F instructions via IEEE-754 bit-OR conversion.
/// - Dual FMA accumulators + 1-cycle bit-shift group indexing.
template <bool kUseVec4>
__global__ void w4a32_gemv_fast_kernel(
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
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  const int m = blockIdx.y;

  if (n >= N || m >= M) return;

  const int k_words = K >> 3;
  const int num_groups = (group_shift >= 0) ? (k_words >> group_shift) : (k_words / words_per_group);

  const float4* x_f4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;

  float acc = 0.0f;

  if constexpr (kUseVec4) {
    const int k_u4 = k_words >> 2;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    const int u4_group_shift = group_shift - 2;

    for (int idx = lane_id; idx < k_u4; idx += kWarpSize) {
      const uint4 w4 = __ldg(w_u4 + idx);
      const int g = idx >> u4_group_shift;
      const float scale = __ldg(s_row + g);
      const float zero = __ldg(z_row + g);

      const int f4_base = idx << 3;
      accum_8x4bit(w4.x, __ldg(x_f4 + f4_base + 0), __ldg(x_f4 + f4_base + 1), scale, zero, acc);
      accum_8x4bit(w4.y, __ldg(x_f4 + f4_base + 2), __ldg(x_f4 + f4_base + 3), scale, zero, acc);
      accum_8x4bit(w4.z, __ldg(x_f4 + f4_base + 4), __ldg(x_f4 + f4_base + 5), scale, zero, acc);
      accum_8x4bit(w4.w, __ldg(x_f4 + f4_base + 6), __ldg(x_f4 + f4_base + 7), scale, zero, acc);
    }
  } else {
    for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
      const uint32_t packed = __ldg(w_row + w_idx);
      const int g = (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);
      const float scale = __ldg(s_row + g);
      const float zero = __ldg(z_row + g);
      const int f4_base = w_idx << 1;
      accum_8x4bit(packed, __ldg(x_f4 + f4_base), __ldg(x_f4 + f4_base + 1), scale, zero, acc);
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    if (bias != nullptr) {
      acc += __ldg(bias + n);
    }
    y[static_cast<size_t>(m) * N + n] = acc;
  }
}

/// High-bandwidth Pascal (sm_61) W8A32 GEMV kernel (zero shared memory, __ldg,
/// zero I2F via IEEE-754 bit-OR).
__global__ void w8a32_gemv_fast_kernel(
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
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  const int m = blockIdx.y;

  if (n >= N || m >= M) return;

  const int k_words = K >> 2;
  const int num_groups = K / (words_per_group << 2);

  const float4* x_f4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);
  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;

  float acc = 0.0f;

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const uint32_t packed = __ldg(w_row + w_idx);
    const int g = (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);
    const float scale = __ldg(s_row + g);
    const float zero = __ldg(z_row + g);
    const float4 xv = __ldg(x_f4 + w_idx);

    float d0 = xv.x * u4_to_f32(packed & 0xFFu);
    float d1 = xv.y * u4_to_f32((packed >> 8) & 0xFFu);
    d0 = fmaf(xv.z, u4_to_f32((packed >> 16) & 0xFFu), d0);
    d1 = fmaf(xv.w, u4_to_f32((packed >> 24) & 0xFFu), d1);
    const float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
    acc = fmaf(scale, d0 + d1, fmaf(zero, sum_x, acc));
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    if (bias != nullptr) {
      acc += __ldg(bias + n);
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
  const bool can_vec4 = (group_shift >= 2) && ((k_words & 3) == 0);

  if (can_vec4) {
    w4a32_gemv_fast_kernel<true><<<grid, block, 0, stream>>>(
        x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
  } else {
    w4a32_gemv_fast_kernel<false><<<grid, block, 0, stream>>>(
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

  w8a32_gemv_fast_kernel<<<grid, block, 0, stream>>>(
      x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
}

}  // namespace cuda
}  // namespace magentart
