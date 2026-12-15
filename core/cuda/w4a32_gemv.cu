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
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;  // 128
// Each warp computes 4 output rows simultaneously, reusing each loaded x
// vector 4x in registers while keeping qweight loads 100% 128-byte coalesced
// (32 lanes x 1 uint32_t = 128 bytes = 1 cache line per row).
constexpr int kRowsPerWarp = 4;
constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;  // 16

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

/// Fast exact uint4/uint8 -> float32 without slow I2F on Pascal (sm_61).
__device__ __forceinline__ float u4_to_f32(uint32_t nibble) {
  return __uint_as_float(0x4B000000u | nibble) - 8388608.0f;
}

__device__ __forceinline__ void accum_8x4bit(
    uint32_t packed,
    const float4 x0,
    const float4 x1,
    float sum_x,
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
  acc = fmaf(scale, d0 + d1, fmaf(zero, sum_x, acc));
}

/// High-bandwidth Pascal (sm_61) W4A32 GEMV kernel:
/// - 4 rows per warp -> 4x register reuse of x0, x1, and sum_x!
/// - 1 uint32_t (8 x 4-bit weights) per lane -> 32 lanes = 128 bytes = 1 exact
///   coalesced L2/DRAM cache line per weight row, and 4x smaller x stride than uint4.
/// - Zero shared memory, zero __syncthreads(), zero I2F instructions.
__global__ void w4a32_gemv_4row_kernel(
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
  const int n0 = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
  const int m = blockIdx.y;

  if (n0 >= N || m >= M) return;

  const int k_words = K >> 3;
  const int num_groups =
      (group_shift >= 0) ? (k_words >> group_shift) : (k_words / words_per_group);

  const float4* x_f4 =
      reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);

  // Clamp row indices for partial tail warps (rare; all transformer dims % 4 == 0).
  const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;
  const int n2 = (n0 + 2 < N) ? (n0 + 2) : n0;
  const int n3 = (n0 + 3 < N) ? (n0 + 3) : n0;

  const uint32_t* w0 = qweight + static_cast<size_t>(n0) * k_words;
  const uint32_t* w1 = qweight + static_cast<size_t>(n1) * k_words;
  const uint32_t* w2 = qweight + static_cast<size_t>(n2) * k_words;
  const uint32_t* w3 = qweight + static_cast<size_t>(n3) * k_words;

  const float* s0 = scales + static_cast<size_t>(n0) * num_groups;
  const float* s1 = scales + static_cast<size_t>(n1) * num_groups;
  const float* s2 = scales + static_cast<size_t>(n2) * num_groups;
  const float* s3 = scales + static_cast<size_t>(n3) * num_groups;

  const float* z0 = zeros + static_cast<size_t>(n0) * num_groups;
  const float* z1 = zeros + static_cast<size_t>(n1) * num_groups;
  const float* z2 = zeros + static_cast<size_t>(n2) * num_groups;
  const float* z3 = zeros + static_cast<size_t>(n3) * num_groups;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const int f4_base = w_idx << 1;
    const float4 x0 = __ldg(x_f4 + f4_base);
    const float4 x1 = __ldg(x_f4 + f4_base + 1);
    const float sum_x =
        (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);

    const int g =
        (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);

    // Issue all 4 coalesced 128-byte weight loads back-to-back to hide DRAM latency.
    const uint32_t p0 = __ldg(w0 + w_idx);
    const uint32_t p1 = __ldg(w1 + w_idx);
    const uint32_t p2 = __ldg(w2 + w_idx);
    const uint32_t p3 = __ldg(w3 + w_idx);

    accum_8x4bit(p0, x0, x1, sum_x, __ldg(s0 + g), __ldg(z0 + g), acc0);
    accum_8x4bit(p1, x0, x1, sum_x, __ldg(s1 + g), __ldg(z1 + g), acc1);
    accum_8x4bit(p2, x0, x1, sum_x, __ldg(s2 + g), __ldg(z2 + g), acc2);
    accum_8x4bit(p3, x0, x1, sum_x, __ldg(s3 + g), __ldg(z3 + g), acc3);
  }

  acc0 = warp_reduce_sum(acc0);
  acc1 = warp_reduce_sum(acc1);
  acc2 = warp_reduce_sum(acc2);
  acc3 = warp_reduce_sum(acc3);

  if (lane_id == 0) {
    float* y_row = y + static_cast<size_t>(m) * N;
    if (bias != nullptr) {
      acc0 += __ldg(bias + n0);
      acc1 += __ldg(bias + n1);
      acc2 += __ldg(bias + n2);
      acc3 += __ldg(bias + n3);
    }
    y_row[n0] = acc0;
    if (n0 + 1 < N) y_row[n0 + 1] = acc1;
    if (n0 + 2 < N) y_row[n0 + 2] = acc2;
    if (n0 + 3 < N) y_row[n0 + 3] = acc3;
  }
}

/// High-bandwidth Pascal (sm_61) W8A32 GEMV kernel (4 rows/warp, coalesced).
__global__ void w8a32_gemv_4row_kernel(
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
  const int n0 = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
  const int m = blockIdx.y;

  if (n0 >= N || m >= M) return;

  const int k_words = K >> 2;
  const int num_groups = K / (words_per_group << 2);

  const float4* x_f4 =
      reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K);

  const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;
  const int n2 = (n0 + 2 < N) ? (n0 + 2) : n0;
  const int n3 = (n0 + 3 < N) ? (n0 + 3) : n0;

  const uint32_t* w0 = qweight + static_cast<size_t>(n0) * k_words;
  const uint32_t* w1 = qweight + static_cast<size_t>(n1) * k_words;
  const uint32_t* w2 = qweight + static_cast<size_t>(n2) * k_words;
  const uint32_t* w3 = qweight + static_cast<size_t>(n3) * k_words;

  const float* s0 = scales + static_cast<size_t>(n0) * num_groups;
  const float* s1 = scales + static_cast<size_t>(n1) * num_groups;
  const float* s2 = scales + static_cast<size_t>(n2) * num_groups;
  const float* s3 = scales + static_cast<size_t>(n3) * num_groups;

  const float* z0 = zeros + static_cast<size_t>(n0) * num_groups;
  const float* z1 = zeros + static_cast<size_t>(n1) * num_groups;
  const float* z2 = zeros + static_cast<size_t>(n2) * num_groups;
  const float* z3 = zeros + static_cast<size_t>(n3) * num_groups;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  auto accum_4x8 = [](uint32_t packed, float4 xv, float sum_x, float sc, float zr, float& acc) {
    float d0 = xv.x * u4_to_f32(packed & 0xFFu);
    float d1 = xv.y * u4_to_f32((packed >> 8) & 0xFFu);
    d0 = fmaf(xv.z, u4_to_f32((packed >> 16) & 0xFFu), d0);
    d1 = fmaf(xv.w, u4_to_f32((packed >> 24) & 0xFFu), d1);
    acc = fmaf(sc, d0 + d1, fmaf(zr, sum_x, acc));
  };

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const float4 xv = __ldg(x_f4 + w_idx);
    const float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
    const int g =
        (group_shift >= 0) ? (w_idx >> group_shift) : (w_idx / words_per_group);

    const uint32_t p0 = __ldg(w0 + w_idx);
    const uint32_t p1 = __ldg(w1 + w_idx);
    const uint32_t p2 = __ldg(w2 + w_idx);
    const uint32_t p3 = __ldg(w3 + w_idx);

    accum_4x8(p0, xv, sum_x, __ldg(s0 + g), __ldg(z0 + g), acc0);
    accum_4x8(p1, xv, sum_x, __ldg(s1 + g), __ldg(z1 + g), acc1);
    accum_4x8(p2, xv, sum_x, __ldg(s2 + g), __ldg(z2 + g), acc2);
    accum_4x8(p3, xv, sum_x, __ldg(s3 + g), __ldg(z3 + g), acc3);
  }

  acc0 = warp_reduce_sum(acc0);
  acc1 = warp_reduce_sum(acc1);
  acc2 = warp_reduce_sum(acc2);
  acc3 = warp_reduce_sum(acc3);

  if (lane_id == 0) {
    float* y_row = y + static_cast<size_t>(m) * N;
    if (bias != nullptr) {
      acc0 += __ldg(bias + n0);
      acc1 += __ldg(bias + n1);
      acc2 += __ldg(bias + n2);
      acc3 += __ldg(bias + n3);
    }
    y_row[n0] = acc0;
    if (n0 + 1 < N) y_row[n0 + 1] = acc1;
    if (n0 + 2 < N) y_row[n0 + 2] = acc2;
    if (n0 + 3 < N) y_row[n0 + 3] = acc3;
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
  dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);

  const int words_per_group = group_size >> 3;
  const int group_shift = log2_pow2(words_per_group);

  w4a32_gemv_4row_kernel<<<grid, block, 0, stream>>>(
      x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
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
  dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);

  const int words_per_group = group_size >> 2;
  const int group_shift = log2_pow2(words_per_group);

  w8a32_gemv_4row_kernel<<<grid, block, 0, stream>>>(
      x, qweight, scales, zeros, bias, y, M, N, K, group_shift, words_per_group);
}

namespace {

/// Single-block-per-row fused RMSNorm (256 threads, float4 vectorized when D % 4 == 0).
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int M,
    int D,
    float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;

  const float* x_row = x + static_cast<size_t>(m) * D;
  float* y_row = y + static_cast<size_t>(m) * D;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = x_row[i];
    sum_sq = fmaf(v, v, sum_sq);
  }

  // Block reduction via warp shuffles + 8-float shared buffer
  __shared__ float s_warp[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  sum_sq = warp_reduce_sum(sum_sq);
  if (lane == 0) s_warp[warp] = sum_sq;
  __syncthreads();

  float total_sq = (threadIdx.x < (blockDim.x >> 5)) ? s_warp[threadIdx.x] : 0.0f;
  if (warp == 0) {
    total_sq = warp_reduce_sum(total_sq);
    if (lane == 0) {
      s_warp[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_warp[0];

  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    y_row[i] = x_row[i] * inv_rms * __ldg(scale + i);
  }
}

/// Fused circular KV-cache write for [B, H, C, D_h] layout + mask update + pos++.
__global__ void kv_cache_update_kernel(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    bool* __restrict__ mask_cache,
    int64_t* __restrict__ pos,
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    int B,
    int H,
    int C,
    int D_h) {
  const int64_t p = *pos;
  const int slot = static_cast<int>(p % C);
  const int total = B * H * D_h;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < total) {
    const int d = idx % D_h;
    const int bh = idx / D_h;
    const int dst = (bh * C + slot) * D_h + d;
    k_cache[dst] = k_new[idx];
    v_cache[dst] = v_new[idx];
  }

  if (idx < B) {
    mask_cache[idx * C + slot] = true;
  }
}

__global__ void increment_pos_kernel(int64_t* pos) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *pos = (*pos) + 1;
  }
}

}  // namespace

void launch_rmsnorm(
    const float* x,
    const float* scale,
    float* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream) {
  constexpr int kThreads = 256;
  rmsnorm_kernel<<<M, kThreads, 0, stream>>>(x, scale, y, M, D, eps);
}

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
    cudaStream_t stream) {
  const int total = B * H * D_h;
  constexpr int kThreads = 256;
  const int blocks = (total + kThreads - 1) / kThreads;
  kv_cache_update_kernel<<<blocks, kThreads, 0, stream>>>(
      k_cache, v_cache, mask_cache, pos, k_new, v_new, B, H, C, D_h);
  increment_pos_kernel<<<1, 1, 0, stream>>>(pos);
}

}  // namespace cuda
}  // namespace magentart
