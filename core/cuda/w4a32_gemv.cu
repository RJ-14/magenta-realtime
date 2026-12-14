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

__device__ __forceinline__ float warp_reduce_sum(float val) {
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

/// Warp-cooperative W4A32 GEMV kernel.
/// Each warp computes one output element y[m, n].
/// Each lane processes 8 weights (1 packed uint32_t) per iteration using two
/// vectorized float4 loads from x.
__global__ void w4a32_gemv_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int group_size) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  const int m = blockIdx.y;

  if (n >= N || m >= M) {
    return;
  }

  const int k_words = K >> 3;          // K / 8 packed uint32 words
  const int num_groups = K / group_size;
  const int words_per_group = group_size >> 3;

  const float* x_row = x + static_cast<size_t>(m) * K;
  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;

  float acc = 0.0f;

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const uint32_t packed = w_row[w_idx];
    const int g = w_idx / words_per_group;
    const float scale = s_row[g];
    const float zero = z_row[g];

    const int k_base = w_idx << 3;
    const float4 x0 = *reinterpret_cast<const float4*>(x_row + k_base);
    const float4 x1 = *reinterpret_cast<const float4*>(x_row + k_base + 4);

    // Unpack 8 x 4-bit unsigned nibbles (LSB-first) and accumulate in FP32.
    // Using fmaf(scale, q, zero) matches w = scale * q + zero.
    const float w0 = fmaf(scale, static_cast<float>(packed & 0xFu), zero);
    const float w1 = fmaf(scale, static_cast<float>((packed >> 4) & 0xFu), zero);
    const float w2 = fmaf(scale, static_cast<float>((packed >> 8) & 0xFu), zero);
    const float w3 = fmaf(scale, static_cast<float>((packed >> 12) & 0xFu), zero);
    const float w4 = fmaf(scale, static_cast<float>((packed >> 16) & 0xFu), zero);
    const float w5 = fmaf(scale, static_cast<float>((packed >> 20) & 0xFu), zero);
    const float w6 = fmaf(scale, static_cast<float>((packed >> 24) & 0xFu), zero);
    const float w7 = fmaf(scale, static_cast<float>((packed >> 28) & 0xFu), zero);

    acc = fmaf(x0.x, w0, acc);
    acc = fmaf(x0.y, w1, acc);
    acc = fmaf(x0.z, w2, acc);
    acc = fmaf(x0.w, w3, acc);
    acc = fmaf(x1.x, w4, acc);
    acc = fmaf(x1.y, w5, acc);
    acc = fmaf(x1.z, w6, acc);
    acc = fmaf(x1.w, w7, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane_id == 0) {
    if (bias != nullptr) {
      acc += bias[n];
    }
    y[static_cast<size_t>(m) * N + n] = acc;
  }
}

/// Warp-cooperative W8A32 GEMV kernel.
/// Each lane processes 4 weights (1 packed uint32_t) per iteration using one
/// vectorized float4 load from x.
__global__ void w8a32_gemv_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int group_size) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n = blockIdx.x * kWarpsPerBlock + warp_id;
  const int m = blockIdx.y;

  if (n >= N || m >= M) {
    return;
  }

  const int k_words = K >> 2;          // K / 4 packed uint32 words
  const int num_groups = K / group_size;
  const int words_per_group = group_size >> 2;

  const float* x_row = x + static_cast<size_t>(m) * K;
  const uint32_t* w_row = qweight + static_cast<size_t>(n) * k_words;
  const float* s_row = scales + static_cast<size_t>(n) * num_groups;
  const float* z_row = zeros + static_cast<size_t>(n) * num_groups;

  float acc = 0.0f;

  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    const uint32_t packed = w_row[w_idx];
    const int g = w_idx / words_per_group;
    const float scale = s_row[g];
    const float zero = z_row[g];

    const int k_base = w_idx << 2;
    const float4 xv = *reinterpret_cast<const float4*>(x_row + k_base);

    const float w0 = fmaf(scale, static_cast<float>(packed & 0xFFu), zero);
    const float w1 = fmaf(scale, static_cast<float>((packed >> 8) & 0xFFu), zero);
    const float w2 = fmaf(scale, static_cast<float>((packed >> 16) & 0xFFu), zero);
    const float w3 = fmaf(scale, static_cast<float>((packed >> 24) & 0xFFu), zero);

    acc = fmaf(xv.x, w0, acc);
    acc = fmaf(xv.y, w1, acc);
    acc = fmaf(xv.z, w2, acc);
    acc = fmaf(xv.w, w3, acc);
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
  dim3 block(kWarpSize * kWarpsPerBlock);
  dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
  w4a32_gemv_kernel<<<grid, block, 0, stream>>>(
      x, qweight, scales, zeros, bias, y, M, N, K, group_size);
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
  dim3 block(kWarpSize * kWarpsPerBlock);
  dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
  w8a32_gemv_kernel<<<grid, block, 0, stream>>>(
      x, qweight, scales, zeros, bias, y, M, N, K, group_size);
}

}  // namespace cuda
}  // namespace magentart
