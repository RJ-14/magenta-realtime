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

#include <stdexcept>
#include <string>
#include <type_traits>

#include "kernel_common.cuh"

namespace magentart {
namespace cuda {

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;  // 128
// Keep all 32 warp slots of a Pascal SM usable: caps the kernels at 64 registers.
constexpr int kBlocksPerSM = 8;
// Each warp computes 4 output rows simultaneously, reusing each loaded x
// vector 4x in registers while keeping qweight loads 100% 128-byte coalesced
// (32 lanes x 1 uint32_t = 128 bytes = 1 cache line per row).
constexpr int kRowsPerWarp = 4;
constexpr int kRowsPerBlock = kWarpsPerBlock * kRowsPerWarp;  // 16

inline int log2_pow2(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while ((v >>= 1) != 0) ++s;
  return s;
}

/// Bit pattern of 2^23.
constexpr uint32_t kMagicBits = 0x4B000000u;

/// ``(packed & Mask) | magic`` as a single full-rate LOP3.
template <uint32_t Mask>
__device__ __forceinline__ uint32_t and_or(uint32_t packed, uint32_t magic) {
#ifdef MAGENTART_HOST_SIM
  return (packed & Mask) | magic;
#else
  // Left to itself ptxas emits two LOP32I here. 0xEA is the LUT for (a & b) | c.
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(packed), "r"(Mask), "r"(magic));
  return r;
#endif
}

/// Returns ``(packed & Mask)`` as an exact float32 (Mask must fit in 19 bits).
///
/// Every integer below 2^23 can be OR-ed into the mantissa of 2^23 and
/// recovered with one subtraction. The field is deliberately NOT shifted down
/// first: a field at bit ``p`` comes out scaled by 2^p, which the caller cancels
/// by pre-scaling the matching activation by 2^-p. Both are exact power-of-two
/// scalings, so results match the shifting version, but each weight costs
/// LOP3 + FADD + FMA (all full rate on Pascal) instead of BFE (half rate) +
/// LOP + FADD + FMA, and activations are only scaled once per four rows.
template <uint32_t Mask>
__device__ __forceinline__ float field_to_f32(uint32_t packed, uint32_t magic) {
  static_assert(Mask < (1u << 19), "mask must fit in a LOP3 immediate");
  return __uint_as_float(and_or<Mask>(packed, magic)) - 8388608.0f;
}

/// ``x0``/``x1`` hold 8 activations pre-scaled by 2^-{0,4,8,12}.
__device__ __forceinline__ void accum_8x4bit(
    uint32_t packed,
    uint32_t magic,
    const float4 x0,
    const float4 x1,
    float sum_x,
    float scale,
    float zero,
    float& acc) {
  const uint32_t hi = packed >> 16;
  float d0 = x0.x * field_to_f32<0x000Fu>(packed, magic);
  float d1 = x1.x * field_to_f32<0x000Fu>(hi, magic);
  d0 = fmaf(x0.y, field_to_f32<0x00F0u>(packed, magic), d0);
  d1 = fmaf(x1.y, field_to_f32<0x00F0u>(hi, magic), d1);
  d0 = fmaf(x0.z, field_to_f32<0x0F00u>(packed, magic), d0);
  d1 = fmaf(x1.z, field_to_f32<0x0F00u>(hi, magic), d1);
  d0 = fmaf(x0.w, field_to_f32<0xF000u>(packed, magic), d0);
  d1 = fmaf(x1.w, field_to_f32<0xF000u>(hi, magic), d1);
  acc = fmaf(scale, d0 + d1, fmaf(zero, sum_x, acc));
}

__device__ __forceinline__ float4 prescale_4bit(float4 v) {
  v.y *= 0x1p-4f;
  v.z *= 0x1p-8f;
  v.w *= 0x1p-12f;
  return v;
}

/// ``xv`` holds 4 activations pre-scaled by 2^-{0,8,0,8}.
__device__ __forceinline__ void accum_4x8bit(
    uint32_t packed,
    uint32_t magic,
    const float4 xv,
    float sum_x,
    float scale,
    float zero,
    float& acc) {
  const uint32_t hi = packed >> 16;
  float d0 = xv.x * field_to_f32<0x00FFu>(packed, magic);
  float d1 = xv.z * field_to_f32<0x00FFu>(hi, magic);
  d0 = fmaf(xv.y, field_to_f32<0xFF00u>(packed, magic), d0);
  d1 = fmaf(xv.w, field_to_f32<0xFF00u>(hi, magic), d1);
  acc = fmaf(scale, d0 + d1, fmaf(zero, sum_x, acc));
}

/// High-bandwidth Pascal (sm_61) W4A32 GEMV kernel:
/// - 4 rows per warp -> 4x register reuse of x0, x1, and sum_x!
/// - 1 uint32_t (8 x 4-bit weights) per lane -> 32 lanes = 128 bytes = 1 exact
///   coalesced L2/DRAM cache line per weight row, and 4x smaller x stride than uint4.
/// - Zero shared memory, zero __syncthreads(), zero I2F instructions.
template <int GroupShift>
__global__ __launch_bounds__(kThreadsPerBlock, kBlocksPerSM) void w4a32_gemv_4row_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int activation,
    uint32_t magic) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n0 = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
  const int m = blockIdx.y;

  if (n0 >= N || m >= M) return;

  const int k_words = K >> 3;
  const int num_groups = k_words >> GroupShift;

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

  // Consumes the word at ``w_idx + off`` for all 4 rows.
  const float4* px;
  const uint32_t *pw0, *pw1, *pw2, *pw3;
  const float *ps0, *ps1, *ps2, *ps3, *pz0, *pz1, *pz2, *pz3;
  auto seek = [&](int w_idx) {
    const int g = w_idx >> GroupShift;
    px = x_f4 + 2 * w_idx;
    pw0 = w0 + w_idx; pw1 = w1 + w_idx; pw2 = w2 + w_idx; pw3 = w3 + w_idx;
    ps0 = s0 + g; ps1 = s1 + g; ps2 = s2 + g; ps3 = s3 + g;
    pz0 = z0 + g; pz1 = z1 + g; pz2 = z2 + g; pz3 = z3 + g;
  };
  auto step = [&](auto offset) {
    constexpr int off = decltype(offset)::value;
    constexpr int goff = off >> GroupShift;
    float4 x0 = __ldg(px + 2 * off);
    float4 x1 = __ldg(px + 2 * off + 1);
    const float sum_x =
        (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
    x0 = prescale_4bit(x0);
    x1 = prescale_4bit(x1);
    // Issue all 4 coalesced 128-byte weight loads back-to-back to hide DRAM latency.
    const uint32_t p0 = __ldg(pw0 + off);
    const uint32_t p1 = __ldg(pw1 + off);
    const uint32_t p2 = __ldg(pw2 + off);
    const uint32_t p3 = __ldg(pw3 + off);
    accum_8x4bit(p0, magic, x0, x1, sum_x, __ldg(ps0 + goff), __ldg(pz0 + goff), acc0);
    accum_8x4bit(p1, magic, x0, x1, sum_x, __ldg(ps1 + goff), __ldg(pz1 + goff), acc1);
    accum_8x4bit(p2, magic, x0, x1, sum_x, __ldg(ps2 + goff), __ldg(pz2 + goff), acc2);
    accum_8x4bit(p3, magic, x0, x1, sum_x, __ldg(ps3 + goff), __ldg(pz3 + goff), acc3);
  };
  // Not unrolled: two steps in flight need 96 registers, which would leave a
  // third of the SM's warp slots empty and expose DRAM latency.
  for (int w_idx = lane_id; w_idx < k_words; w_idx += kWarpSize) {
    seek(w_idx);
    step(std::integral_constant<int, 0>{});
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
    if (activation == kActivationGeluTanh) {
      acc0 = gelu_tanh(acc0);
      acc1 = gelu_tanh(acc1);
      acc2 = gelu_tanh(acc2);
      acc3 = gelu_tanh(acc3);
    }
    y_row[n0] = acc0;
    if (n0 + 1 < N) y_row[n0 + 1] = acc1;
    if (n0 + 2 < N) y_row[n0 + 2] = acc2;
    if (n0 + 3 < N) y_row[n0 + 3] = acc3;
  }
}

/// High-bandwidth Pascal (sm_61) W8A32 GEMV kernel (4 rows/warp, coalesced).
template <int GroupShift>
__global__ __launch_bounds__(kThreadsPerBlock, kBlocksPerSM) void w8a32_gemv_4row_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ qweight,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int M,
    int N,
    int K,
    int activation,
    uint32_t magic) {
  const int warp_id = threadIdx.x / kWarpSize;
  const int lane_id = threadIdx.x % kWarpSize;
  const int n0 = blockIdx.x * kRowsPerBlock + warp_id * kRowsPerWarp;
  const int m = blockIdx.y;

  if (n0 >= N || m >= M) return;

  const int k_words = K >> 2;
  const int num_groups = k_words >> GroupShift;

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

  // Consumes the word at ``w_idx + off`` for all 4 rows. ``off`` is a compile-time
  // multiple of the warp size, so it folds into the load instructions' immediate
  // offsets and the pointers below are only recomputed every second step.
  const float4* px;
  const uint32_t *pw0, *pw1, *pw2, *pw3;
  const float *ps0, *ps1, *ps2, *ps3, *pz0, *pz1, *pz2, *pz3;
  auto seek = [&](int w_idx) {
    const int g = w_idx >> GroupShift;
    px = x_f4 + w_idx;
    pw0 = w0 + w_idx; pw1 = w1 + w_idx; pw2 = w2 + w_idx; pw3 = w3 + w_idx;
    ps0 = s0 + g; ps1 = s1 + g; ps2 = s2 + g; ps3 = s3 + g;
    pz0 = z0 + g; pz1 = z1 + g; pz2 = z2 + g; pz3 = z3 + g;
  };
  auto step = [&](auto offset) {
    constexpr int off = decltype(offset)::value;
    constexpr int goff = off >> GroupShift;
    float4 xv = __ldg(px + off);
    const float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
    xv.y *= 0x1p-8f;
    xv.w *= 0x1p-8f;
    // Issue all 4 coalesced 128-byte weight loads back-to-back to hide DRAM latency.
    const uint32_t p0 = __ldg(pw0 + off);
    const uint32_t p1 = __ldg(pw1 + off);
    const uint32_t p2 = __ldg(pw2 + off);
    const uint32_t p3 = __ldg(pw3 + off);
    accum_4x8bit(p0, magic, xv, sum_x, __ldg(ps0 + goff), __ldg(pz0 + goff), acc0);
    accum_4x8bit(p1, magic, xv, sum_x, __ldg(ps1 + goff), __ldg(pz1 + goff), acc1);
    accum_4x8bit(p2, magic, xv, sum_x, __ldg(ps2 + goff), __ldg(pz2 + goff), acc2);
    accum_4x8bit(p3, magic, xv, sum_x, __ldg(ps3 + goff), __ldg(pz3 + goff), acc3);
  };
  using Here = std::integral_constant<int, 0>;
  using Next = std::integral_constant<int, kWarpSize>;
  int w_idx = lane_id;
  for (; w_idx + kWarpSize < k_words; w_idx += 2 * kWarpSize) {
    seek(w_idx);
    step(Here{});
    step(Next{});
  }
  if (w_idx < k_words) {
    seek(w_idx);
    step(Here{});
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
    if (activation == kActivationGeluTanh) {
      acc0 = gelu_tanh(acc0);
      acc1 = gelu_tanh(acc1);
      acc2 = gelu_tanh(acc2);
      acc3 = gelu_tanh(acc3);
    }
    y_row[n0] = acc0;
    if (n0 + 1 < N) y_row[n0 + 1] = acc1;
    if (n0 + 2 < N) y_row[n0 + 2] = acc2;
    if (n0 + 3 < N) y_row[n0 + 3] = acc3;
  }
}

}  // namespace

namespace {

template <typename Launch>
void dispatch_group_shift(int shift, int group_size, Launch&& launch) {
  switch (shift) {
    case 0: launch(std::integral_constant<int, 0>{}); break;
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    default:
      throw std::invalid_argument(
          "group_size must be a power of two between one packed word and 32 words, got " +
          std::to_string(group_size));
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
    cudaStream_t stream,
    int activation) {
  dim3 block(kThreadsPerBlock);
  dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);

  // The group shift is a template parameter: it keeps an integer division and
  // most scale/zero address arithmetic out of the inner loop.
  dispatch_group_shift(log2_pow2(group_size >> 3), group_size, [&](auto shift) {
    MAGENTART_LAUNCH(w4a32_gemv_4row_kernel<decltype(shift)::value>, grid, block, stream,
        x, qweight, scales, zeros, bias, y, M, N, K, activation, kMagicBits);
  });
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
    cudaStream_t stream,
    int activation) {
  dim3 block(kThreadsPerBlock);
  dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);

  // The group shift is a template parameter: it keeps an integer division and
  // most scale/zero address arithmetic out of the inner loop.
  dispatch_group_shift(log2_pow2(group_size >> 2), group_size, [&](auto shift) {
    MAGENTART_LAUNCH(w8a32_gemv_4row_kernel<decltype(shift)::value>, grid, block, stream,
        x, qweight, scales, zeros, bias, y, M, N, K, activation, kMagicBits);
  });
}

namespace {

/// Single-block-per-row fused RMSNorm, optionally adding a residual (y = r + norm(x)).
__global__ void rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    const float* __restrict__ residual,
    float* __restrict__ y,
    int M,
    int D,
    float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;

  const float* x_row = x + static_cast<size_t>(m) * D;
  float* y_row = y + static_cast<size_t>(m) * D;
  const float* r_row =
      (residual != nullptr) ? residual + static_cast<size_t>(m) * D : nullptr;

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
    const float v = x_row[i] * inv_rms * __ldg(scale + i);
    y_row[i] = (r_row != nullptr) ? r_row[i] + v : v;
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
    cudaStream_t stream,
    const float* residual) {
  constexpr int kThreads = 256;
  MAGENTART_LAUNCH(rmsnorm_kernel, M, kThreads, stream, x, scale, residual, y, M, D, eps);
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
  MAGENTART_LAUNCH(kv_cache_update_kernel, blocks, kThreads, stream,
      k_cache, v_cache, mask_cache, pos, k_new, v_new, B, H, C, D_h);
  MAGENTART_LAUNCH(increment_pos_kernel, 1, 1, stream, pos);
}

}  // namespace cuda
}  // namespace magentart
