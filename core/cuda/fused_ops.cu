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
/// @file fused_ops.cu
/// @brief Fused streaming-attention and token-sampling kernels.
///
/// A 25 Hz frame runs ~90 attention steps and 8-12 sampling steps on tiny
/// tensors, so its cost is dominated by the number of kernels launched rather
/// than by arithmetic. These kernels each replace 10-20 generic PyTorch ones.

#include "w4a32_gemv.cuh"

#include "kernel_common.cuh"

namespace magentart {
namespace cuda {

namespace {

constexpr int kFusedThreads = 256;
constexpr int kFusedWarps = kFusedThreads / kWarpSize;  // 8

/// One block per (batch, head).
__global__ void attention_step_kernel(const AttentionStepArgs a) {
  __shared__ float s_q[kAttnMaxDim];
  __shared__ float s_p[kAttnMaxRows];
  __shared__ float s_ctx[kFusedWarps * kAttnMaxDim];

  const int t = threadIdx.x;
  const int warp = t / kWarpSize;
  const int lane = t % kWarpSize;
  const int bh = blockIdx.x;
  const int h = bh % a.H;
  const int b = bh / a.H;
  const int C = a.C;
  const int D = a.D;

  const int64_t p = (a.static_pos >= 0) ? static_cast<int64_t>(a.static_pos) : *a.pos;
  const int slot = static_cast<int>(p % C);
  const int n_valid = (p + 1 < C) ? static_cast<int>(p + 1) : C;
  // Rows [0, n_sink) are attention sinks, rows [n_sink, R) are cache slots.
  const int n_sink = (a.sink_scalars != nullptr) ? 1 : a.S;
  const int R = n_sink + n_valid;

  const size_t new_off = static_cast<size_t>(bh) * D;
  const size_t cache_off = static_cast<size_t>(bh) * C * D;

  // 1. RoPE + query scaling + circular cache write.
  if (t < D) {
    float q = a.q[new_off + t];
    float k = a.k_new[new_off + t];
    if (a.rope_inv_freq != nullptr) {
      const int half = D / 2;
      const int j = t % half;
      // Reduce the angle in float64: a stream runs for hours, and float32
      // sin/cos of a large unreduced angle drifts (badly so under fast-math).
      double turns = static_cast<double>(p) * a.rope_inv_freq[j] * 0.15915494309189535;
      turns -= floor(turns + 0.5);
      const float angle = static_cast<float>(turns * 6.283185307179586);
      const float cs = cosf(angle);
      const float sn = sinf(angle);
      const float q1 = a.q[new_off + j], q2 = a.q[new_off + j + half];
      const float k1 = a.k_new[new_off + j], k2 = a.k_new[new_off + j + half];
      q = (t < half) ? q1 * cs - q2 * sn : q2 * cs + q1 * sn;
      k = (t < half) ? k1 * cs - k2 * sn : k2 * cs + k1 * sn;
    }
    s_q[t] = q * a.q_scale[t];
    a.k_cache[cache_off + static_cast<size_t>(slot) * D + t] = k;
    a.v_cache[cache_off + static_cast<size_t>(slot) * D + t] = a.v_new[new_off + t];
  }
  if (t == 0 && h == 0 && a.mask != nullptr) {
    a.mask[b * C + slot] = true;
  }
  __syncthreads();  // also publishes the cache writes to the whole block

  // 2. Logits: each warp owns every 8th row.
  for (int r = warp; r < R; r += kFusedWarps) {
    float acc = 0.0f;
    if (r < n_sink && a.sink_scalars != nullptr) {
      acc = (lane == 0) ? a.sink_scalars[h] : 0.0f;
    } else {
      const float* row =
          (r < n_sink)
              ? a.sink_k + (static_cast<size_t>(r) * a.H + h) * D
              : a.k_cache + cache_off + static_cast<size_t>(r - n_sink) * D;
      for (int d = lane; d < D; d += kWarpSize) {
        acc = fmaf(s_q[d], row[d], acc);
      }
      acc = warp_reduce_sum(acc);
    }
    if (lane == 0) s_p[r] = acc;
  }
  __syncthreads();

  // 3. Softmax (+ distance-aware dropout) on warp 0.
  if (warp == 0) {
    float mx = -3.4e38f;
    for (int r = lane; r < R; r += kWarpSize) mx = fmaxf(mx, s_p[r]);
    mx = warp_all_max(mx);
    float sum = 0.0f;
    for (int r = lane; r < R; r += kWarpSize) {
      const float e = expf(s_p[r] - mx);
      s_p[r] = e;
      sum += e;
    }
    const float inv_sum = 1.0f / warp_all_sum(sum);
    for (int r = lane; r < R; r += kWarpSize) {
      float prob = s_p[r] * inv_sum;
      if (a.dad_rate > 0.0f && r >= n_sink) {
        const int dist = (slot - (r - n_sink) + C) % C;
        const float drop = a.dad_rate - expf(static_cast<float>(dist) * logf(a.dad_alpha));
        prob *= 1.0f - fmaxf(drop, 0.0f);
      }
      s_p[r] = prob;
    }
  }
  __syncthreads();

  // 4. Context: per-warp partial sums over its rows...
  for (int d = lane; d < D; d += kWarpSize) {
    float acc = 0.0f;
    for (int r = warp; r < R; r += kFusedWarps) {
      if (r < n_sink) {
        if (a.sink_v != nullptr) {
          acc = fmaf(s_p[r], a.sink_v[(static_cast<size_t>(r) * a.H + h) * D + d], acc);
        }
      } else {
        acc = fmaf(s_p[r], a.v_cache[cache_off + static_cast<size_t>(r - n_sink) * D + d], acc);
      }
    }
    s_ctx[warp * D + d] = acc;
  }
  __syncthreads();
  // ...then across warps.
  if (t < D) {
    float acc = 0.0f;
    for (int w = 0; w < kFusedWarps; ++w) acc += s_ctx[w * D + t];
    a.ctx[new_off + t] = acc;
  }
}

__global__ void advance_pos_kernel(int64_t* pos) { *pos += 1; }

/// Maps float32 to uint32 so that unsigned comparison matches float ordering.
__device__ __forceinline__ uint32_t order_key(float v) {
  const uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);  // -0.0 == +0.0
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// One block per batch row. The top-k threshold is found by bisecting the 32
/// bits of the ordering key (count >= candidate) instead of sorting.
__global__ void sample_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ gumbel,
    const float* __restrict__ temperature,
    const int32_t* __restrict__ top_k,
    int32_t* __restrict__ out,
    int V,
    float cap,
    int min_valid) {
  constexpr int kPerThread = kSampleMaxVocab / kFusedThreads;  // 4
  __shared__ int s_count[kFusedWarps];
  __shared__ float s_best[kFusedWarps];
  __shared__ int s_best_idx[kFusedWarps];

  const int t = threadIdx.x;
  const int warp = t / kWarpSize;
  const int lane = t % kWarpSize;
  const int b = blockIdx.x;
  const float* row = logits + static_cast<size_t>(b) * V;

  float val[kPerThread];
  uint32_t key[kPerThread];
  #pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int idx = t + i * kFusedThreads;
    if (idx < V) {
      float v = row[idx];
      if (cap > 0.0f) v = tanhf(v / cap) * cap;
      val[i] = v;
      key[i] = order_key(v);
    } else {
      val[i] = 0.0f;
      key[i] = 0u;  // below every finite key
    }
  }

  int k = top_k[b];
  k = (k < 1) ? 1 : ((k > V) ? V : k);

  // Largest threshold that still keeps at least k entries == kth largest key.
  uint32_t threshold = 0u;
  for (int bit = 31; bit >= 0; --bit) {
    const uint32_t cand = threshold | (1u << bit);
    int cnt = 0;
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) cnt += (key[i] >= cand) ? 1 : 0;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      cnt += __shfl_down_sync(0xffffffffu, cnt, offset);
    }
    if (lane == 0) s_count[warp] = cnt;
    __syncthreads();
    int total = 0;
    #pragma unroll
    for (int w = 0; w < kFusedWarps; ++w) total += s_count[w];
    if (total >= k) threshold = cand;
    __syncthreads();
  }

  // Gumbel argmax over the kept entries (lowest index wins ties).
  const float temp = temperature[b];
  const float* noise = gumbel + static_cast<size_t>(b) * V;
  float best = -3.4e38f;
  int best_idx = V;
  #pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int idx = t + i * kFusedThreads;
    if (idx < V && key[i] >= threshold) {
      const float s = fmaf(noise[idx], temp, val[i]);
      if (s > best) {
        best = s;
        best_idx = idx;
      }
    }
  }
  #pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, best, offset);
    const int oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);
    if (o > best || (o == best && oi < best_idx)) {
      best = o;
      best_idx = oi;
    }
  }
  if (lane == 0) {
    s_best[warp] = best;
    s_best_idx[warp] = best_idx;
  }
  __syncthreads();
  if (t == 0) {
    for (int w = 1; w < kFusedWarps; ++w) {
      if (s_best[w] > best || (s_best[w] == best && s_best_idx[w] < best_idx)) {
        best = s_best[w];
        best_idx = s_best_idx[w];
      }
    }
    // Only reachable with NaN logits: stay inside the codebook regardless.
    if (best_idx >= V) best_idx = 0;
    out[b] = best_idx + min_valid;
  }
}

}  // namespace

void launch_attention_step(const AttentionStepArgs& args, cudaStream_t stream) {
  MAGENTART_LAUNCH(attention_step_kernel, args.B * args.H, kFusedThreads, stream, args);
  if (args.static_pos < 0) {
    MAGENTART_LAUNCH(advance_pos_kernel, 1, 1, stream, args.pos);
  }
}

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
    cudaStream_t stream) {
  MAGENTART_LAUNCH(sample_topk_kernel, B, kFusedThreads, stream,
                   logits, gumbel, temperature, top_k, out, V, cap, min_valid);
}

}  // namespace cuda
}  // namespace magentart
