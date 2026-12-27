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
/// @file host_sim_ops.cpp
/// @brief extern "C" entry points over the simulated kernels, for ctypes.

#include "../w4a32_gemv.cu"
#include "../fused_ops.cu"

using namespace magentart::cuda;

extern "C" {

void sim_gemv(int bits, const float* x, const uint32_t* qw, const float* sc, const float* zr,
              const float* bias, float* y, int M, int N, int K, int group, int activation) {
  auto launch = (bits == 4) ? launch_w4a32_gemv : launch_w8a32_gemv;
  launch(x, qw, sc, zr, bias, y, M, N, K, group, nullptr, activation);
}

void sim_rmsnorm(const float* x, const float* scale, const float* residual, float* y,
                 int M, int D, float eps) {
  launch_rmsnorm(x, scale, y, M, D, eps, nullptr, residual);
}

void sim_attention(const float* q, const float* k, const float* v, float* k_cache, float* v_cache,
                   bool* mask, int64_t* pos, const float* q_scale, const float* sink_k,
                   const float* sink_v, const float* sink_scalars, const double* inv_freq,
                   float* ctx, int B, int H, int C, int D, int S, float dad_rate, float dad_alpha,
                   int static_pos) {
  launch_attention_step({q, k, v, k_cache, v_cache, mask, pos, q_scale, sink_k, sink_v,
                         sink_scalars, inv_freq, ctx, B, H, C, D, S, dad_rate, dad_alpha,
                         static_pos});
}

void sim_sample(const float* logits, const float* gumbel, const float* temp, const int32_t* topk,
                int32_t* out, int B, int V, float cap, int min_valid) {
  launch_sample_topk(logits, gumbel, temp, topk, out, B, V, cap, min_valid);
}

}  // extern "C"
