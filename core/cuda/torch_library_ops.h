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

/// @file torch_library_ops.h
/// @brief Tensor-level wrappers around the kernels in w4a32_gemv.cuh, shared by
/// the TORCH_LIBRARY registration and the pybind11 module.

#pragma once

#include <torch/torch.h>

namespace magentart {
namespace ops {

using OptTensor = c10::optional<torch::Tensor>;

torch::Tensor w4a32_linear(const torch::Tensor& x, const torch::Tensor& qweight,
                           const torch::Tensor& scales, const torch::Tensor& zeros,
                           const OptTensor& bias, int64_t group_size);

torch::Tensor w8a32_linear(const torch::Tensor& x, const torch::Tensor& qweight,
                           const torch::Tensor& scales, const torch::Tensor& zeros,
                           const OptTensor& bias, int64_t group_size);

/// gelu(linear(x), approximate="tanh") for a 4- or 8-bit quantized linear.
torch::Tensor quantized_linear_gelu(const torch::Tensor& x, const torch::Tensor& qweight,
                                    const torch::Tensor& scales, const torch::Tensor& zeros,
                                    const OptTensor& bias, int64_t group_size, int64_t bits);

torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& scale, double eps);

/// residual + rmsnorm(x)
torch::Tensor rmsnorm_add(const torch::Tensor& x, const torch::Tensor& scale,
                          const torch::Tensor& residual, double eps);

torch::Tensor kv_cache_update(torch::Tensor k_cache, torch::Tensor v_cache,
                              torch::Tensor mask_cache, torch::Tensor pos,
                              const torch::Tensor& k_new, const torch::Tensor& v_new);

/// See AttentionStepArgs. Updates the caches in place, returns ctx [B, 1, H * D].
torch::Tensor attention_step(const torch::Tensor& q, const torch::Tensor& k_new,
                             const torch::Tensor& v_new, torch::Tensor k_cache,
                             torch::Tensor v_cache, const OptTensor& mask, const OptTensor& pos,
                             const torch::Tensor& q_scale, const OptTensor& sink_k,
                             const OptTensor& sink_v, const OptTensor& sink_scalars,
                             const OptTensor& rope_inv_freq, double dad_rate, double dad_alpha,
                             int64_t static_pos);

/// See launch_sample_topk. ``logits`` is [B, 1, V]; returns int32 [B, 1].
torch::Tensor sample_topk(const torch::Tensor& logits, const torch::Tensor& gumbel,
                          const torch::Tensor& temperature, const torch::Tensor& top_k,
                          double soft_cap, int64_t min_valid);

}  // namespace ops
}  // namespace magentart
