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

/// @file torch_library_ops.cpp
/// @brief Registers Magenta RealTime custom Pascal CUDA ops via TORCH_LIBRARY.
///
/// Linked into BOTH:
///   1. The Python extension (`magenta_rt_cuda`) so `torch.ops.magentart.*`
///      can be traced into TorchScript `.pt` models.
///   2. The Phase B C++20 native library (`magentart_windows_core`) so
///      `torch::jit::load()` in `MagentaRTWindows.exe` resolves the exact same
///      Pascal sm_61 CUDA kernels with zero Python dependency.
///
/// Never change the schema of an op that has shipped: exported `.pt` models refer
/// to it. Add a new op instead.

#include "torch_library_ops.h"

#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include "w4a32_gemv.cuh"

namespace magentart {
namespace ops {

namespace {

cudaStream_t stream_for(const torch::Tensor& t) {
  return c10::cuda::getCurrentCUDAStream(t.device().index());
}

/// Validates an input and makes it contiguous (a no-op for contiguous tensors).
torch::Tensor input(const torch::Tensor& t, const char* name, int64_t numel = -1,
                    torch::ScalarType dtype = torch::kFloat32) {
  TORCH_CHECK(t.defined() && t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(numel < 0 || t.numel() == numel,
              name, " must have ", numel, " elements, got ", t.numel());
  return t.contiguous();
}

/// Validates a tensor that a kernel writes to, which therefore cannot be copied.
void check_inplace(const torch::Tensor& t, const char* name, int64_t numel,
                   torch::ScalarType dtype = torch::kFloat32) {
  TORCH_CHECK(t.defined() && t.is_cuda() && t.is_contiguous(),
              name, " must be a contiguous CUDA tensor");
  TORCH_CHECK(t.scalar_type() == dtype, name, " must be ", dtype, ", got ", t.scalar_type());
  TORCH_CHECK(t.numel() == numel, name, " must have ", numel, " elements, got ", t.numel());
}

bool present(const OptTensor& t) { return t.has_value() && t->defined(); }

torch::Tensor quantized_linear(const torch::Tensor& x, const torch::Tensor& qweight,
                               const torch::Tensor& scales, const torch::Tensor& zeros,
                               const OptTensor& bias, int64_t group_size, int64_t bits,
                               int activation) {
  TORCH_CHECK(bits == 4 || bits == 8, "bits must be 4 or 8");
  TORCH_CHECK(qweight.dim() == 2 && x.dim() >= 1, "expected x [..., K] and qweight [N, words]");
  const int64_t N = qweight.size(0);
  const int64_t K = x.size(-1);
  TORCH_CHECK(K > 0 && K == qweight.size(1) * (32 / bits),
              "K mismatch: x has K=", K, ", qweight expects ", qweight.size(1) * (32 / bits));
  TORCH_CHECK(group_size > 0 && K % group_size == 0, "K must be a multiple of group_size");
  const int64_t M = x.numel() / K;
  const int64_t groups = N * (K / group_size);

  const auto x_c = input(x, "x");
  const auto qw_c = input(qweight, "qweight", -1, torch::kInt32);
  const auto sc_c = input(scales, "scales", groups);
  const auto zr_c = input(zeros, "zeros", groups);
  const auto bias_c = present(bias) ? input(*bias, "bias", N) : torch::Tensor();

  auto shape = x.sizes().vec();
  shape.back() = N;
  auto y = torch::empty(shape, x.options());
  const auto launch =
      (bits == 4) ? magentart::cuda::launch_w4a32_gemv : magentart::cuda::launch_w8a32_gemv;
  launch(x_c.data_ptr<float>(),
         reinterpret_cast<const uint32_t*>(qw_c.data_ptr<int32_t>()),
         sc_c.data_ptr<float>(), zr_c.data_ptr<float>(),
         bias_c.defined() ? bias_c.data_ptr<float>() : nullptr,
         y.data_ptr<float>(),
         static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
         static_cast<int>(group_size), stream_for(x), activation);
  return y;
}

torch::Tensor rmsnorm_impl(const torch::Tensor& x, const torch::Tensor& scale,
                           const torch::Tensor& residual, double eps) {
  const int64_t D = x.size(-1);
  const auto x_c = input(x, "x");
  const auto sc_c = input(scale, "scale", D);
  const auto res_c = residual.defined() ? input(residual, "residual", x.numel()) : residual;
  auto y = torch::empty(x.sizes(), x.options());
  magentart::cuda::launch_rmsnorm(
      x_c.data_ptr<float>(), sc_c.data_ptr<float>(), y.data_ptr<float>(),
      static_cast<int>(x.numel() / D), static_cast<int>(D), static_cast<float>(eps),
      stream_for(x), res_c.defined() ? res_c.data_ptr<float>() : nullptr);
  return y;
}

}  // namespace

torch::Tensor w4a32_linear(const torch::Tensor& x, const torch::Tensor& qweight,
                           const torch::Tensor& scales, const torch::Tensor& zeros,
                           const OptTensor& bias, int64_t group_size) {
  return quantized_linear(x, qweight, scales, zeros, bias, group_size, 4,
                          magentart::cuda::kActivationNone);
}

torch::Tensor w8a32_linear(const torch::Tensor& x, const torch::Tensor& qweight,
                           const torch::Tensor& scales, const torch::Tensor& zeros,
                           const OptTensor& bias, int64_t group_size) {
  return quantized_linear(x, qweight, scales, zeros, bias, group_size, 8,
                          magentart::cuda::kActivationNone);
}

torch::Tensor quantized_linear_gelu(const torch::Tensor& x, const torch::Tensor& qweight,
                                    const torch::Tensor& scales, const torch::Tensor& zeros,
                                    const OptTensor& bias, int64_t group_size, int64_t bits) {
  return quantized_linear(x, qweight, scales, zeros, bias, group_size, bits,
                          magentart::cuda::kActivationGeluTanh);
}

torch::Tensor rmsnorm(const torch::Tensor& x, const torch::Tensor& scale, double eps) {
  return rmsnorm_impl(x, scale, torch::Tensor(), eps);
}

torch::Tensor rmsnorm_add(const torch::Tensor& x, const torch::Tensor& scale,
                          const torch::Tensor& residual, double eps) {
  TORCH_CHECK(residual.defined(), "residual must be defined");
  return rmsnorm_impl(x, scale, residual, eps);
}

torch::Tensor kv_cache_update(torch::Tensor k_cache, torch::Tensor v_cache,
                              torch::Tensor mask_cache, torch::Tensor pos,
                              const torch::Tensor& k_new, const torch::Tensor& v_new) {
  TORCH_CHECK(k_cache.dim() == 4, "k_cache must be [B, H, C, D]");
  const int64_t B = k_cache.size(0), H = k_cache.size(1), C = k_cache.size(2),
                D = k_cache.size(3);
  check_inplace(k_cache, "k_cache", B * H * C * D);
  check_inplace(v_cache, "v_cache", B * H * C * D);
  check_inplace(mask_cache, "mask_cache", B * C, torch::kBool);
  check_inplace(pos, "pos", 1, torch::kInt64);
  const auto kn = input(k_new, "k_new", B * H * D);
  const auto vn = input(v_new, "v_new", B * H * D);
  magentart::cuda::launch_kv_cache_update(
      k_cache.data_ptr<float>(), v_cache.data_ptr<float>(), mask_cache.data_ptr<bool>(),
      pos.data_ptr<int64_t>(), kn.data_ptr<float>(), vn.data_ptr<float>(),
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(C), static_cast<int>(D),
      stream_for(k_cache));
  return pos;
}

torch::Tensor attention_step(const torch::Tensor& q, const torch::Tensor& k_new,
                             const torch::Tensor& v_new, torch::Tensor k_cache,
                             torch::Tensor v_cache, const OptTensor& mask, const OptTensor& pos,
                             const torch::Tensor& q_scale, const OptTensor& sink_k,
                             const OptTensor& sink_v, const OptTensor& sink_scalars,
                             const OptTensor& rope_inv_freq, double dad_rate, double dad_alpha,
                             int64_t static_pos) {
  TORCH_CHECK(k_cache.dim() == 4, "k_cache must be [B, H, C, D]");
  const int64_t B = k_cache.size(0), H = k_cache.size(1), C = k_cache.size(2),
                D = k_cache.size(3);
  const int64_t S = present(sink_k) ? sink_k->size(0) : 0;
  const bool scalar_sink = present(sink_scalars);
  TORCH_CHECK(D <= magentart::cuda::kAttnMaxDim, "dim_per_head is too large");
  TORCH_CHECK(C + S + (scalar_sink ? 1 : 0) <= magentart::cuda::kAttnMaxRows,
              "attention horizon is too large");
  TORCH_CHECK(!(scalar_sink && S > 0), "sink scalars and sink embeddings are exclusive");
  TORCH_CHECK(present(sink_k) == present(sink_v), "sink_k and sink_v go together");
  TORCH_CHECK(static_pos >= 0 || (present(pos) && present(mask)),
              "pos and mask are required without static_pos");
  check_inplace(k_cache, "k_cache", B * H * C * D);
  check_inplace(v_cache, "v_cache", B * H * C * D);
  if (present(mask)) check_inplace(*mask, "mask", B * C, torch::kBool);
  if (present(pos)) check_inplace(*pos, "pos", 1, torch::kInt64);

  const auto q_c = input(q, "q", B * H * D);
  const auto k_c = input(k_new, "k_new", B * H * D);
  const auto v_c = input(v_new, "v_new", B * H * D);
  const auto qs_c = input(q_scale, "q_scale", D);
  torch::Tensor sk_c, sv_c, ss_c, rope_c;
  if (S > 0) {
    sk_c = input(*sink_k, "sink_k", S * H * D);
    sv_c = input(*sink_v, "sink_v", S * H * D);
  }
  if (scalar_sink) ss_c = input(*sink_scalars, "sink_scalars", H);
  if (present(rope_inv_freq)) {
    TORCH_CHECK(D % 2 == 0, "RoPE needs an even dim_per_head");
    rope_c = input(*rope_inv_freq, "rope_inv_freq", D / 2, torch::kFloat64);
  }
  auto ctx = torch::empty({B, 1, H * D}, q.options());

  magentart::cuda::AttentionStepArgs a{};
  a.q = q_c.data_ptr<float>();
  a.k_new = k_c.data_ptr<float>();
  a.v_new = v_c.data_ptr<float>();
  a.k_cache = k_cache.data_ptr<float>();
  a.v_cache = v_cache.data_ptr<float>();
  a.mask = present(mask) ? mask->data_ptr<bool>() : nullptr;
  a.pos = present(pos) ? pos->data_ptr<int64_t>() : nullptr;
  a.q_scale = qs_c.data_ptr<float>();
  a.sink_k = sk_c.defined() ? sk_c.data_ptr<float>() : nullptr;
  a.sink_v = sv_c.defined() ? sv_c.data_ptr<float>() : nullptr;
  a.sink_scalars = ss_c.defined() ? ss_c.data_ptr<float>() : nullptr;
  a.rope_inv_freq = rope_c.defined() ? rope_c.data_ptr<double>() : nullptr;
  a.ctx = ctx.data_ptr<float>();
  a.B = static_cast<int>(B);
  a.H = static_cast<int>(H);
  a.C = static_cast<int>(C);
  a.D = static_cast<int>(D);
  a.S = static_cast<int>(S);
  a.dad_rate = static_cast<float>(dad_rate);
  a.dad_alpha = static_cast<float>(dad_alpha);
  a.static_pos = static_cast<int>(static_pos);
  magentart::cuda::launch_attention_step(a, stream_for(q));
  return ctx;
}

torch::Tensor sample_topk(const torch::Tensor& logits, const torch::Tensor& gumbel,
                          const torch::Tensor& temperature, const torch::Tensor& top_k,
                          double soft_cap, int64_t min_valid) {
  const int64_t B = logits.size(0), V = logits.size(-1);
  TORCH_CHECK(V >= 1 && V <= magentart::cuda::kSampleMaxVocab, "unsupported vocabulary size ", V);
  const auto l_c = input(logits, "logits", B * V);
  const auto g_c = input(gumbel, "gumbel", B * V);
  const auto t_c = input(temperature, "temperature", B);
  const auto k_c = input(top_k, "top_k", B, torch::kInt32);
  auto out = torch::empty({B, 1}, logits.options().dtype(torch::kInt32));
  magentart::cuda::launch_sample_topk(
      l_c.data_ptr<float>(), g_c.data_ptr<float>(), t_c.data_ptr<float>(),
      k_c.data_ptr<int32_t>(), out.data_ptr<int32_t>(), static_cast<int>(B),
      static_cast<int>(V), static_cast<float>(soft_cap), static_cast<int>(min_valid),
      stream_for(logits));
  return out;
}

}  // namespace ops
}  // namespace magentart

TORCH_LIBRARY(magentart, m) {
  m.def("w4a32_linear(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, int group_size) -> Tensor");
  m.def("w8a32_linear(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, int group_size) -> Tensor");
  m.def("quantized_linear_gelu(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, int group_size, int bits) -> Tensor");
  m.def("rmsnorm(Tensor x, Tensor scale, float eps) -> Tensor");
  m.def("rmsnorm_add(Tensor x, Tensor scale, Tensor residual, float eps) -> Tensor");
  m.def("kv_cache_update(Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor(c!) mask_cache, Tensor(d!) pos, Tensor k_new, Tensor v_new) -> Tensor");
  m.def("attention_step(Tensor q, Tensor k_new, Tensor v_new, Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor(c!)? mask, Tensor(d!)? pos, Tensor q_scale, Tensor? sink_k, Tensor? sink_v, Tensor? sink_scalars, Tensor? rope_inv_freq, float dad_rate, float dad_alpha, int static_pos) -> Tensor");
  m.def("sample_topk(Tensor logits, Tensor gumbel, Tensor temperature, Tensor top_k, float soft_cap, int min_valid) -> Tensor");
}

TORCH_LIBRARY_IMPL(magentart, CUDA, m) {
  m.impl("w4a32_linear", &magentart::ops::w4a32_linear);
  m.impl("w8a32_linear", &magentart::ops::w8a32_linear);
  m.impl("quantized_linear_gelu", &magentart::ops::quantized_linear_gelu);
  m.impl("rmsnorm", &magentart::ops::rmsnorm);
  m.impl("rmsnorm_add", &magentart::ops::rmsnorm_add);
  m.impl("kv_cache_update", &magentart::ops::kv_cache_update);
  m.impl("attention_step", &magentart::ops::attention_step);
  m.impl("sample_topk", &magentart::ops::sample_topk);
}
