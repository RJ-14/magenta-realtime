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

#include <ATen/cuda/CUDAContext.h>
#include <torch/library.h>
#include <torch/torch.h>

#include "w4a32_gemv.cuh"

namespace magentart {
namespace ops {

torch::Tensor w4a32_linear_op(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    const c10::optional<torch::Tensor>& bias,
    int64_t group_size) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32, "qweight must be int32");

  auto orig_shape = x.sizes().vec();
  int64_t K = orig_shape.back();
  int64_t M = x.numel() / K;
  int64_t N = qweight.size(0);

  auto x_2d = x.contiguous().view({M, K});
  auto qw_c = qweight.contiguous();
  auto sc_c = scales.contiguous();
  auto zr_c = zeros.contiguous();

  const float* bias_ptr = nullptr;
  torch::Tensor bias_c;
  if (bias.has_value() && bias.value().defined()) {
    bias_c = bias.value().contiguous();
    bias_ptr = bias_c.data_ptr<float>();
  }

  auto y_2d = torch::empty({M, N}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  magentart::cuda::launch_w4a32_gemv(
      x_2d.data_ptr<float>(),
      reinterpret_cast<const uint32_t*>(qw_c.data_ptr<int32_t>()),
      sc_c.data_ptr<float>(),
      zr_c.data_ptr<float>(),
      bias_ptr,
      y_2d.data_ptr<float>(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(group_size),
      stream);

  orig_shape.back() = N;
  return y_2d.view(orig_shape);
}

torch::Tensor w8a32_linear_op(
    const torch::Tensor& x,
    const torch::Tensor& qweight,
    const torch::Tensor& scales,
    const torch::Tensor& zeros,
    const c10::optional<torch::Tensor>& bias,
    int64_t group_size) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32, "qweight must be int32");

  auto orig_shape = x.sizes().vec();
  int64_t K = orig_shape.back();
  int64_t M = x.numel() / K;
  int64_t N = qweight.size(0);

  auto x_2d = x.contiguous().view({M, K});
  auto qw_c = qweight.contiguous();
  auto sc_c = scales.contiguous();
  auto zr_c = zeros.contiguous();

  const float* bias_ptr = nullptr;
  torch::Tensor bias_c;
  if (bias.has_value() && bias.value().defined()) {
    bias_c = bias.value().contiguous();
    bias_ptr = bias_c.data_ptr<float>();
  }

  auto y_2d = torch::empty({M, N}, x.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  magentart::cuda::launch_w8a32_gemv(
      x_2d.data_ptr<float>(),
      reinterpret_cast<const uint32_t*>(qw_c.data_ptr<int32_t>()),
      sc_c.data_ptr<float>(),
      zr_c.data_ptr<float>(),
      bias_ptr,
      y_2d.data_ptr<float>(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      static_cast<int>(group_size),
      stream);

  orig_shape.back() = N;
  return y_2d.view(orig_shape);
}

torch::Tensor rmsnorm_op(
    const torch::Tensor& x,
    const torch::Tensor& scale,
    double eps) {
  TORCH_CHECK(x.is_cuda() && scale.is_cuda(), "rmsnorm inputs must be CUDA");
  auto orig_shape = x.sizes().vec();
  int64_t D = orig_shape.back();
  int64_t M = x.numel() / D;
  auto x_c = x.contiguous();
  auto sc_c = scale.contiguous();
  auto y = torch::empty_like(x_c);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  magentart::cuda::launch_rmsnorm(
      x_c.data_ptr<float>(),
      sc_c.data_ptr<float>(),
      y.data_ptr<float>(),
      static_cast<int>(M),
      static_cast<int>(D),
      static_cast<float>(eps),
      stream);
  return y.view(orig_shape);
}

torch::Tensor kv_cache_update_op(
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor mask_cache,
    torch::Tensor pos,
    const torch::Tensor& k_new,
    const torch::Tensor& v_new) {
  TORCH_CHECK(k_cache.is_cuda(), "k_cache must be CUDA");
  auto kn = k_new.contiguous();
  auto vn = v_new.contiguous();
  const int B = static_cast<int>(k_cache.size(0));
  const int H = static_cast<int>(k_cache.size(1));
  const int C = static_cast<int>(k_cache.size(2));
  const int D_h = static_cast<int>(k_cache.size(3));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(k_cache.device().index());
  magentart::cuda::launch_kv_cache_update(
      k_cache.data_ptr<float>(),
      v_cache.data_ptr<float>(),
      mask_cache.data_ptr<bool>(),
      pos.data_ptr<int64_t>(),
      kn.data_ptr<float>(),
      vn.data_ptr<float>(),
      B, H, C, D_h, stream);
  return pos;
}

}  // namespace ops
}  // namespace magentart

TORCH_LIBRARY(magentart, m) {
  m.def("w4a32_linear(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, int group_size) -> Tensor");
  m.def("w8a32_linear(Tensor x, Tensor qweight, Tensor scales, Tensor zeros, Tensor? bias, int group_size) -> Tensor");
  m.def("rmsnorm(Tensor x, Tensor scale, float eps) -> Tensor");
  m.def("kv_cache_update(Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor(c!) mask_cache, Tensor(d!) pos, Tensor k_new, Tensor v_new) -> Tensor");
}

TORCH_LIBRARY_IMPL(magentart, CUDA, m) {
  m.impl("w4a32_linear", &magentart::ops::w4a32_linear_op);
  m.impl("w8a32_linear", &magentart::ops::w8a32_linear_op);
  m.impl("rmsnorm", &magentart::ops::rmsnorm_op);
  m.impl("kv_cache_update", &magentart::ops::kv_cache_update_op);
}
