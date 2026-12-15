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

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "w4a32_gemv.cuh"

namespace {

torch::Tensor w4a32_linear(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor zeros,
    c10::optional<torch::Tensor> bias,
    int64_t group_size) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32,
              "qweight must be int32 (bitcast uint32 packed 8x4-bit)");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(zeros.scalar_type() == torch::kFloat32, "zeros must be float32");

  auto orig_shape = x.sizes().vec();
  int64_t K = orig_shape.back();
  int64_t M = x.numel() / K;
  int64_t N = qweight.size(0);

  TORCH_CHECK(K == qweight.size(1) * 8,
              "K mismatch: x has K=", K, ", qweight expects ", qweight.size(1) * 8);
  TORCH_CHECK(group_size > 0 && (group_size % 8) == 0 && (K % group_size) == 0,
              "K must be a multiple of group_size and group_size a multiple of 8");

  auto x_2d = x.contiguous().view({M, K});
  auto qw_c = qweight.contiguous();
  auto sc_c = scales.contiguous();
  auto zr_c = zeros.contiguous();

  const float* bias_ptr = nullptr;
  torch::Tensor bias_c;
  if (bias.has_value() && bias.value().defined()) {
    bias_c = bias.value().contiguous();
    TORCH_CHECK(bias_c.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias_c.numel() == N, "bias size must equal N");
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

torch::Tensor w8a32_linear(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor zeros,
    c10::optional<torch::Tensor> bias,
    int64_t group_size) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(qweight.is_cuda(), "qweight must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt32,
              "qweight must be int32 (bitcast uint32 packed 4x8-bit)");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(zeros.scalar_type() == torch::kFloat32, "zeros must be float32");

  auto orig_shape = x.sizes().vec();
  int64_t K = orig_shape.back();
  int64_t M = x.numel() / K;
  int64_t N = qweight.size(0);

  TORCH_CHECK(K == qweight.size(1) * 4,
              "K mismatch: x has K=", K, ", qweight expects ", qweight.size(1) * 4);
  TORCH_CHECK(group_size > 0 && (group_size % 4) == 0 && (K % group_size) == 0,
              "K must be a multiple of group_size and group_size a multiple of 4");

  auto x_2d = x.contiguous().view({M, K});
  auto qw_c = qweight.contiguous();
  auto sc_c = scales.contiguous();
  auto zr_c = zeros.contiguous();

  const float* bias_ptr = nullptr;
  torch::Tensor bias_c;
  if (bias.has_value() && bias.value().defined()) {
    bias_c = bias.value().contiguous();
    TORCH_CHECK(bias_c.scalar_type() == torch::kFloat32, "bias must be float32");
    TORCH_CHECK(bias_c.numel() == N, "bias size must equal N");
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

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor scale, double eps) {
  TORCH_CHECK(x.is_cuda() && scale.is_cuda(), "rmsnorm inputs must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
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

void kv_cache_update(
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor mask_cache,
    torch::Tensor pos,
    torch::Tensor k_new,
    torch::Tensor v_new) {
  TORCH_CHECK(k_cache.is_cuda(), "k_cache must be CUDA");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "caches must be contiguous");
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
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Magenta RealTime Pascal-friendly W4A32/W8A32 + fused CUDA kernels";
  m.def("w4a32_linear", &w4a32_linear, "W4A32 quantized linear (CUDA)");
  m.def("w8a32_linear", &w8a32_linear, "W8A32 quantized linear (CUDA)");
  m.def("rmsnorm", &rmsnorm, "Fused RMSNorm (CUDA)");
  m.def("kv_cache_update", &kv_cache_update, "Fused circular KV-cache update (CUDA)");
}
