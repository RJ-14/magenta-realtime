# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the magenta_rt_cuda PyTorch extension (targets Pascal sm_61+ by default).

Usage on Windows (from repo root, inside Developer Command Prompt or with MSVC on PATH):
    pip install --no-build-isolation ./core/cuda
"""

import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Default to sm_61 (Quadro P4000 / GTX 10xx Pascal) plus PTX for forward compat.
# Users can override with TORCH_CUDA_ARCH_LIST="6.1" or "6.1;7.5;8.6".
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "6.1+PTX")

nvcc_flags = [
    "-O3",
    "--use_fast_math",
    "-lineinfo",
]
cxx_flags = ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3"]

setup(
    name="magenta_rt_cuda",
    version="0.2.0",
    description="Pascal-friendly W4A32/W8A32 CUDA kernels for Magenta RealTime",
    ext_modules=[
        CUDAExtension(
            name="magenta_rt_cuda",
            sources=[
                "torch_ops.cpp",
                "torch_library_ops.cpp",
                "w4a32_gemv.cu",
                "fused_ops.cu",
            ],
            depends=["torch_library_ops.h", "w4a32_gemv.cuh", "kernel_common.cuh"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
