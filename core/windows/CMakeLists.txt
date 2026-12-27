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

# Phase B: Native Windows C++20 + CUDA (Pascal sm_61+) inference core library.
# Reuses:
#   - core/cuda/w4a32_gemv.cu        (Pascal W4A32/W8A32 + fused RMSNorm/KV kernels)
#   - core/cuda/fused_ops.cu         (fused attention step + top-k sampling kernels)
#   - core/cuda/torch_library_ops.cpp (TORCH_LIBRARY(magentart) op registration)
#   - core/src/midi_note_tracker.cpp

cmake_minimum_required(VERSION 3.24)
project(magentart_windows_core LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()

set(MAGENTART_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

option(MAGENTART_USE_LIBTORCH "Link LibTorch C++ for .pt model execution" ON)
set(_HAS_LIBTORCH FALSE)
if(MAGENTART_USE_LIBTORCH)
  find_package(CUDAToolkit QUIET)
  # CUDA 12.4+ dropped nvToolsExt in favor of header-only NVTX3, but PyTorch
  # 2.6's Caffe2/public/cuda.cmake still references CUDA::nvToolsExt.
  if(NOT TARGET CUDA::nvToolsExt)
    add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
  endif()
  if(NOT DEFINED Torch_DIR AND EXISTS "${MAGENTART_ROOT}/.venv/Lib/site-packages/torch/share/cmake/Torch")
    set(Torch_DIR "${MAGENTART_ROOT}/.venv/Lib/site-packages/torch/share/cmake/Torch")
  endif()
  find_package(Torch QUIET)
  if(Torch_FOUND)
    set(_HAS_LIBTORCH TRUE)
  endif()
endif()

set(_CORE_SOURCES
    cuda_realtime_runner.cpp
    "${MAGENTART_ROOT}/core/cuda/w4a32_gemv.cu"
    "${MAGENTART_ROOT}/core/cuda/fused_ops.cu"
    "${MAGENTART_ROOT}/core/src/midi_note_tracker.cpp"
)

if(_HAS_LIBTORCH)
  list(APPEND _CORE_SOURCES "${MAGENTART_ROOT}/core/cuda/torch_library_ops.cpp")
endif()

add_library(magentart_windows_core STATIC ${_CORE_SOURCES})

target_include_directories(magentart_windows_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${MAGENTART_ROOT}/core/include"
    "${MAGENTART_ROOT}/core/src"
    "${MAGENTART_ROOT}/core/cuda"
)

if(WIN32)
  target_compile_definitions(magentart_windows_core PUBLIC NOMINMAX)
  target_link_libraries(magentart_windows_core PUBLIC winmm shell32)
endif()

if(_HAS_LIBTORCH)
  message(STATUS "magentart_windows_core: Linking LibTorch from ${Torch_DIR}")
  target_compile_definitions(magentart_windows_core PUBLIC MAGENTART_WITH_LIBTORCH=1)
  target_link_libraries(magentart_windows_core PUBLIC "${TORCH_LIBRARIES}")
  if(MSVC)
    # Prevent MSVC from stripping static TORCH_LIBRARY(magentart) registration!
    target_link_options(magentart_windows_core INTERFACE "/WHOLEARCHIVE:magentart_windows_core.lib")
  endif()
else()
  message(WARNING "LibTorch not found; building CudaRealtimeRunner in dry-run WASAPI/MIDI mode. Set -DTorch_DIR=... to enable LibTorch.")
endif()
