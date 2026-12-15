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

# Phase B: Native Windows C++20 Standalone App (CUDA + WASAPI + WinMM MIDI)
#
# Build from x64 Native Tools Command Prompt for VS 2022:
#   cmake -S examples/windows/native -B build_win -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build_win

cmake_minimum_required(VERSION 3.24)
project(MagentaRTWindows LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../../core/windows"
                 "${CMAKE_CURRENT_BINARY_DIR}/core_windows")

add_executable(MagentaRTWindows
    main.cpp
)

target_link_libraries(MagentaRTWindows PRIVATE
    magentart_windows_core
)

if(WIN32)
  target_link_libraries(MagentaRTWindows PRIVATE
      winmm
      ole32
      avrt
      ksuser
  )
endif()
