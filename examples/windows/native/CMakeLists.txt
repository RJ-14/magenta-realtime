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

# Phase B: Native Windows C++20 Standalone App (CUDA + WASAPI + WinMM MIDI + WebView2)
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

option(MAGENTART_ENABLE_WEBVIEW2 "Embed Microsoft Edge WebView2 UI window" ON)
if(WIN32 AND MAGENTART_ENABLE_WEBVIEW2)
  set(_WV2_DIR "${CMAKE_CURRENT_BINARY_DIR}/_deps/webview2")
  set(_WV2_NUPKG "${CMAKE_CURRENT_BINARY_DIR}/_deps/webview2.nupkg")
  if(NOT EXISTS "${_WV2_DIR}/build/native/include/WebView2.h")
    file(MAKE_DIRECTORY "${_WV2_DIR}")
    file(DOWNLOAD
        "https://www.nuget.org/api/v2/package/Microsoft.Web.WebView2/1.0.2903.40"
        "${_WV2_NUPKG}"
        STATUS _DL_STATUS
        TLS_VERIFY ON)
    list(GET _DL_STATUS 0 _DL_CODE)
    if(_DL_CODE EQUAL 0)
      file(ARCHIVE_EXTRACT INPUT "${_WV2_NUPKG}" DESTINATION "${_WV2_DIR}")
    else()
      message(WARNING "Could not download WebView2 NuGet package; building in console mode.")
    endif()
  endif()

  if(EXISTS "${_WV2_DIR}/build/native/include/WebView2.h")
    message(STATUS "MagentaRTWindows: Enabling Microsoft Edge WebView2 UI host")
    target_compile_definitions(MagentaRTWindows PRIVATE MAGENTART_WITH_WEBVIEW2=1)
    target_include_directories(MagentaRTWindows PRIVATE "${_WV2_DIR}/build/native/include")
    target_link_libraries(MagentaRTWindows PRIVATE
        "${_WV2_DIR}/build/native/x64/WebView2LoaderStatic.lib"
        shlwapi
        version
    )
  endif()
endif()

if(WIN32)
  target_link_libraries(MagentaRTWindows PRIVATE
      winmm
      ole32
      avrt
      ksuser
  )
endif()
