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

#pragma once

/// @file wasapi_audio.h
/// @brief Zero-dependency native Windows WASAPI 48 kHz stereo float32 output.

#ifdef _WIN32

#include <audioclient.h>
#include <avrt.h>
#include <mmdeviceapi.h>
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <iostream>
#include <thread>
#include <vector>

namespace magentart {
namespace windows {

class WasapiAudioOutput {
 public:
  using RenderCallback = std::function<void(float* interleaved_stereo, std::size_t frames)>;

  WasapiAudioOutput() = default;
  ~WasapiAudioOutput() { stop(); }

  bool start(RenderCallback cb) {
    if (running_.exchange(true)) return true;
    cb_ = std::move(cb);
    thread_ = std::thread(&WasapiAudioOutput::audio_thread, this);
    return true;
  }

  void stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) thread_.join();
  }

 private:
  void audio_thread() {
    // Reopen when the device disappears or the default device changes under us.
    while (running_.load(std::memory_order_relaxed)) {
      run_stream();
      for (int i = 0; i < 10 && running_.load(std::memory_order_relaxed); ++i) Sleep(100);
    }
  }

  void run_stream() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);

    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* device = nullptr;
    IAudioClient* client = nullptr;
    IAudioRenderClient* render = nullptr;
    HANDLE event_handle = nullptr;

    auto cleanup = [&]() {
      if (client) client->Stop();
      if (event_handle) CloseHandle(event_handle);
      if (render) render->Release();
      if (client) client->Release();
      if (device) device->Release();
      if (enumerator) enumerator->Release();
      CoUninitialize();
    };

    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                __uuidof(IMMDeviceEnumerator),
                                reinterpret_cast<void**>(&enumerator)))) {
      std::cerr << "[WASAPI] Failed to create MMDeviceEnumerator\n";
      cleanup();
      return;
    }
    if (FAILED(enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device))) {
      std::cerr << "[WASAPI] Failed to get default audio output device\n";
      cleanup();
      return;
    }
    if (FAILED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                reinterpret_cast<void**>(&client)))) {
      std::cerr << "[WASAPI] Failed to activate IAudioClient\n";
      cleanup();
      return;
    }

    WAVEFORMATEXTENSIBLE wf{};
    wf.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    wf.Format.nChannels = 2;
    wf.Format.nSamplesPerSec = 48000;
    wf.Format.wBitsPerSample = 32;
    wf.Format.nBlockAlign = wf.Format.nChannels * (wf.Format.wBitsPerSample / 8);
    wf.Format.nAvgBytesPerSec = wf.Format.nSamplesPerSec * wf.Format.nBlockAlign;
    wf.Format.cbSize = 22;
    wf.Samples.wValidBitsPerSample = 32;
    wf.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
    wf.SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

    // 20 ms shared-mode buffer with automatic sample-rate conversion if needed.
    const REFERENCE_TIME buffer_duration = 200000;  // 20 ms in 100-ns units
    DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                  AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                  AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags,
                                  buffer_duration, 0,
                                  reinterpret_cast<WAVEFORMATEX*>(&wf), nullptr))) {
      std::cerr << "[WASAPI] IAudioClient::Initialize failed\n";
      cleanup();
      return;
    }

    event_handle = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    client->SetEventHandle(event_handle);

    UINT32 buffer_frames = 0;
    client->GetBufferSize(&buffer_frames);
    if (FAILED(client->GetService(__uuidof(IAudioRenderClient),
                                  reinterpret_cast<void**>(&render)))) {
      std::cerr << "[WASAPI] Failed to get IAudioRenderClient\n";
      cleanup();
      return;
    }

    // Boost thread to Pro Audio priority via MMCSS.
    DWORD task_idx = 0;
    HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_idx);

    client->Start();
    std::cout << "[WASAPI] Started 48 kHz stereo float32 stream (buffer="
              << buffer_frames << " frames)\n";

    while (running_.load(std::memory_order_relaxed)) {
      WaitForSingleObject(event_handle, 50);
      UINT32 padding = 0;
      if (FAILED(client->GetCurrentPadding(&padding))) break;
      const UINT32 avail = buffer_frames - padding;
      if (avail == 0) continue;

      BYTE* data = nullptr;
      if (SUCCEEDED(render->GetBuffer(avail, &data))) {
        cb_(reinterpret_cast<float*>(data), avail);
        render->ReleaseBuffer(avail, 0);
      }
    }

    if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
    cleanup();
  }

  RenderCallback cb_;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

class WasapiAudioInput {
 public:
  using CaptureCallback = std::function<void(const float* interleaved_stereo, std::size_t frames)>;

  WasapiAudioInput() = default;
  ~WasapiAudioInput() { stop(); }

  bool start(CaptureCallback cb) {
    if (running_.exchange(true)) return true;
    cb_ = std::move(cb);
    thread_ = std::thread(&WasapiAudioInput::capture_thread, this);
    return true;
  }

  void stop() {
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) thread_.join();
  }

 private:
  void capture_thread() {
    // Reopen when the device disappears or the default device changes under us.
    while (running_.load(std::memory_order_relaxed)) {
      run_stream();
      for (int i = 0; i < 10 && running_.load(std::memory_order_relaxed); ++i) Sleep(100);
    }
  }

  void run_stream() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);

    IMMDeviceEnumerator* enumerator = nullptr;
    IMMDevice* device = nullptr;
    IAudioClient* client = nullptr;
    IAudioCaptureClient* capture = nullptr;
    HANDLE event_handle = nullptr;

    auto cleanup = [&]() {
      if (client) client->Stop();
      if (event_handle) CloseHandle(event_handle);
      if (capture) capture->Release();
      if (client) client->Release();
      if (device) device->Release();
      if (enumerator) enumerator->Release();
      CoUninitialize();
    };

    if (FAILED(CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                __uuidof(IMMDeviceEnumerator),
                                reinterpret_cast<void**>(&enumerator)))) {
      cleanup();
      return;
    }
    if (FAILED(enumerator->GetDefaultAudioEndpoint(eCapture, eConsole, &device))) {
      std::cerr << "[WASAPI-In] Failed to get default audio capture device\n";
      cleanup();
      return;
    }
    if (FAILED(device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr,
                                reinterpret_cast<void**>(&client)))) {
      cleanup();
      return;
    }

    WAVEFORMATEXTENSIBLE wf{};
    wf.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    wf.Format.nChannels = 2;
    wf.Format.nSamplesPerSec = 48000;
    wf.Format.wBitsPerSample = 32;
    wf.Format.nBlockAlign = wf.Format.nChannels * (wf.Format.wBitsPerSample / 8);
    wf.Format.nAvgBytesPerSec = wf.Format.nSamplesPerSec * wf.Format.nBlockAlign;
    wf.Format.cbSize = 22;
    wf.Samples.wValidBitsPerSample = 32;
    wf.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
    wf.SubFormat = KSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

    const REFERENCE_TIME buffer_duration = 200000;
    DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                  AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                  AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    if (FAILED(client->Initialize(AUDCLNT_SHAREMODE_SHARED, flags,
                                  buffer_duration, 0,
                                  reinterpret_cast<WAVEFORMATEX*>(&wf), nullptr))) {
      std::cerr << "[WASAPI-In] IAudioClient::Initialize failed\n";
      cleanup();
      return;
    }

    event_handle = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    client->SetEventHandle(event_handle);

    if (FAILED(client->GetService(__uuidof(IAudioCaptureClient),
                                  reinterpret_cast<void**>(&capture)))) {
      cleanup();
      return;
    }

    DWORD task_idx = 0;
    HANDLE mmcss = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task_idx);

    client->Start();
    std::cout << "[WASAPI-In] Started 48 kHz stereo float32 capture stream\n";
    std::vector<float> silence;

    while (running_.load(std::memory_order_relaxed)) {
      WaitForSingleObject(event_handle, 50);
      UINT32 packet_len = 0;
      HRESULT hr = S_OK;
      while (SUCCEEDED(hr = capture->GetNextPacketSize(&packet_len)) && packet_len > 0) {
        BYTE* data = nullptr;
        UINT32 num_frames = 0;
        DWORD buf_flags = 0;
        if (SUCCEEDED(capture->GetBuffer(&data, &num_frames, &buf_flags, nullptr, nullptr))) {
          // A silent packet still stands for time that passed: deliver it as zeros,
          // or the model stalls whenever the input goes quiet.
          if (buf_flags & AUDCLNT_BUFFERFLAGS_SILENT) {
            silence.assign(static_cast<std::size_t>(num_frames) * 2, 0.0f);
            cb_(silence.data(), num_frames);
          } else if (num_frames > 0) {
            cb_(reinterpret_cast<const float*>(data), num_frames);
          }
          capture->ReleaseBuffer(num_frames);
        } else {
          break;
        }
      }
      if (FAILED(hr)) break;  // device unplugged or its format changed
    }

    if (mmcss) AvRevertMmThreadCharacteristics(mmcss);
    cleanup();
  }

  CaptureCallback cb_;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

}  // namespace windows
}  // namespace magentart

#endif  // _WIN32
