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

#include "cuda_realtime_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

#ifdef MAGENTART_WITH_LIBTORCH
#include <torch/script.h>
#include <torch/torch.h>
#endif

namespace magentart {
namespace windows {

struct CudaRealtimeRunner::Impl {
#ifdef MAGENTART_WITH_LIBTORCH
  torch::jit::script::Module module;
  bool model_loaded = false;
  torch::Device device{torch::kCUDA};
#else
  bool model_loaded = false;
#endif
  double test_phase = 0.0;
};

CudaRealtimeRunner::CudaRealtimeRunner() : impl_(std::make_unique<Impl>()) {}

CudaRealtimeRunner::~CudaRealtimeRunner() { stop(); }

bool CudaRealtimeRunner::load_model(const std::string& model_pt_path) {
  if (model_pt_path.empty()) {
    std::cout << "[CudaRealtimeRunner] No .pt model supplied; running in "
                 "WASAPI/MIDI dry-run mode.\n";
    return true;
  }
#ifdef MAGENTART_WITH_LIBTORCH
  try {
    impl_->device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
    impl_->module = torch::jit::load(model_pt_path, impl_->device);
    impl_->module.eval();
    impl_->model_loaded = true;
    std::cout << "[CudaRealtimeRunner] Loaded TorchScript model: "
              << model_pt_path << " on "
              << (impl_->device.is_cuda() ? "CUDA" : "CPU") << "\n";
    return true;
  } catch (const c10::Error& e) {
    std::cerr << "[CudaRealtimeRunner] Failed to load model: " << e.what()
              << "\n";
    return false;
  }
#else
  std::cerr << "[CudaRealtimeRunner] Built without LibTorch; cannot load "
            << model_pt_path << "\n";
  return false;
#endif
}

void CudaRealtimeRunner::start() {
  if (running_.exchange(true)) return;
  inference_thread_ = std::thread(&CudaRealtimeRunner::inference_loop, this);
}

void CudaRealtimeRunner::stop() {
  playing_.store(false, std::memory_order_relaxed);
  if (!running_.exchange(false)) return;
  if (inference_thread_.joinable()) {
    inference_thread_.join();
  }
}

void CudaRealtimeRunner::set_playing(bool playing) {
  playing_.store(playing, std::memory_order_relaxed);
  if (!playing) {
    ring_l_.clear();
    ring_r_.clear();
  }
}

void CudaRealtimeRunner::reset_model() {
  reset_requested_.store(true, std::memory_order_relaxed);
  ring_l_.clear();
  ring_r_.clear();
}

void CudaRealtimeRunner::set_param(int index, float value) {
  switch (index) {
    case 0: temperature_.store(value, std::memory_order_relaxed); break;
    case 1: top_k_.store(std::max(1, static_cast<int>(std::lround(value))), std::memory_order_relaxed); break;
    case 3: cfg_musiccoca_.store(value, std::memory_order_relaxed); break;
    case 4: cfg_notes_.store(value, std::memory_order_relaxed); break;
    case 5: volume_db_.store(value, std::memory_order_relaxed); break;
    case 6: mute_.store(value >= 0.5f, std::memory_order_relaxed); break;
    case 7: unmask_width_.store(static_cast<int>(std::lround(value)), std::memory_order_relaxed); break;
    case 31: if (value >= 0.5f) reset_model(); break;
    case 39: drumless_.store(value >= 0.5f, std::memory_order_relaxed); break;
    case 45: midi_gate_.store(value >= 0.5f, std::memory_order_relaxed); break;
    case 46: onset_mode_.store(value >= 0.5f, std::memory_order_relaxed); break;
    case 48: cfg_drums_.store(value, std::memory_order_relaxed); break;
    default: break;
  }
}

void CudaRealtimeRunner::read_audio_interleaved(float* out_interleaved,
                                                std::size_t num_frames) {
  if (!playing_.load(std::memory_order_relaxed)) {
    std::fill_n(out_interleaved, num_frames * 2, 0.0f);
    return;
  }

  float tmp_l[2048];
  float tmp_r[2048];
  const float gain = mute_.load(std::memory_order_relaxed)
                         ? 0.0f
                         : std::pow(10.0f, volume_db_.load(std::memory_order_relaxed) / 20.0f);

  std::size_t done = 0;
  while (done < num_frames) {
    const std::size_t chunk = std::min<std::size_t>(num_frames - done, 2048);
    const std::size_t got_l = ring_l_.read(tmp_l, chunk);
    const std::size_t got_r = ring_r_.read(tmp_r, chunk);
    const std::size_t got = std::min(got_l, got_r);
    if (got < chunk) {
      dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < chunk; ++i) {
      const float l = (i < got) ? std::clamp(tmp_l[i] * gain, -1.0f, 1.0f) : 0.0f;
      const float r = (i < got) ? std::clamp(tmp_r[i] * gain, -1.0f, 1.0f) : 0.0f;
      out_interleaved[(done + i) * 2 + 0] = l;
      out_interleaved[(done + i) * 2 + 1] = r;
    }
    done += chunk;
  }
}

RunnerMetrics CudaRealtimeRunner::get_metrics() const {
  RunnerMetrics m;
  m.frame_ms = frame_ms_.load(std::memory_order_relaxed);
  m.generation_rtf = m.frame_ms / 40.0f;
  m.left_level = left_level_.load(std::memory_order_relaxed);
  m.right_level = right_level_.load(std::memory_order_relaxed);
  m.buffer_avail = ring_l_.available_read();
  m.buffer_cap = kRingCapacity;
  m.dropped_frames = dropped_frames_.load(std::memory_order_relaxed);
  return m;
}

void CudaRealtimeRunner::inference_loop() {
  std::vector<float> buf_l(kFrameSamples, 0.0f);
  std::vector<float> buf_r(kFrameSamples, 0.0f);
  const std::size_t target_fill = kFrameSamples * 4;  // 160 ms cushion

  while (running_.load(std::memory_order_relaxed)) {
    if (!playing_.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }
    if (ring_l_.available_read() >= target_fill) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Consume latched MIDI note states for this 25 Hz frame
    bool any_note = false;
    int active_pitch = 60;
    for (int p = 0; p < 128; ++p) {
      auto st = midi_tracker_.evaluateAndUpdate(p);
      if (st != magentart::core::NOTE_IDLE) {
        any_note = true;
        active_pitch = p;
      }
    }

    if (impl_->model_loaded) {
#ifdef MAGENTART_WITH_LIBTORCH
      torch::NoGradGuard no_grad;
      // Placeholder for TorchScript step invocation once exported via export_libtorch.py.
      // Outputs [1, 1920, 2] stereo float32.
      std::fill(buf_l.begin(), buf_l.end(), 0.0f);
      std::fill(buf_r.begin(), buf_r.end(), 0.0f);
#endif
    } else {
      // Dry-run mode: soft sine wave driven by MIDI pitch so WASAPI + WinMM
      // audio/MIDI latency can be tested immediately.
      const double freq = 440.0 * std::pow(2.0, (active_pitch - 69) / 12.0);
      const double dphi = 2.0 * 3.14159265358979323846 * freq / static_cast<double>(kSampleRate);
      const float amp = any_note ? 0.15f : 0.02f;
      for (std::size_t i = 0; i < kFrameSamples; ++i) {
        const float s = amp * static_cast<float>(std::sin(impl_->test_phase));
        buf_l[i] = s;
        buf_r[i] = s;
        impl_->test_phase += dphi;
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const float dt_ms =
        std::chrono::duration<float, std::milli>(t1 - t0).count();

    ring_l_.write(buf_l.data(), kFrameSamples);
    ring_r_.write(buf_r.data(), kFrameSamples);

    float sum_l = 0.0f, sum_r = 0.0f;
    for (std::size_t i = 0; i < kFrameSamples; ++i) {
      sum_l += buf_l[i] * buf_l[i];
      sum_r += buf_r[i] * buf_r[i];
    }
    frame_ms_.store(dt_ms, std::memory_order_relaxed);
    left_level_.store(std::min(1.0f, std::sqrt(sum_l / kFrameSamples) * 2.5f),
                      std::memory_order_relaxed);
    right_level_.store(std::min(1.0f, std::sqrt(sum_r / kFrameSamples) * 2.5f),
                       std::memory_order_relaxed);
  }
}

}  // namespace windows
}  // namespace magentart
