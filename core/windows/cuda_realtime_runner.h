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

/// @file cuda_realtime_runner.h
/// @brief Phase B native C++20 / CUDA real-time runner for Windows.
///
/// Mirrors `magentart::core::RealtimeRunner` on macOS, replacing MLX/Metal
/// with LibTorch CUDA + our custom Pascal sm_61 W4A32/W8A32 kernels while
/// reusing `magentart::core::RingBuffer` and `magentart::core::MidiNoteTracker`
/// for zero-jitter, lock-free WASAPI/ASIO audio callbacks.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include <magentart/ring_buffer.h>
#include "midi_note_tracker.h"

namespace magentart {
namespace windows {

inline constexpr std::size_t kSampleRate = 48000;
inline constexpr std::size_t kFrameSamples = 1920;  // 40 ms @ 48 kHz (25 Hz)
inline constexpr std::size_t kRingCapacity = kFrameSamples * 16;

struct RunnerMetrics {
  float frame_ms = 0.0f;
  float generation_rtf = 0.0f;
  float left_level = 0.0f;
  float right_level = 0.0f;
  std::size_t buffer_avail = 0;
  std::size_t buffer_cap = kRingCapacity;
  uint64_t dropped_frames = 0;
};

class CudaRealtimeRunner {
 public:
  CudaRealtimeRunner();
  ~CudaRealtimeRunner();

  CudaRealtimeRunner(const CudaRealtimeRunner&) = delete;
  CudaRealtimeRunner& operator=(const CudaRealtimeRunner&) = delete;

  /// Load an exported TorchScript (.pt) model onto CUDA (optional; if empty,
  /// runs in dry-run test-tone mode so WASAPI + MIDI + UI can be verified).
  bool load_model(const std::string& model_pt_path);

  void start();
  void stop();

  void set_playing(bool playing);
  bool is_playing() const { return playing_.load(std::memory_order_relaxed); }

  void reset_model();

  /// Thread-safe parameter setter matching MRT2 UI ParamIndex.
  void set_param(int index, float value);

  /// Thread-safe MIDI events (callable directly from WinMM callback).
  void note_on(int pitch) { midi_tracker_.noteOn(pitch); }
  void note_off(int pitch) { midi_tracker_.noteOff(pitch); }

  /// Lock-free audio-thread read (called from WASAPI render loop).
  /// Writes interleaved stereo float32 samples into `out_interleaved`.
  void read_audio_interleaved(float* out_interleaved, std::size_t num_frames);

  RunnerMetrics get_metrics() const;

 private:
  void inference_loop();

  struct Impl;
  std::unique_ptr<Impl> impl_;

  magentart::core::RingBuffer<float> ring_l_{kRingCapacity};
  magentart::core::RingBuffer<float> ring_r_{kRingCapacity};
  magentart::core::MidiNoteTracker midi_tracker_;

  std::atomic<bool> running_{false};
  std::atomic<bool> playing_{false};
  std::atomic<bool> reset_requested_{false};

  // Atomic MRT2 parameters
  std::atomic<float> temperature_{1.1f};
  std::atomic<int> top_k_{50};
  std::atomic<float> cfg_musiccoca_{1.6f};
  std::atomic<float> cfg_notes_{2.4f};
  std::atomic<float> cfg_drums_{4.0f};
  std::atomic<float> volume_db_{0.0f};
  std::atomic<bool> mute_{false};
  std::atomic<bool> drumless_{false};
  std::atomic<bool> midi_gate_{false};
  std::atomic<bool> onset_mode_{true};
  std::atomic<int> unmask_width_{0};

  // Telemetry atomics
  std::atomic<float> frame_ms_{0.0f};
  std::atomic<float> left_level_{0.0f};
  std::atomic<float> right_level_{0.0f};
  std::atomic<uint64_t> dropped_frames_{0};

  std::thread inference_thread_;
};

}  // namespace windows
}  // namespace magentart
