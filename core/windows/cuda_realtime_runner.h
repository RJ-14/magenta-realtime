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
/// Loads a TorchScript `.pt` model exported by `export_libtorch.py`, captures
/// its 1-frame step inside a C++ `at::cuda::CUDAGraph`, and streams 48 kHz
/// stereo float32 audio into lock-free `magentart::core::RingBuffer`s for
/// zero-jitter WASAPI playback.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <magentart/ring_buffer.h>
#include "midi_note_tracker.h"

namespace magentart {
namespace windows {

inline constexpr std::size_t kSampleRate = 48000;
inline constexpr std::size_t kFrameSamples = 1920;  // 40 ms @ 48 kHz (25 Hz)
inline constexpr std::size_t kRingCapacity = kFrameSamples * 16;
inline constexpr std::size_t kMrt2CondChannels = 144;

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

  /// Load an exported TorchScript (.pt) model onto CUDA and capture CUDA Graph.
  /// If `model_pt_path` is empty, runs in dry-run test-tone mode.
  bool load_model(const std::string& model_pt_path, bool use_cuda_graph = true);

  void start();
  void stop();

  void set_playing(bool playing);
  bool is_playing() const { return playing_.load(std::memory_order_relaxed); }

  void reset_model();

  /// Thread-safe parameter setter matching MRT2 UI ParamIndex.
  void set_param(int index, float value);

  /// Thread-safe MusicCoCa 12-level RVQ token update.
  void set_musiccoca_tokens(const std::array<int, 12>& tokens);

  /// Thread-safe MIDI events (callable directly from WinMM callback).
  void note_on(int pitch) { midi_tracker_.noteOn(pitch); }
  void note_off(int pitch) { midi_tracker_.noteOff(pitch); }

  /// Lock-free audio-thread read (called from WASAPI render loop).
  void read_audio_interleaved(float* out_interleaved, std::size_t num_frames);

  /// Run a synchronous C++ benchmark of `steps` frames (for CLI verification).
  void benchmark(int steps = 100);

  RunnerMetrics get_metrics() const;

  /// JSON protocol matching the official macOS MRT2 React UI (`window.updateState`).
  std::string get_ui_state_json() const;
  void handle_ui_message_json(const std::string& json_msg);

 private:
  void inference_loop();
  void build_conditioning(int32_t* out_144, bool& any_note, int& active_pitch);

  struct Impl;
  std::unique_ptr<Impl> impl_;

  magentart::core::RingBuffer<float> ring_l_{kRingCapacity};
  magentart::core::RingBuffer<float> ring_r_{kRingCapacity};
  magentart::core::MidiNoteTracker midi_tracker_;

  std::string model_name_ = "dry-run";
  mutable std::mutex mc_mutex_;
  std::array<int, 12> musiccoca_tokens_{
      325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782};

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
