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
/// stereo float32 audio into a lock-free `StereoRing` for WASAPI playback.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "child_process.h"
#include "midi_note_tracker.h"
#include "prompt_encoder.h"
#include "stereo_ring.h"

namespace magentart {
namespace windows {

inline constexpr std::size_t kSampleRate = 48000;
inline constexpr std::size_t kFrameSamples = 1920;  // 40 ms @ 48 kHz (25 Hz)
inline constexpr std::size_t kMrt2CondChannels = 144;
inline constexpr std::size_t kMrt3CondChannels = 24;

struct RunnerMetrics {
  float frame_ms = 0.0f;
  float generation_rtf = 0.0f;
  float left_level = 0.0f;
  float right_level = 0.0f;
  std::size_t buffer_avail = 0;
  std::size_t buffer_cap = 0;
  uint64_t dropped_frames = 0;
};

/// File that `python -m magenta_rt.torch.download <model> --export` writes to exports/.
/// MRT2 files without the "_q12" suffix come from an exporter with wrong attention
/// sinks, so they are deliberately not picked up.
inline std::string export_file_name(const std::string& model_name) {
  if (model_name == "mrt3_base") return model_name + "_w4a32_q8.pt";
  // mrt2_small is fast enough for 8-bit weights; 4-bit makes it ignore the prompt more.
  return model_name + (model_name == "mrt2_small" ? "_w8a32_q12.pt" : "_w4a32_q12.pt");
}

class CudaRealtimeRunner {
 public:
  /// ``python_command`` runs the prompt encoder and the model downloader. By
  /// default it is `.venv` Python if present, else `python` from PATH.
  explicit CudaRealtimeRunner(std::vector<std::string> python_command = default_python_command());
  ~CudaRealtimeRunner();

  static std::vector<std::string> default_python_command();

  CudaRealtimeRunner(const CudaRealtimeRunner&) = delete;
  CudaRealtimeRunner& operator=(const CudaRealtimeRunner&) = delete;

  /// Load an exported TorchScript (.pt) model (MRT2 or MRT3) onto CUDA and capture CUDA Graph.
  /// If `model_pt_path` is empty, runs in dry-run test-tone mode. On failure the
  /// previous model stays loaded. Must not be called while running.
  bool load_model(const std::string& model_pt_path, bool use_cuda_graph = true);

  /// True when the loaded `.pt` is an MRT3 audio-to-audio model (includes SpectroStreamEncoder).
  bool is_a2a() const { return is_a2a_.load(std::memory_order_relaxed); }

  void start();
  void stop();

  void set_playing(bool playing);
  bool is_playing() const { return playing_.load(std::memory_order_relaxed); }

  void reset_model();

  /// Thread-safe parameter setter matching MRT2 UI ParamIndex.
  void set_param(int index, float value);

  /// Set MRT3 accompaniment role index (0..8 matching ROLE_NAMES, or -1 for unconditioned).
  void set_role(int role_index) { role_index_.store(role_index, std::memory_order_relaxed); }

  /// Thread-safe MusicCoCa 12-level RVQ token update.
  void set_musiccoca_tokens(const std::array<int, 12>& tokens);

  /// Thread-safe MIDI events (callable directly from WinMM callback or UI keyboard).
  void note_on(int pitch) {
    if (pitch < 0 || pitch >= 128) return;
    active_notes_[pitch].store(true, std::memory_order_relaxed);
    midi_tracker_.noteOn(pitch);
  }
  void note_off(int pitch) {
    if (pitch < 0 || pitch >= 128) return;
    active_notes_[pitch].store(false, std::memory_order_relaxed);
    midi_tracker_.noteOff(pitch);
  }

  /// Lock-free audio-thread read (called from WASAPI render loop). Applies volume,
  /// mute and the MIDI gate with click-free gain changes.
  void read_audio_interleaved(float* out_interleaved, std::size_t num_frames);

  /// Lock-free audio-thread write for MRT3 live input (called from WASAPI capture loop).
  void write_input_audio_interleaved(const float* in_interleaved, std::size_t num_frames);

  /// Downloads + exports a model with Python in the background, then selects it.
  void download_model_async(const std::string& model_name);

  /// Hot-swaps the active TorchScript model from `exports/` in the background.
  /// Ignored while another download or switch is running.
  void select_model_async(const std::string& model_name);

  /// Run a synchronous C++ benchmark of `steps` frames (for CLI verification).
  void benchmark(int steps = 100);

  RunnerMetrics get_metrics() const;

  /// JSON protocol matching the official macOS MRT2 React UI. Returns the scripts
  /// (`window.updateState(...)` / `window.handleNativeEvent(...)`) to run in the
  /// page now: full state after `uiReady`, otherwise only live telemetry, so that
  /// values the user is editing are never overwritten.
  std::string take_ui_script();
  void handle_ui_message_json(const std::string& json_msg);

  /// Lists MIDI inputs for the UI. ``open(endpoint)`` runs on `selectMidiSource`
  /// and returns whether that input is now connected.
  void set_midi_sources(std::vector<std::string> names, int connected,
                        std::function<bool(int)> open);

  /// Tokens currently steering generation (after prompt encoding).
  std::array<int, 12> musiccoca_tokens() const;

 private:
  void inference_loop();
  void build_conditioning(int32_t* out_144, bool& any_note, int& active_pitch);
  void build_mrt3_conditioning(int32_t* out_24);
  std::size_t target_fill() const;
  std::size_t prime_level() const;
  std::string telemetry_json();
  std::string full_state_json();
  std::vector<std::string> local_models();
  std::string model_name() const;
  void set_model_name(const std::string& name);
  void set_download_progress(const char* status, double percent, const std::string& text,
                             const std::string& model);
  bool start_job(std::function<void()> job);
  void switch_model(const std::string& name);
  void queue_ui_event(const std::string& name, const std::string& json_value);

  struct Impl;
  std::unique_ptr<Impl> impl_;

  StereoRing out_ring_;
  StereoRing in_ring_;
  magentart::core::MidiNoteTracker midi_tracker_;

  const std::vector<std::string> python_command_;
  mutable std::mutex ui_mutex_;  // guards the UI-facing state below
  std::string model_name_ = "dry-run";
  std::string download_progress_json_ = "null";
  std::vector<std::string> ui_events_;
  bool full_state_requested_ = false;
  std::vector<std::string> midi_names_;
  int midi_connected_ = -1;
  std::function<bool(int)> open_midi_;
  std::vector<std::string> local_models_;
  std::chrono::steady_clock::time_point local_models_time_{};

  std::atomic<bool> is_a2a_{false};
  std::atomic<int> role_index_{0};  // 0 = bass
  mutable std::mutex mc_mutex_;
  std::array<int, 12> musiccoca_tokens_{
      325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782};

  std::atomic<bool> running_{false};
  std::atomic<bool> playing_{false};
  std::atomic<bool> reset_requested_{false};
  std::atomic<uint32_t> flush_epoch_{0};  // bumped whenever buffered audio is dropped
  std::atomic<bool> primed_{false};

  // Atomic MRT2/MRT3 parameters (matching official MRT2 defaults)
  std::atomic<float> temperature_{1.3f};
  std::atomic<int> top_k_{40};
  std::atomic<float> cfg_musiccoca_{3.0f};
  std::atomic<float> cfg_notes_{0.1f};
  std::atomic<float> cfg_drums_{1.0f};
  std::atomic<float> cfg_audio_{0.6f};
  std::atomic<float> cfg_role_{3.6f};
  std::atomic<float> volume_db_{0.0f};
  std::atomic<bool> mute_{false};
  std::atomic<bool> drumless_{false};
  std::atomic<bool> midi_gate_{false};
  std::atomic<bool> onset_mode_{true};
  std::atomic<int> unmask_width_{0};
  std::atomic<bool> bypass_{false};
  std::atomic<int> buffer_size_idx_{1};
  float output_gain_ = 0.0f;  // audio thread only

  // Telemetry atomics
  std::atomic<float> frame_ms_{0.0f};
  std::atomic<float> left_level_{0.0f};
  std::atomic<float> right_level_{0.0f};
  std::atomic<uint64_t> dropped_frames_{0};
  std::array<std::atomic<bool>, 128> active_notes_{};

  std::thread inference_thread_;

  // Model downloads and switches, one at a time.
  std::mutex job_mutex_;
  bool job_running_ = false;
  bool shutting_down_ = false;
  std::thread job_thread_;
  ChildProcess download_process_;

  PromptEncoder prompt_encoder_;  // last: its callback uses the members above
};

}  // namespace windows
}  // namespace magentart
