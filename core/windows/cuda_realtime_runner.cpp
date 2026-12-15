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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>

#ifdef MAGENTART_WITH_LIBTORCH
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/script.h>
#include <torch/torch.h>
#endif

namespace magentart {
namespace windows {

namespace {

int discretize_cfg(float value, float step, int max_bin, float min_val = -1.0f) {
  const float max_val = min_val + step * static_cast<float>(max_bin);
  const float clamped = std::clamp(value, min_val, max_val);
  const int bin = static_cast<int>(std::lround((clamped - min_val) / step));
  return std::clamp(bin, 0, max_bin);
}

/// Tiny JSON field extractor for simple flat MRT2Message payloads
/// (avoids pulling in a third-party JSON dependency for Phase B).
bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  auto pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + needle.size());
  if (pos == std::string::npos) return false;
  pos = json.find('"', pos + 1);
  if (pos == std::string::npos) return false;
  auto end = json.find('"', pos + 1);
  if (end == std::string::npos) return false;
  out = json.substr(pos + 1, end - pos - 1);
  return true;
}

bool extract_json_number(const std::string& json, const std::string& key, double& out) {
  const std::string needle = "\"" + key + "\"";
  auto pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + needle.size());
  if (pos == std::string::npos) return false;
  ++pos;
  while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) ++pos;
  if (pos >= json.size()) return false;
  if (json.compare(pos, 4, "true") == 0) { out = 1.0; return true; }
  if (json.compare(pos, 5, "false") == 0) { out = 0.0; return true; }
  char* endptr = nullptr;
  out = std::strtod(json.c_str() + pos, &endptr);
  return endptr != json.c_str() + pos;
}

}  // namespace

struct CudaRealtimeRunner::Impl {
#ifdef MAGENTART_WITH_LIBTORCH
  torch::jit::script::Module module;
  bool model_loaded = false;
  bool is_a2a = false;
  bool graph_captured = false;
  std::size_t cond_channels = kMrt2CondChannels;
  torch::Device device{torch::kCUDA};

  // Static GPU buffers for CUDA Graph replay
  torch::Tensor audio_in_cpu;
  torch::Tensor audio_in_buf;
  torch::Tensor cond_cpu;
  torch::Tensor cond_buf;
  torch::Tensor temp_buf;
  torch::Tensor topk_buf;
  torch::Tensor gumbel_buf;
  torch::Tensor audio_out;
  torch::Tensor audio_cpu;
  std::unique_ptr<at::cuda::CUDAGraph> graph;
  std::unordered_map<std::string, torch::Tensor> initial_state_buffers;

  void snapshot_initial_buffers() {
    torch::NoGradGuard no_grad;
    initial_state_buffers.clear();
    for (const auto& item : module.named_buffers()) {
      if (item.name.rfind("state_", 0) == 0) {
        initial_state_buffers[item.name] = item.value.clone();
      }
    }
  }

  void reset_buffers() {
    torch::NoGradGuard no_grad;
    if (!initial_state_buffers.empty()) {
      for (const auto& item : module.named_buffers()) {
        auto it = initial_state_buffers.find(item.name);
        if (it != initial_state_buffers.end()) {
          item.value.copy_(it->second);
        }
      }
      return;
    }
    for (const auto& item : module.named_buffers()) {
      if (item.name == "state_ss_lookahead_countdown") {
        item.value.fill_(1);
      } else if (item.name.rfind("state_", 0) == 0) {
        item.value.zero_();
      }
    }
  }

  torch::Tensor forward_once() {
    if (is_a2a) {
      return module.forward({audio_in_buf, cond_buf, temp_buf, topk_buf, gumbel_buf}).toTensor();
    }
    return module.forward({cond_buf, temp_buf, topk_buf, gumbel_buf}).toTensor();
  }

  void run_step(const int32_t* cond, const float* in_l, const float* in_r,
                float temp, int topk, float* out_l, float* out_r) {
    torch::NoGradGuard no_grad;
    if (is_a2a) {
      float* dst = audio_in_cpu.data_ptr<float>();
      if (in_l && in_r) {
        for (std::size_t i = 0; i < kFrameSamples; ++i) {
          dst[i * 2 + 0] = in_l[i];
          dst[i * 2 + 1] = in_r[i];
        }
      } else {
        std::memset(dst, 0, kFrameSamples * 2 * sizeof(float));
      }
      audio_in_buf.copy_(audio_in_cpu, /*non_blocking=*/true);
    }

    std::memcpy(cond_cpu.data_ptr<int32_t>(), cond, cond_channels * sizeof(int32_t));
    cond_buf.copy_(cond_cpu, /*non_blocking=*/true);
    temp_buf.fill_(temp);
    topk_buf.fill_(topk);

    // In-place Gumbel(0, 1) noise on GPU
    gumbel_buf.uniform_(1e-6f, 1.0f - 1e-6f);
    gumbel_buf.log_().neg_().log_().neg_();

    if (graph_captured && graph) {
      graph->replay();
    } else {
      auto out = forward_once();
      audio_out.copy_(out);
    }

    audio_cpu.copy_(audio_out, /*non_blocking=*/false);
    if (device.is_cuda()) {
      cudaDeviceSynchronize();
    }
    const float* src = audio_cpu.data_ptr<float>();
    for (std::size_t i = 0; i < kFrameSamples; ++i) {
      out_l[i] = src[i * 2 + 0];
      out_r[i] = src[i * 2 + 1];
    }
  }
#else
  bool model_loaded = false;
  bool is_a2a = false;
#endif
  double test_phase = 0.0;
};

CudaRealtimeRunner::CudaRealtimeRunner() : impl_(std::make_unique<Impl>()) {
  ring_l_.set_virtual_capacity(kRingCapacity);
  ring_r_.set_virtual_capacity(kRingCapacity);
  in_ring_l_.set_virtual_capacity(kRingCapacity);
  in_ring_r_.set_virtual_capacity(kRingCapacity);
}

CudaRealtimeRunner::~CudaRealtimeRunner() { stop(); }

bool CudaRealtimeRunner::load_model(const std::string& model_pt_path,
                                    bool use_cuda_graph) {
  if (model_pt_path.empty()) {
    model_name_ = "dry-run";
    is_a2a_.store(false, std::memory_order_relaxed);
    std::cout << "[CudaRealtimeRunner] No .pt model supplied; running in "
                 "WASAPI/MIDI dry-run mode.\n";
    return true;
  }
#ifdef MAGENTART_WITH_LIBTORCH
  try {
    impl_->device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
    impl_->module = torch::jit::load(model_pt_path, impl_->device);
    impl_->module.eval();
    impl_->snapshot_initial_buffers();
    impl_->model_loaded = true;
    model_name_ = model_pt_path;

    // Auto-detect MRT3 A2A TorchScript model by presence of encoder state buffer.
    impl_->is_a2a = false;
    for (const auto& item : impl_->module.named_buffers()) {
      if (item.name == "state_enc_stft_buf") {
        impl_->is_a2a = true;
        break;
      }
    }
    is_a2a_.store(impl_->is_a2a, std::memory_order_relaxed);
    impl_->cond_channels = impl_->is_a2a ? kMrt3CondChannels : kMrt2CondChannels;

    auto dev_opts_f32 = torch::TensorOptions().device(impl_->device).dtype(torch::kFloat32);
    auto dev_opts_i32 = torch::TensorOptions().device(impl_->device).dtype(torch::kInt32);
    auto pin_opts_i32 = torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32).pinned_memory(impl_->device.is_cuda());
    auto pin_opts_f32 = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32).pinned_memory(impl_->device.is_cuda());

    if (impl_->is_a2a) {
      impl_->audio_in_cpu = torch::zeros({1, static_cast<int64_t>(kFrameSamples), 2}, pin_opts_f32);
      impl_->audio_in_buf = torch::zeros({1, static_cast<int64_t>(kFrameSamples), 2}, dev_opts_f32);
    }
    impl_->cond_cpu = torch::zeros({1, 1, static_cast<int64_t>(impl_->cond_channels)}, pin_opts_i32);
    impl_->cond_buf = torch::zeros({1, 1, static_cast<int64_t>(impl_->cond_channels)}, dev_opts_i32);
    impl_->temp_buf = torch::full({1}, 1.1f, dev_opts_f32);
    impl_->topk_buf = torch::full({1}, 50, dev_opts_i32);
    impl_->gumbel_buf = torch::zeros({12, 1, 1, 1024}, dev_opts_f32);
    impl_->audio_out = torch::zeros({1, static_cast<int64_t>(kFrameSamples), 2}, dev_opts_f32);
    impl_->audio_cpu = torch::zeros({1, static_cast<int64_t>(kFrameSamples), 2}, pin_opts_f32);

    if (use_cuda_graph && impl_->device.is_cuda()) {
      torch::NoGradGuard no_grad;
      auto capture_stream = c10::cuda::getStreamFromPool();
      c10::cuda::CUDAStreamGuard guard(capture_stream);
      // Warmup
      for (int i = 0; i < 3; ++i) {
        auto out = impl_->forward_once();
        impl_->audio_out.copy_(out);
      }
      cudaStreamSynchronize(capture_stream.stream());
      impl_->reset_buffers();

      impl_->graph = std::make_unique<at::cuda::CUDAGraph>();
      impl_->graph->capture_begin();
      auto out = impl_->forward_once();
      impl_->audio_out.copy_(out);
      impl_->graph->capture_end();
      cudaStreamSynchronize(capture_stream.stream());
      impl_->reset_buffers();
      impl_->graph_captured = true;
      std::cout << "[CudaRealtimeRunner] Captured C++ CUDA Graph ("
                << (impl_->is_a2a ? "MRT3 A2A" : "MRT2") << ") for "
                << model_pt_path << "\n";
    } else {
      std::cout << "[CudaRealtimeRunner] Loaded TorchScript model (eager): "
                << model_pt_path << "\n";
    }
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
    ring_l_.drain();
    ring_r_.drain();
  }
}

void CudaRealtimeRunner::reset_model() {
  reset_requested_.store(true, std::memory_order_relaxed);
  ring_l_.drain();
  ring_r_.drain();
}

void CudaRealtimeRunner::set_musiccoca_tokens(const std::array<int, 12>& tokens) {
  std::lock_guard<std::mutex> lock(mc_mutex_);
  musiccoca_tokens_ = tokens;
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

void CudaRealtimeRunner::build_conditioning(int32_t* out_144, bool& any_note,
                                            int& active_pitch) {
  // Layout matches MRT2 (144 channels):
  //   [0..11]    MusicCoCa (12 tokens, offset=7; tail 6 masked -> -1 + 7 = 6)
  //   [12..139]  PianoRoll with onsets (128 tokens, offset=7)
  //   [140]      Drum pianoroll (1 token, offset=7; drumless -> 0+7=7 else -1+7=6)
  //   [141..142] CFG MusicCoCa & Notes (2 tokens, offset=6, step=0.2, min=-1.0, max_bin=40)
  //   [143]      CFG Drums (1 token, offset=6, step=1.0, min=-1.0, max_bin=8)
  std::array<int, 12> mc;
  {
    std::lock_guard<std::mutex> lock(mc_mutex_);
    mc = musiccoca_tokens_;
  }
  for (int i = 0; i < 12; ++i) out_144[i] = mc[i] + 7;

  any_note = false;
  active_pitch = 60;
  int pr[128];
  std::fill_n(pr, 128, -1);

  std::vector<int> active;
  magentart::core::NoteState observed[128];
  for (int p = 0; p < 128; ++p) {
    observed[p] = midi_tracker_.evaluateAndUpdate(p);
    if (observed[p] != magentart::core::NOTE_IDLE) {
      any_note = true;
      active_pitch = p;
      active.push_back(p);
    }
  }
  const int unmask = unmask_width_.load(std::memory_order_relaxed);
  if (unmask > 0 && !active.empty()) {
    for (int p : active) {
      for (int q = std::max(0, p - unmask); q <= std::min(127, p + unmask); ++q) {
        pr[q] = 0;
      }
    }
  }
  const bool onset = onset_mode_.load(std::memory_order_relaxed);
  for (int p : active) {
    if (onset) {
      pr[p] = (observed[p] == magentart::core::NOTE_ONSET ||
               observed[p] == magentart::core::NOTE_ONSET_RELEASED) ? 2 : 1;
    } else {
      pr[p] = 3;
    }
  }
  for (int p = 0; p < 128; ++p) out_144[12 + p] = pr[p] + 7;

  out_144[140] = (drumless_.load(std::memory_order_relaxed) ? 0 : -1) + 7;
  out_144[141] = discretize_cfg(cfg_musiccoca_.load(std::memory_order_relaxed), 0.2f, 40, -1.0f) + 6;
  out_144[142] = discretize_cfg(cfg_notes_.load(std::memory_order_relaxed), 0.2f, 40, -1.0f) + 6;
  out_144[143] = discretize_cfg(cfg_drums_.load(std::memory_order_relaxed), 1.0f, 8, -1.0f) + 6;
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
                         : 0.5f * std::pow(10.0f, volume_db_.load(std::memory_order_relaxed) / 20.0f);

  std::size_t done = 0;
  while (done < num_frames) {
    const std::size_t chunk = std::min<std::size_t>(num_frames - done, 2048);
    const bool ok_l = ring_l_.read(tmp_l, chunk);
    const bool ok_r = ring_r_.read(tmp_r, chunk);
    if (!ok_l || !ok_r) {
      dropped_frames_.fetch_add(1, std::memory_order_relaxed);
    }
    for (std::size_t i = 0; i < chunk; ++i) {
      out_interleaved[(done + i) * 2 + 0] = std::clamp(tmp_l[i] * gain, -1.0f, 1.0f);
      out_interleaved[(done + i) * 2 + 1] = std::clamp(tmp_r[i] * gain, -1.0f, 1.0f);
    }
    done += chunk;
  }
}

void CudaRealtimeRunner::write_input_audio_interleaved(
    const float* in_interleaved, std::size_t num_frames) {
  float tmp_l[512];
  float tmp_r[512];
  std::size_t done = 0;
  while (done < num_frames) {
    const std::size_t chunk = std::min<std::size_t>(512, num_frames - done);
    for (std::size_t i = 0; i < chunk; ++i) {
      tmp_l[i] = in_interleaved[(done + i) * 2 + 0];
      tmp_r[i] = in_interleaved[(done + i) * 2 + 1];
    }
    in_ring_l_.write(tmp_l, chunk);
    in_ring_r_.write(tmp_r, chunk);
    done += chunk;
  }
}

void CudaRealtimeRunner::build_mrt3_conditioning(int32_t* out_24) {
  // Layout matches mrt3_base input_configs:
  // [0..11]  MUSICCOCA (12 channels, last 4 masked to -1, offset = 7)
  // [12..19] INPUT_SPECTROSTREAM (8 channels, overwritten on GPU inside model)
  // [20]     ROLE (1 channel, offset = 7)
  // [21]     CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4 (min=-1, step=0.2, max_bin=25, offset=7)
  // [22]     CFG_CONDITIONING_A2A_AUDIO_0TO2      (min=0,  step=0.2, max_bin=10, offset=7)
  // [23]     CFG_CONDITIONING_A2A_ROLE_M1TO4      (min=-1, step=0.2, max_bin=25, offset=7)
  constexpr int32_t kTokOffset = 7;
  std::array<int, 12> mc{};
  {
    std::lock_guard<std::mutex> lk(mc_mutex_);
    mc = musiccoca_tokens_;
  }
  for (int i = 0; i < 8; ++i) out_24[i] = mc[i] + kTokOffset;
  for (int i = 8; i < 12; ++i) out_24[i] = -1 + kTokOffset;
  for (int i = 12; i < 20; ++i) out_24[i] = kTokOffset;
  out_24[20] = role_index_.load(std::memory_order_relaxed) + kTokOffset;
  out_24[21] = discretize_cfg(cfg_musiccoca_.load(std::memory_order_relaxed), 0.2f, 25, -1.0f) + 6;
  out_24[22] = discretize_cfg(cfg_audio_.load(std::memory_order_relaxed), 0.1f, 20, 0.0f) + 6;
  out_24[23] = discretize_cfg(cfg_role_.load(std::memory_order_relaxed), 0.2f, 25, -1.0f) + 6;
}

namespace {
std::string resolve_export_pt(const std::string& model_name) {
  const bool is_base = (model_name == "mrt2_base" || model_name == "mrt3_base");
  std::filesystem::path p1 = std::filesystem::path("exports") / (model_name + (is_base ? "_w4a32_q8.pt" : "_w4a32.pt"));
  if (std::filesystem::exists(p1)) return p1.string();
  std::filesystem::path p2 = std::filesystem::path("exports") / (model_name + ".pt");
  if (std::filesystem::exists(p2)) return p2.string();
  if (std::filesystem::exists(model_name)) return model_name;
  return "";
}
}  // namespace

void CudaRealtimeRunner::download_model_async(const std::string& model_name) {
  std::thread([this, model_name]() {
    std::string py = std::filesystem::exists(".venv/Scripts/python.exe")
                         ? ".venv\\Scripts\\python.exe"
                         : "python";
    std::string cmd = py + " -m magenta_rt.torch.download " + model_name + " --export";
    std::cout << "[Download] Starting: " << cmd << "\n";
    int rc = std::system(cmd.c_str());
    std::cout << "[Download] Finished (" << model_name << ") rc=" << rc << "\n";
    if (rc == 0) {
      select_model_async(model_name);
    }
  }).detach();
}

void CudaRealtimeRunner::select_model_async(const std::string& model_name) {
  std::thread([this, model_name]() {
    std::string pt = resolve_export_pt(model_name);
    if (pt.empty()) {
      std::cerr << "[SelectModel] No exported .pt found in exports/ for " << model_name << "\n";
      return;
    }
    const bool was_playing = is_playing();
    const bool was_running = running_.load(std::memory_order_relaxed);
    stop();
    std::cout << "[SelectModel] Loading " << pt << "...\n";
    if (load_model(pt, /*use_cuda_graph=*/true)) {
      model_name_ = model_name;
      ring_l_.drain();
      ring_r_.drain();
      std::cout << "[SelectModel] Switched active model to " << model_name << "\n";
    }
    if (was_running) start();
    set_playing(was_playing);
  }).detach();
}

void CudaRealtimeRunner::benchmark(int steps) {
  std::vector<float> buf_l(kFrameSamples), buf_r(kFrameSamples);
  std::vector<float> in_l(kFrameSamples, 0.0f), in_r(kFrameSamples, 0.0f);
  int32_t cond[kMrt2CondChannels];
  bool any_note = false;
  int pitch = 60;
  if (is_a2a()) {
    build_mrt3_conditioning(cond);
  } else {
    build_conditioning(cond, any_note, pitch);
  }

  std::vector<double> times;
  times.reserve(steps);
  for (int i = 0; i < steps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
#ifdef MAGENTART_WITH_LIBTORCH
    if (impl_->model_loaded) {
      impl_->run_step(cond, in_l.data(), in_r.data(),
                      temperature_.load(), top_k_.load(), buf_l.data(), buf_r.data());
    }
#endif
    const auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(times.begin(), times.end());
  double sum = 0.0;
  for (double t : times) sum += t;
  const double mean = sum / times.size();
  const double p50 = times[times.size() / 2];
  const double p95 = times[static_cast<std::size_t>(times.size() * 0.95)];
  const double p99 = times[static_cast<std::size_t>(times.size() * 0.99)];
  std::cout << std::fixed << std::setprecision(2)
            << "C++ LibTorch Benchmark (" << (is_a2a() ? "MRT3 A2A" : "MRT2")
            << ", " << steps << " frames):\n"
            << "  Mean: " << mean << " ms (RTF = " << (mean / 40.0) << "x)\n"
            << "  P50:  " << p50 << " ms | P95: " << p95 << " ms | P99: " << p99 << " ms\n"
            << "  Status: " << (p95 < 40.0 ? "REAL-TIME OK (< 40.0 ms)" : "BELOW REAL-TIME") << "\n";
}

RunnerMetrics CudaRealtimeRunner::get_metrics() const {
  RunnerMetrics m;
  m.frame_ms = frame_ms_.load(std::memory_order_relaxed);
  m.generation_rtf = m.frame_ms / 40.0f;
  m.left_level = left_level_.load(std::memory_order_relaxed);
  m.right_level = right_level_.load(std::memory_order_relaxed);
  m.buffer_avail = ring_l_.available();
  m.buffer_cap = kRingCapacity;
  m.dropped_frames = dropped_frames_.load(std::memory_order_relaxed);
  return m;
}

std::string CudaRealtimeRunner::get_ui_state_json() const {
  const auto m = get_metrics();
  std::ostringstream os;

  // Resolve default Magenta home path for downloadPath
  std::filesystem::path dl_root = "exports";
  if (const char* up = std::getenv("USERPROFILE")) {
    dl_root = std::filesystem::path(up) / "Documents" / "Magenta" / "magenta-rt-v3";
  }
  std::string dl_str = dl_root.generic_string();

  // Escape backslashes in model_name_ for valid JSON
  std::string safe_model;
  for (char c : model_name_) {
    if (c == '\\') safe_model += '/';
    else if (c != '"') safe_model += c;
  }

  // Scan exports/ for locally available models
  std::vector<std::string> local_models;
  for (const char* cand : {"mrt2_small", "mrt2_base", "mrt3_base"}) {
    if (!resolve_export_pt(cand).empty()) {
      local_models.emplace_back(cand);
    }
  }
  if (std::find(local_models.begin(), local_models.end(), safe_model) == local_models.end() &&
      safe_model != "dry-run") {
    local_models.push_back(safe_model);
  }

  os << std::fixed << std::setprecision(3)
     << "{\"isPlaying\":" << (is_playing() ? "true" : "false")
     << ",\"modelName\":\"" << safe_model << "\""
     << ",\"isA2A\":" << (is_a2a() ? "true" : "false")
     << ",\"localModels\":[";
  for (std::size_t i = 0; i < local_models.size(); ++i) {
    if (i > 0) os << ",";
    os << "\"" << local_models[i] << "\"";
  }
  os << "],\"remoteModels\":[\"mrt2_small\",\"mrt2_base\",\"mrt3_base\"]"
     << ",\"downloadPath\":\"" << dl_str << "\""
     << ",\"activeNotes\":[";
  bool first_note = true;
  for (int p = 0; p < 128; ++p) {
    if (active_notes_[p].load(std::memory_order_relaxed)) {
      if (!first_note) os << ",";
      os << p;
      first_note = false;
    }
  }
  os << "],\"metrics\":{"
     << "\"generationRtf\":" << m.generation_rtf
     << ",\"frameMs\":" << m.frame_ms
     << ",\"leftLevel\":" << m.left_level
     << ",\"rightLevel\":" << m.right_level
     << ",\"bufferAvail\":" << m.buffer_avail
     << ",\"bufferCap\":" << m.buffer_cap
     << ",\"droppedFrames\":" << m.dropped_frames
     << "},\"params\":{"
     << "\"0\":" << temperature_.load(std::memory_order_relaxed)
     << ",\"1\":" << top_k_.load(std::memory_order_relaxed)
     << ",\"3\":" << cfg_musiccoca_.load(std::memory_order_relaxed)
     << ",\"4\":" << cfg_notes_.load(std::memory_order_relaxed)
     << ",\"5\":" << volume_db_.load(std::memory_order_relaxed)
     << ",\"6\":" << (mute_.load(std::memory_order_relaxed) ? "true" : "false")
     << ",\"39\":" << (drumless_.load(std::memory_order_relaxed) ? "true" : "false")
     << ",\"45\":" << (midi_gate_.load(std::memory_order_relaxed) ? "true" : "false")
     << ",\"46\":" << (onset_mode_.load(std::memory_order_relaxed) ? "true" : "false")
     << ",\"48\":" << cfg_drums_.load(std::memory_order_relaxed)
     << "}}";
  return os.str();
}

void CudaRealtimeRunner::handle_ui_message_json(const std::string& json_msg) {
  std::string type;
  if (!extract_json_string(json_msg, "type", type)) return;
  if (type == "togglePlay") {
    double v = 0.0;
    if (extract_json_number(json_msg, "value", v)) {
      set_playing(v >= 0.5);
    } else {
      set_playing(!is_playing());
    }
  } else if (type == "param") {
    double idx = 0.0, val = 0.0;
    if (extract_json_number(json_msg, "index", idx) &&
        extract_json_number(json_msg, "value", val)) {
      set_param(static_cast<int>(std::lround(idx)), static_cast<float>(val));
    }
  } else if (type == "kbdNote") {
    double note = 60.0, on = 0.0;
    if (extract_json_number(json_msg, "note", note) &&
        extract_json_number(json_msg, "on", on)) {
      if (on >= 0.5) note_on(static_cast<int>(std::lround(note)));
      else note_off(static_cast<int>(std::lround(note)));
    }
  } else if (type == "resetModel") {
    reset_model();
  } else if (type == "selectModel") {
    std::string name;
    if (extract_json_string(json_msg, "name", name) && !name.empty()) {
      select_model_async(name);
    }
  } else if (type == "downloadModel") {
    std::string name;
    if (extract_json_string(json_msg, "name", name) && !name.empty()) {
      download_model_async(name);
    }
  } else if (type == "initResources") {
    std::string name = "mrt2_small";
    extract_json_string(json_msg, "modelName", name);
    download_model_async(name);
  } else if (type == "selectDownloadFolder") {
    std::filesystem::path dl_root = std::filesystem::current_path() / "exports";
    if (const char* up = std::getenv("USERPROFILE")) {
      dl_root = std::filesystem::path(up) / "Documents" / "Magenta" / "magenta-rt-v3";
    }
    std::error_code ec;
    std::filesystem::create_directories(dl_root, ec);
#ifdef _WIN32
    std::string cmd = "explorer \"" + dl_root.string() + "\"";
    std::system(cmd.c_str());
#endif
  }
}

void CudaRealtimeRunner::inference_loop() {
  std::vector<float> buf_l(kFrameSamples, 0.0f);
  std::vector<float> buf_r(kFrameSamples, 0.0f);
  std::vector<float> in_l(kFrameSamples, 0.0f);
  std::vector<float> in_r(kFrameSamples, 0.0f);
  int32_t cond[kMrt2CondChannels];
  const std::size_t target_fill = kFrameSamples * 3;

  while (running_.load(std::memory_order_relaxed)) {
    if (reset_requested_.exchange(false, std::memory_order_relaxed)) {
#ifdef MAGENTART_WITH_LIBTORCH
      if (impl_->model_loaded) impl_->reset_buffers();
#endif
    }

    if (!playing_.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      continue;
    }

    const bool a2a = is_a2a();
    if (a2a) {
      if (in_ring_l_.available() < kFrameSamples) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      in_ring_l_.read(in_l.data(), kFrameSamples);
      in_ring_r_.read(in_r.data(), kFrameSamples);
    } else if (ring_l_.available() >= target_fill || ring_l_.free_space() < kFrameSamples) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    bool any_note = false;
    int active_pitch = 60;
    if (a2a) {
      build_mrt3_conditioning(cond);
    } else {
      build_conditioning(cond, any_note, active_pitch);
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (impl_->model_loaded) {
#ifdef MAGENTART_WITH_LIBTORCH
      impl_->run_step(cond, a2a ? in_l.data() : nullptr, a2a ? in_r.data() : nullptr,
                      temperature_.load(std::memory_order_relaxed),
                      top_k_.load(std::memory_order_relaxed),
                      buf_l.data(), buf_r.data());
#endif
    } else {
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
