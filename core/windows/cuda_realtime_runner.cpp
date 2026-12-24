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

// LibTorch comes first: windows.h (through our own headers) defines macros that
// clash with it.
#ifdef MAGENTART_WITH_LIBTORCH
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/script.h>
#include <torch/torch.h>
#endif

#include "cuda_realtime_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
// After windows.h:
#include <mmsystem.h>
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

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

/// Tiny JSON field extractors for the flat MRT2Message payloads. Nested prompt
/// lists are never parsed here; they go to the Python encoder as they are.
bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
  const std::string needle = "\"" + key + "\"";
  auto pos = json.find(needle);
  if (pos == std::string::npos) return false;
  pos = json.find(':', pos + needle.size());
  if (pos == std::string::npos) return false;
  pos = json.find_first_not_of(" \t", pos + 1);
  if (pos == std::string::npos || json[pos] != '"') return false;
  std::string value;
  for (++pos; pos < json.size(); ++pos) {
    const char c = json[pos];
    if (c == '"') {
      out = value;
      return true;
    }
    if (c != '\\') {
      value += c;
      continue;
    }
    if (++pos >= json.size()) return false;
    switch (json[pos]) {
      case 'n': value += '\n'; break;
      case 't': value += '\t'; break;
      case 'r': value += '\r'; break;
      case 'b': value += '\b'; break;
      case 'f': value += '\f'; break;
      case 'u': {
        if (pos + 4 >= json.size()) return false;
        append_utf8(value, static_cast<uint32_t>(
                               std::strtoul(json.substr(pos + 1, 4).c_str(), nullptr, 16)));
        pos += 4;
        break;
      }
      default: value += json[pos]; break;
    }
  }
  return false;
}

std::string json_quote(const std::string& s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += c;
    }
  }
  return out + "\"";
}

std::string json_list(const std::vector<std::string>& items) {
  std::string out = "[";
  for (const auto& item : items) out += (out.size() > 1 ? "," : "") + json_quote(item);
  return out + "]";
}

const char* json_bool(bool v) { return v ? "true" : "false"; }

/// Buffered frames below which the next model frame is generated, per
/// `buffersize` setting. Same steps as the Mac app: ~43 / 85 / 171 ms.
constexpr std::size_t kBufferTargets[] = {2048, 4096, 8192};
constexpr int kNumBufferTargets = 3;

std::filesystem::path magenta_home() {
  if (const char* home = std::getenv("MAGENTA_RT_HOME")) return home;
  if (const char* profile = std::getenv("USERPROFILE")) {
    return std::filesystem::path(profile) / "Documents" / "Magenta" / "magenta-rt-v3";
  }
  return "exports";
}

/// Windows timers tick every 15.6 ms by default, far too coarse for the 1 ms
/// waits below. Also puts the calling thread ahead of UI and background work.
class RealtimeThreadScope {
 public:
#ifdef _WIN32
  RealtimeThreadScope() {
    timeBeginPeriod(1);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  }
  ~RealtimeThreadScope() { timeEndPeriod(1); }
#else
  RealtimeThreadScope() {}
#endif
  RealtimeThreadScope(const RealtimeThreadScope&) = delete;
  RealtimeThreadScope& operator=(const RealtimeThreadScope&) = delete;
};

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
  float last_temp = 1.1f;  // current contents of temp_buf / topk_buf
  int last_topk = 50;
  std::unique_ptr<at::cuda::CUDAGraph> graph;  // null when running eagerly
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

  /// ``in`` (A2A only) and ``out`` are interleaved stereo, kFrameSamples frames.
  void run_step(const int32_t* cond, const float* in, float temp, int topk, float* out) {
    torch::NoGradGuard no_grad;
    if (is_a2a) {
      std::memcpy(audio_in_cpu.data_ptr<float>(), in, kFrameSamples * 2 * sizeof(float));
      audio_in_buf.copy_(audio_in_cpu, /*non_blocking=*/true);
    }
    std::memcpy(cond_cpu.data_ptr<int32_t>(), cond, cond_channels * sizeof(int32_t));
    cond_buf.copy_(cond_cpu, /*non_blocking=*/true);
    if (temp != last_temp || topk != last_topk) {
      temp_buf.fill_(temp);
      topk_buf.fill_(topk);
      last_temp = temp;
      last_topk = topk;
    }

    // In-place Gumbel(0, 1) noise on GPU
    gumbel_buf.uniform_(1e-6f, 1.0f - 1e-6f);
    gumbel_buf.log_().neg_().log_().neg_();

    if (graph) {
      graph->replay();
    } else {
      audio_out.copy_(forward_once());
    }

    // The blocking copy waits for the frame, so the staging buffers are free again.
    audio_cpu.copy_(audio_out, /*non_blocking=*/false);
    std::memcpy(out, audio_cpu.data_ptr<float>(), kFrameSamples * 2 * sizeof(float));
  }
#else
  bool model_loaded = false;
  bool is_a2a = false;
#endif
  double test_phase = 0.0;
};

std::vector<std::string> CudaRealtimeRunner::default_python_command() {
#ifdef _WIN32
  const std::filesystem::path venv = ".venv/Scripts/python.exe";
#else
  const std::filesystem::path venv = ".venv/bin/python";
#endif
  if (std::filesystem::exists(venv)) {
    const auto path = std::filesystem::absolute(venv).make_preferred().u8string();
    return {std::string(path.begin(), path.end())};
  }
  return {"python"};
}

namespace {
std::vector<std::string> with_args(std::vector<std::string> command,
                                   const std::vector<std::string>& args) {
  command.insert(command.end(), args.begin(), args.end());
  return command;
}
}  // namespace

CudaRealtimeRunner::CudaRealtimeRunner(std::vector<std::string> python_command)
    : impl_(std::make_unique<Impl>()),
      python_command_(std::move(python_command)),
      prompt_encoder_(with_args(python_command_, {"-m", "magenta_rt.torch.prompt_server"}),
                      [this](const PromptEncoder::Tokens& t) { set_musiccoca_tokens(t); }) {}

CudaRealtimeRunner::~CudaRealtimeRunner() {
  {
    std::lock_guard<std::mutex> lock(job_mutex_);
    shutting_down_ = true;
    download_process_.kill();
  }
  if (job_thread_.joinable()) job_thread_.join();
  stop();
}

std::string CudaRealtimeRunner::model_name() const {
  std::lock_guard<std::mutex> lock(ui_mutex_);
  return model_name_;
}

void CudaRealtimeRunner::set_model_name(const std::string& name) {
  std::lock_guard<std::mutex> lock(ui_mutex_);
  model_name_ = name;
}

bool CudaRealtimeRunner::load_model(const std::string& model_pt_path,
                                    bool use_cuda_graph) {
  if (model_pt_path.empty()) {
    impl_ = std::make_unique<Impl>();
    set_model_name("dry-run");
    is_a2a_.store(false, std::memory_order_relaxed);
    std::cout << "[CudaRealtimeRunner] No .pt model supplied; running in "
                 "WASAPI/MIDI dry-run mode.\n";
    return true;
  }
#ifdef MAGENTART_WITH_LIBTORCH
  try {
    // Built on the side, so that a failure leaves the current model untouched.
    auto next = std::make_unique<Impl>();
    next->device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
    next->module = torch::jit::load(model_pt_path, next->device);
    next->module.eval();
    next->snapshot_initial_buffers();
    next->model_loaded = true;

    // Auto-detect MRT3 A2A TorchScript model by presence of encoder state buffer.
    next->is_a2a = next->initial_state_buffers.count("state_enc_stft_buf") > 0;
    next->cond_channels = next->is_a2a ? kMrt3CondChannels : kMrt2CondChannels;

    const bool cuda = next->device.is_cuda();
    const auto gpu = torch::TensorOptions().device(next->device);
    const auto pinned = torch::TensorOptions().device(torch::kCPU).pinned_memory(cuda);
    const auto frames = static_cast<int64_t>(kFrameSamples);
    const auto channels = static_cast<int64_t>(next->cond_channels);
    if (next->is_a2a) {
      next->audio_in_cpu = torch::zeros({1, frames, 2}, pinned.dtype(torch::kFloat32));
      next->audio_in_buf = torch::zeros({1, frames, 2}, gpu.dtype(torch::kFloat32));
    }
    next->cond_cpu = torch::zeros({1, 1, channels}, pinned.dtype(torch::kInt32));
    next->cond_buf = torch::zeros({1, 1, channels}, gpu.dtype(torch::kInt32));
    next->temp_buf = torch::full({1}, next->last_temp, gpu.dtype(torch::kFloat32));
    next->topk_buf = torch::full({1}, next->last_topk, gpu.dtype(torch::kInt32));
    next->gumbel_buf = torch::zeros({12, 1, 1, 1024}, gpu.dtype(torch::kFloat32));
    next->audio_out = torch::zeros({1, frames, 2}, gpu.dtype(torch::kFloat32));
    next->audio_cpu = torch::zeros({1, frames, 2}, pinned.dtype(torch::kFloat32));

    if (use_cuda_graph && cuda) {
      torch::NoGradGuard no_grad;
      auto capture_stream = c10::cuda::getStreamFromPool();
      c10::cuda::CUDAStreamGuard guard(capture_stream);
      for (int i = 0; i < 3; ++i) next->audio_out.copy_(next->forward_once());  // warmup
      capture_stream.synchronize();
      next->reset_buffers();

      auto graph = std::make_unique<at::cuda::CUDAGraph>();
      graph->capture_begin();
      next->audio_out.copy_(next->forward_once());
      graph->capture_end();
      capture_stream.synchronize();
      next->reset_buffers();
      capture_stream.synchronize();
      next->graph = std::move(graph);
    }
    std::cout << "[CudaRealtimeRunner] Loaded " << (next->is_a2a ? "MRT3 A2A" : "MRT2")
              << " model " << model_pt_path
              << (next->graph ? " (CUDA Graph captured)\n" : " (eager)\n");
    is_a2a_.store(next->is_a2a, std::memory_order_relaxed);
    impl_ = std::move(next);
    set_model_name(std::filesystem::path(model_pt_path).stem().string());
    return true;
  } catch (const std::exception& e) {  // c10::Error, or a kernel's argument check
    std::cerr << "[CudaRealtimeRunner] Failed to load model: " << e.what() << "\n";
    return false;
  }
#else
  (void)use_cuda_graph;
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
  set_playing(false);
  running_.store(false, std::memory_order_relaxed);
  if (inference_thread_.joinable()) inference_thread_.join();
}

void CudaRealtimeRunner::set_playing(bool playing) {
  if (playing_.exchange(playing) == playing) return;
  primed_.store(false);
  flush_epoch_.fetch_add(1);
  out_ring_.discard();
}

void CudaRealtimeRunner::reset_model() { reset_requested_.store(true); }

std::array<int, 12> CudaRealtimeRunner::musiccoca_tokens() const {
  std::lock_guard<std::mutex> lock(mc_mutex_);
  return musiccoca_tokens_;
}

std::size_t CudaRealtimeRunner::target_fill() const {
  return kBufferTargets[buffer_size_idx_.load(std::memory_order_relaxed)];
}

std::size_t CudaRealtimeRunner::prime_level() const {
  if (!is_a2a()) return target_fill();
  // Output arrives in step with the live input, one frame per 40 ms, so the level
  // reached before playback starts is the whole cushion against jitter.
  return kFrameSamples * (1 + buffer_size_idx_.load(std::memory_order_relaxed));
}

void CudaRealtimeRunner::set_musiccoca_tokens(const std::array<int, 12>& tokens) {
  std::lock_guard<std::mutex> lock(mc_mutex_);
  musiccoca_tokens_ = tokens;
}

void CudaRealtimeRunner::set_param(int index, float value) {
  if (!std::isfinite(value)) return;
  switch (index) {
    case 0: temperature_.store(value, std::memory_order_relaxed); break;
    case 1: top_k_.store(std::max(1, static_cast<int>(std::lround(value))), std::memory_order_relaxed); break;
    case 3: cfg_musiccoca_.store(value, std::memory_order_relaxed); break;
    case 4: cfg_notes_.store(value, std::memory_order_relaxed); break;
    case 5: volume_db_.store(value, std::memory_order_relaxed); break;
    case 6: mute_.store(value >= 0.5f, std::memory_order_relaxed); break;
    case 7: unmask_width_.store(static_cast<int>(std::lround(value)), std::memory_order_relaxed); break;
    case 8: buffer_size_idx_.store(std::clamp(static_cast<int>(std::lround(value)), 0, kNumBufferTargets - 1), std::memory_order_relaxed); break;
    case 32: bypass_.store(value >= 0.5f, std::memory_order_relaxed); break;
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
  //   [0..11]    MusicCoCa (12 tokens, offset=7)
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
  const bool playing = playing_.load(std::memory_order_relaxed);
  // Start only once the buffer is full, otherwise playback opens with dropouts.
  if (playing && !primed_.load(std::memory_order_relaxed) &&
      out_ring_.available() >= prime_level()) {
    primed_.store(true, std::memory_order_relaxed);
  }
  if (!playing || !primed_.load(std::memory_order_relaxed)) {
    std::fill_n(out_interleaved, num_frames * 2, 0.0f);
    out_ring_.trim(StereoRing::kCapacity);  // frees space held by discarded audio
    output_gain_ = 0.0f;
    return;
  }

  if (out_ring_.read(out_interleaved, num_frames) < num_frames) {
    dropped_frames_.fetch_add(1, std::memory_order_relaxed);
  }

  bool gate_open = true;
  if (midi_gate_.load(std::memory_order_relaxed) && !is_a2a()) {
    gate_open = std::any_of(active_notes_.begin(), active_notes_.end(),
                            [](const auto& n) { return n.load(std::memory_order_relaxed); });
  }
  const bool silent = !gate_open || mute_.load(std::memory_order_relaxed) ||
                      bypass_.load(std::memory_order_relaxed);
  const float target =
      silent ? 0.0f : 0.5f * std::pow(10.0f, volume_db_.load(std::memory_order_relaxed) / 20.0f);
  // One-pole glide with a 10 ms time constant: a gain step is an audible click.
  static const float kGlide = 1.0f - std::exp(-1.0f / (0.01f * static_cast<float>(kSampleRate)));
  for (std::size_t i = 0; i < num_frames; ++i) {
    output_gain_ += kGlide * (target - output_gain_);
    for (int c = 0; c < 2; ++c) {
      float& sample = out_interleaved[i * 2 + c];
      sample = std::clamp(sample * output_gain_, -1.0f, 1.0f);
    }
  }
}

void CudaRealtimeRunner::write_input_audio_interleaved(
    const float* in_interleaved, std::size_t num_frames) {
  if (!playing_.load(std::memory_order_relaxed)) return;
  in_ring_.write(in_interleaved, num_frames);
}

void CudaRealtimeRunner::build_mrt3_conditioning(int32_t* out_24) {
  // Layout matches mrt3_base input_configs:
  // [0..11]  MUSICCOCA (12 channels, offset = 7; only the 6 coarsest levels steer
  //          MRT3, the rest are masked to -1, as in magenta_rt/mlx/system.py)
  // [12..19] INPUT_SPECTROSTREAM (8 channels, overwritten on GPU inside model)
  // [20]     ROLE (1 channel, offset = 7)
  // [21]     CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4 (min=-1, step=0.2, max_bin=25, offset=6)
  // [22]     CFG_CONDITIONING_A2A_AUDIO_0TO2      (min=0,  step=0.1, max_bin=20, offset=6)
  // [23]     CFG_CONDITIONING_A2A_ROLE_M1TO4      (min=-1, step=0.2, max_bin=25, offset=6)
  constexpr int32_t kTokOffset = 7;
  std::array<int, 12> mc{};
  {
    std::lock_guard<std::mutex> lk(mc_mutex_);
    mc = musiccoca_tokens_;
  }
  for (int i = 0; i < 6; ++i) out_24[i] = mc[i] + kTokOffset;
  for (int i = 6; i < 12; ++i) out_24[i] = -1 + kTokOffset;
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

bool CudaRealtimeRunner::start_job(std::function<void()> job) {
  std::lock_guard<std::mutex> lock(job_mutex_);
  if (shutting_down_ || job_running_) return false;
  if (job_thread_.joinable()) job_thread_.join();  // finished: job_running_ is false
  job_running_ = true;
  job_thread_ = std::thread([this, job = std::move(job)]() {
    job();
    std::lock_guard<std::mutex> done(job_mutex_);
    job_running_ = false;
  });
  return true;
}

void CudaRealtimeRunner::set_download_progress(const char* status, double percent,
                                               const std::string& text,
                                               const std::string& model) {
  std::ostringstream os;
  os << "{\"status\":\"" << status << "\",\"percent\":" << percent
     << ",\"text\":" << json_quote(text) << ",\"modelName\":" << json_quote(model) << "}";
  std::lock_guard<std::mutex> lock(ui_mutex_);
  download_progress_json_ = os.str();
}

void CudaRealtimeRunner::download_model_async(const std::string& model_name) {
  const bool started = start_job([this, model_name]() {
    set_download_progress("downloading", 0.0, "Starting download...", model_name);
    {
      std::lock_guard<std::mutex> lock(job_mutex_);
      if (shutting_down_) return;
      if (!download_process_.start(with_args(
              python_command_, {"-m", "magenta_rt.torch.download", model_name, "--export"}))) {
        set_download_progress("error", 0.0, "Could not start Python", model_name);
        return;
      }
    }
    std::string line, last;
    double percent = 0.0;
    while (download_process_.read_line(line)) {
      std::cout << "[Download] " << line << "\n";
      if (line.empty()) continue;
      last = line;
      int value = 0;
      if (std::sscanf(line.c_str(), "[%d%%]", &value) == 1) percent = value / 100.0;
      set_download_progress("downloading", percent, line, model_name);
    }
    if (download_process_.wait() != 0) {
      set_download_progress("error", percent, "Download failed: " + last, model_name);
      return;
    }
    set_download_progress("success", 1.0, "Downloaded " + model_name, model_name);
    switch_model(model_name);
  });
  if (!started) std::cerr << "[Download] Busy; ignoring " << model_name << "\n";
}

void CudaRealtimeRunner::select_model_async(const std::string& model_name) {
  if (!start_job([this, model_name]() { switch_model(model_name); })) {
    std::cerr << "[SelectModel] Busy; ignoring " << model_name << "\n";
  }
}

void CudaRealtimeRunner::switch_model(const std::string& name) {
  const std::string pt = resolve_export_pt(name);
  if (pt.empty()) {
    std::cerr << "[SelectModel] No exported .pt found in exports/ for " << name << "\n";
    return;
  }
  const bool was_playing = is_playing();
  const bool was_running = running_.load(std::memory_order_relaxed);
  stop();
  if (load_model(pt, /*use_cuda_graph=*/true)) set_model_name(name);
  {
    std::lock_guard<std::mutex> lock(job_mutex_);
    if (shutting_down_) return;
  }
  if (was_running) start();
  set_playing(was_playing);
}

void CudaRealtimeRunner::benchmark(int steps) {
  if (steps <= 0) return;
  const RealtimeThreadScope realtime;
  std::vector<float> in(kFrameSamples * 2, 0.0f), out(kFrameSamples * 2);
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
      impl_->run_step(cond, in.data(), temperature_.load(), top_k_.load(), out.data());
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
  m.buffer_avail = out_ring_.available();
  m.buffer_cap = prime_level() + kFrameSamples;
  m.dropped_frames = dropped_frames_.load(std::memory_order_relaxed);
  return m;
}

std::vector<std::string> CudaRealtimeRunner::local_models() {
  // Called 20 times a second by the UI; the disk is only checked every 2 s.
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(ui_mutex_);
  if (local_models_.empty() || now - local_models_time_ > std::chrono::seconds(2)) {
    local_models_time_ = now;
    local_models_.clear();
    for (const char* name : {"mrt2_small", "mrt2_base", "mrt3_base"}) {
      if (!resolve_export_pt(name).empty()) local_models_.emplace_back(name);
    }
  }
  auto models = local_models_;
  if (std::find(models.begin(), models.end(), model_name_) == models.end()) {
    models.push_back(model_name_);
  }
  return models;
}

std::string CudaRealtimeRunner::telemetry_json() {
  const auto m = get_metrics();
  const int encoding = prompt_encoder_.busy() ? 1 : 0;
  std::string progress, name;
  {
    std::lock_guard<std::mutex> lock(ui_mutex_);
    progress = download_progress_json_;
    name = model_name_;
  }
  std::ostringstream os;
  os << "\"isPlaying\":" << json_bool(is_playing())
     << ",\"modelName\":" << json_quote(name)
     << ",\"isA2A\":" << json_bool(is_a2a())
     << ",\"localModels\":" << json_list(local_models())
     << ",\"downloadProgress\":" << progress
     << ",\"activeNotes\":[";
  bool first = true;
  for (int p = 0; p < 128; ++p) {
    if (!active_notes_[p].load(std::memory_order_relaxed)) continue;
    os << (first ? "" : ",") << p;
    first = false;
  }
  os << "],\"metrics\":{"
     << "\"generationRtf\":" << m.generation_rtf
     << ",\"frameMs\":" << m.frame_ms
     << ",\"leftLevel\":" << m.left_level
     << ",\"rightLevel\":" << m.right_level
     << ",\"bufferAvail\":" << m.buffer_avail
     << ",\"bufferCap\":" << m.buffer_cap
     << ",\"droppedFrames\":" << m.dropped_frames
     << ",\"textEncoderStatus\":" << encoding
     << ",\"textEncoderStatusColors\":[";
  for (int i = 0; i < 6; ++i) os << (i ? "," : "") << encoding;
  os << "]}";
  return os.str();
}

std::string CudaRealtimeRunner::full_state_json() {
  std::ostringstream os;
  os << telemetry_json()
     << ",\"remoteModels\":[\"mrt2_small\",\"mrt2_base\",\"mrt3_base\"]"
     << ",\"downloadPath\":" << json_quote(magenta_home().generic_string())
     << ",\"midiSources\":[";
  {
    std::lock_guard<std::mutex> lock(ui_mutex_);
    for (std::size_t i = 0; i < midi_names_.size(); ++i) {
      os << (i ? "," : "") << "{\"name\":" << json_quote(midi_names_[i])
         << ",\"endpoint\":" << i
         << ",\"connected\":" << json_bool(static_cast<int>(i) == midi_connected_) << "}";
    }
  }
  // Prompts are left out: the UI owns them and sends its own on connect.
  os << "],\"params\":{"
     << "\"temperature\":" << temperature_.load(std::memory_order_relaxed)
     << ",\"topk\":" << top_k_.load(std::memory_order_relaxed)
     << ",\"cfgmusiccoca\":" << cfg_musiccoca_.load(std::memory_order_relaxed)
     << ",\"cfgnotes\":" << cfg_notes_.load(std::memory_order_relaxed)
     << ",\"cfgdrums\":" << cfg_drums_.load(std::memory_order_relaxed)
     << ",\"volume\":" << volume_db_.load(std::memory_order_relaxed)
     << ",\"unmaskwidth\":" << unmask_width_.load(std::memory_order_relaxed)
     << ",\"buffersize\":" << buffer_size_idx_.load(std::memory_order_relaxed)
     << ",\"mute\":" << json_bool(mute_.load(std::memory_order_relaxed))
     << ",\"bypass\":" << json_bool(bypass_.load(std::memory_order_relaxed))
     << ",\"drumless\":" << json_bool(drumless_.load(std::memory_order_relaxed))
     << ",\"midigate\":" << json_bool(midi_gate_.load(std::memory_order_relaxed))
     << ",\"onsetmode\":" << json_bool(onset_mode_.load(std::memory_order_relaxed))
     << "}";
  return os.str();
}

std::string CudaRealtimeRunner::take_ui_script() {
  bool full = false;
  std::vector<std::string> events;
  {
    std::lock_guard<std::mutex> lock(ui_mutex_);
    std::swap(full, full_state_requested_);
    events.swap(ui_events_);
  }
  std::string js = "if(window.updateState){window.updateState({" +
                   (full ? full_state_json() : telemetry_json()) + "});}";
  for (const auto& event : events) {
    js += "if(window.handleNativeEvent){window.handleNativeEvent(" + event + ");}";
  }
  return js;
}

void CudaRealtimeRunner::queue_ui_event(const std::string& name, const std::string& json_value) {
  std::lock_guard<std::mutex> lock(ui_mutex_);
  ui_events_.push_back("{\"name\":" + json_quote(name) + ",\"value\":" + json_value + "}");
}

void CudaRealtimeRunner::set_midi_sources(std::vector<std::string> names, int connected,
                                          std::function<bool(int)> open) {
  std::lock_guard<std::mutex> lock(ui_mutex_);
  midi_names_ = std::move(names);
  midi_connected_ = connected;
  open_midi_ = std::move(open);
}

void CudaRealtimeRunner::handle_ui_message_json(const std::string& json_msg) {
  std::string type;
  if (!extract_json_string(json_msg, "type", type)) return;
  const auto request_full_state = [this]() {
    std::lock_guard<std::mutex> lock(ui_mutex_);
    full_state_requested_ = true;
  };
  double number = 0.0;
  std::string name;
  if (type == "uiReady" || type == "listRemoteModels" || type == "listLocalModels") {
    request_full_state();
  } else if (type == "togglePlay") {
    set_playing(extract_json_number(json_msg, "value", number) ? number >= 0.5 : !is_playing());
  } else if (type == "param") {
    double index = 0.0;
    if (extract_json_number(json_msg, "index", index) &&
        extract_json_number(json_msg, "value", number)) {
      set_param(static_cast<int>(std::lround(index)), static_cast<float>(number));
    }
  } else if (type == "textPrompts") {
    std::function<void()> applied;
    // `seq` follows the prompt list; searching from there skips the prompt texts.
    const auto list_end = json_msg.rfind(']');
    if (list_end != std::string::npos &&
        extract_json_number(json_msg.substr(list_end), "seq", number)) {
      const auto seq = std::to_string(std::llround(number));
      applied = [this, seq]() { queue_ui_event("promptsApplied", seq); };
    }
    prompt_encoder_.submit(json_msg, std::move(applied));
  } else if (type == "kbdNote") {
    double note = 0.0;
    if (extract_json_number(json_msg, "note", note) &&
        extract_json_number(json_msg, "on", number)) {
      if (number >= 0.5) note_on(static_cast<int>(std::lround(note)));
      else note_off(static_cast<int>(std::lround(note)));
    }
  } else if (type == "resetModel" || type == "silentPrefill") {
    reset_model();  // restores the silence-prefilled state baked into the .pt
  } else if (type == "selectModel") {
    if (extract_json_string(json_msg, "name", name) && !name.empty()) select_model_async(name);
  } else if (type == "downloadModel" || type == "initResources") {
    if (!extract_json_string(json_msg, "name", name) &&
        !extract_json_string(json_msg, "modelName", name)) {
      name = "mrt2_small";
    }
    download_model_async(name);
  } else if (type == "selectMidiSource") {
    std::function<bool(int)> open;
    {
      std::lock_guard<std::mutex> lock(ui_mutex_);
      open = open_midi_;
    }
    if (open && extract_json_number(json_msg, "endpoint", number)) {
      const int endpoint = static_cast<int>(std::lround(number));
      const bool ok = open(endpoint);
      std::lock_guard<std::mutex> lock(ui_mutex_);
      midi_connected_ = ok ? endpoint : -1;
      full_state_requested_ = true;
    }
  } else if (type == "selectDownloadFolder") {
    std::error_code ec;
    std::filesystem::create_directories(magenta_home(), ec);
#ifdef _WIN32
    ShellExecuteW(nullptr, L"open", magenta_home().wstring().c_str(), nullptr, nullptr,
                  SW_SHOWNORMAL);
#endif
  }
}

void CudaRealtimeRunner::inference_loop() {
  const RealtimeThreadScope realtime;
  const auto pause = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
  std::vector<float> in(kFrameSamples * 2, 0.0f);
  std::vector<float> out(kFrameSamples * 2, 0.0f);
  int32_t cond[kMrt2CondChannels];

  while (running_.load(std::memory_order_relaxed)) {
    if (reset_requested_.exchange(false)) {
#ifdef MAGENTART_WITH_LIBTORCH
      if (impl_->model_loaded) impl_->reset_buffers();
#endif
      primed_.store(false);
      out_ring_.discard();
      in_ring_.trim(0);
    }

    const uint32_t epoch = flush_epoch_.load();
    if (!playing_.load()) {
      in_ring_.trim(0);
      pause(5);
      continue;
    }

    const bool a2a = is_a2a();
    if (a2a) {
      if (in_ring_.available() < kFrameSamples) {
        pause(1);
        continue;
      }
      // After a stall, skip old input instead of staying behind the player forever.
      if (in_ring_.available() > kFrameSamples * 3) in_ring_.trim(kFrameSamples);
      in_ring_.read(in.data(), kFrameSamples);
    } else if (out_ring_.available() >= target_fill()) {
      pause(1);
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
      try {
        impl_->run_step(cond, in.data(), temperature_.load(std::memory_order_relaxed),
                        top_k_.load(std::memory_order_relaxed), out.data());
      } catch (const std::exception& e) {
        std::cerr << "[CudaRealtimeRunner] Generating a frame failed; stopping playback: "
                  << e.what() << "\n";
        set_playing(false);
        reset_model();
        continue;
      }
#endif
    } else {
      const double freq = 440.0 * std::pow(2.0, (active_pitch - 69) / 12.0);
      const double dphi = 2.0 * 3.14159265358979323846 * freq / static_cast<double>(kSampleRate);
      const float amp = any_note ? 0.15f : 0.02f;
      for (std::size_t i = 0; i < kFrameSamples; ++i) {
        out[i * 2] = out[i * 2 + 1] = amp * static_cast<float>(std::sin(impl_->test_phase));
        impl_->test_phase += dphi;
      }
    }
    const auto t1 = std::chrono::steady_clock::now();

    // The input and output devices run on different clocks. If output piles up,
    // drop a frame rather than let the delay grow without bound.
    if (!a2a || out_ring_.available() < prime_level() + kFrameSamples * 2) {
      out_ring_.write(out.data(), kFrameSamples);
      // Playback stopped or restarted while this frame was generated: drop it.
      if (flush_epoch_.load() != epoch) out_ring_.discard();
    }

    float sum_l = 0.0f, sum_r = 0.0f;
    for (std::size_t i = 0; i < kFrameSamples; ++i) {
      sum_l += out[i * 2] * out[i * 2];
      sum_r += out[i * 2 + 1] * out[i * 2 + 1];
    }
    frame_ms_.store(std::chrono::duration<float, std::milli>(t1 - t0).count(),
                    std::memory_order_relaxed);
    left_level_.store(std::min(1.0f, std::sqrt(sum_l / kFrameSamples) * 2.5f),
                      std::memory_order_relaxed);
    right_level_.store(std::min(1.0f, std::sqrt(sum_r / kFrameSamples) * 2.5f),
                       std::memory_order_relaxed);
  }
}

}  // namespace windows
}  // namespace magentart
