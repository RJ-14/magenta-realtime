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

/// @file main.cpp
/// @brief Phase B native Windows C++20 standalone host (CUDA + WASAPI + WinMM MIDI + WebView2).
///
/// Usage:
///   MagentaRTWindows.exe [model.pt] [--bench 100] [--headless] [--ui-dir path/to/dist]
///                        [--role bass] [--download mrt2_small|mrt2_base|mrt3_base]

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_realtime_runner.h"
#include "wasapi_audio.h"
#include "webview_host.h"
#include "winmm_midi.h"

namespace {
int role_name_to_index(const std::string& name) {
  static const std::vector<std::string> kRoles = {
      "bass", "drums", "guitar", "piano", "strings", "synth", "winds", "percussion", "vocals"};
  for (std::size_t i = 0; i < kRoles.size(); ++i) {
    if (kRoles[i] == name) return static_cast<int>(i);
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  std::string model_pt;
  std::string download_model;
  std::string role_name = "bass";
  int bench_steps = 0;
  bool headless = false;
  std::filesystem::path ui_dir = "examples/mrt2/ui/dist";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--bench" && i + 1 < argc) {
      bench_steps = std::stoi(argv[++i]);
    } else if (arg == "--headless") {
      headless = true;
    } else if (arg == "--ui-dir" && i + 1 < argc) {
      ui_dir = argv[++i];
    } else if (arg == "--role" && i + 1 < argc) {
      role_name = argv[++i];
    } else if (arg == "--download" && i + 1 < argc) {
      download_model = argv[++i];
    } else if (arg.rfind("--", 0) != 0 && model_pt.empty()) {
      model_pt = arg;
    }
  }

  std::cout << "=== Magenta RealTime Windows Native Host (Phase B) ===\n";

  if (!download_model.empty()) {
    auto command = magentart::windows::CudaRealtimeRunner::default_python_command();
    for (const char* arg : {"-m", "magenta_rt.torch.download", download_model.c_str(), "--export"}) {
      command.emplace_back(arg);
    }
    magentart::windows::ChildProcess download;
    if (!download.start(command)) {
      std::cerr << "[Download] Could not start Python\n";
      return 1;
    }
    for (std::string line; download.read_line(line);) std::cout << line << "\n" << std::flush;
    if (const int rc = download.wait(); rc != 0) {
      std::cerr << "[Download] Failed with exit code " << rc << "\n";
      return 1;
    }
    if (model_pt.empty()) {
      const bool is_base = (download_model == "mrt2_base" || download_model == "mrt3_base");
      model_pt = "exports/" + download_model + (is_base ? "_w4a32_q8.pt" : "_w4a32.pt");
    }
  }

  magentart::windows::CudaRealtimeRunner runner;
  runner.set_role(role_name_to_index(role_name));
  if (!runner.load_model(model_pt, /*use_cuda_graph=*/true)) {
    return 1;
  }

  if (bench_steps > 0) {
    runner.benchmark(bench_steps);
    return 0;
  }

  runner.start();
  runner.set_playing(true);

#ifdef _WIN32
  magentart::windows::WinMmMidiInput midi;
  const auto open_midi = [&](int device) {
    return midi.open(static_cast<UINT>(device), [&](int pitch, bool on) {
      if (on) runner.note_on(pitch);
      else runner.note_off(pitch);
    });
  };
  const auto midi_devs = magentart::windows::WinMmMidiInput::list_devices();
  if (midi_devs.empty()) std::cout << "[WinMM] No MIDI input devices detected.\n";
  const bool midi_open = !midi_devs.empty() && open_midi(0);
  if (midi_open) std::cout << "[WinMM] Opened MIDI input 0: " << midi_devs[0] << "\n";
  runner.set_midi_sources(midi_devs, midi_open ? 0 : -1, open_midi);

  magentart::windows::WasapiAudioInput audio_in;
  // The input stays open so that switching to an MRT3 model in the UI works too;
  // the runner ignores it for MRT2 models.
  audio_in.start([&](const float* in, std::size_t frames) {
    if (runner.is_a2a()) runner.write_input_audio_interleaved(in, frames);
  });
  if (runner.is_a2a()) {
    std::cout << "[MRT3] Audio-to-Audio mode active (role=" << role_name
              << "). Use headphones!\n";
  }

  magentart::windows::WasapiAudioOutput audio;
  audio.start([&](float* out, std::size_t frames) {
    runner.read_audio_interleaved(out, frames);
  });
#endif

#if defined(_WIN32) && defined(MAGENTART_WITH_WEBVIEW2)
  if (!headless) {
    magentart::windows::WebView2Host window(runner, std::filesystem::absolute(ui_dir));
    window.run_window();
  } else {
    std::cout << "Running headless in real-time. Press Enter to quit...\n";
    std::cin.get();
  }
#else
  (void)headless;
  std::cout << "Running in real-time (console mode). Press Enter to quit...\n";
  std::cin.get();
#endif

#ifdef _WIN32
  audio.stop();
  audio_in.stop();
  midi.close();
#endif
  runner.stop();
  return 0;
}
