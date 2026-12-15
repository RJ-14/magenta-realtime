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

#include <filesystem>
#include <iostream>
#include <string>

#include "cuda_realtime_runner.h"
#include "wasapi_audio.h"
#include "webview_host.h"
#include "winmm_midi.h"

int main(int argc, char** argv) {
  std::string model_pt;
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
    } else if (arg.rfind("--", 0) != 0 && model_pt.empty()) {
      model_pt = arg;
    }
  }

  std::cout << "=== Magenta RealTime Windows Native Host (Phase B) ===\n";

  magentart::windows::CudaRealtimeRunner runner;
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
  auto midi_devs = magentart::windows::WinMmMidiInput::list_devices();
  if (!midi_devs.empty()) {
    std::cout << "[WinMM] Opening MIDI input 0: " << midi_devs[0] << "\n";
    midi.open(0, [&](int pitch, bool on) {
      if (on) runner.note_on(pitch);
      else runner.note_off(pitch);
    });
  } else {
    std::cout << "[WinMM] No MIDI input devices detected.\n";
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
  midi.close();
#endif
  runner.stop();
  return 0;
}
