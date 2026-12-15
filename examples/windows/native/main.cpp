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
/// @brief Phase B native Windows C++20 standalone host (CUDA + WASAPI + WinMM MIDI).

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#include "cuda_realtime_runner.h"
#include "wasapi_audio.h"
#include "winmm_midi.h"

int main(int argc, char** argv) {
  std::string model_pt;
  if (argc > 1) {
    model_pt = argv[1];
  }

  std::cout << "=== Magenta RealTime Windows Native Host (Phase B) ===\n";

  magentart::windows::CudaRealtimeRunner runner;
  if (!runner.load_model(model_pt)) {
    return 1;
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

  std::cout << "Running in real-time. Press Enter to quit...\n";
  std::cin.get();

#ifdef _WIN32
  audio.stop();
  midi.close();
#endif
  runner.stop();
  return 0;
}
