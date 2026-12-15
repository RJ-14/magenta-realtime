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

/// @file winmm_midi.h
/// @brief Zero-dependency native Windows WinMM MIDI input reader.

#ifdef _WIN32

#include <windows.h>
#include <mmsystem.h>

#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace magentart {
namespace windows {

class WinMmMidiInput {
 public:
  using NoteCallback = std::function<void(int pitch, bool on)>;

  WinMmMidiInput() = default;
  ~WinMmMidiInput() { close(); }

  static std::vector<std::string> list_devices() {
    std::vector<std::string> names;
    const UINT n = midiInGetNumDevs();
    for (UINT i = 0; i < n; ++i) {
      MIDIINCAPSA caps{};
      if (midiInGetDevCapsA(i, &caps, sizeof(caps)) == MMSYSERR_NOERROR) {
        names.emplace_back(caps.szPname);
      }
    }
    return names;
  }

  bool open(UINT device_id, NoteCallback cb) {
    close();
    cb_ = std::move(cb);
    MMRESULT res = midiInOpen(
        &handle_,
        device_id,
        reinterpret_cast<DWORD_PTR>(&WinMmMidiInput::midi_proc),
        reinterpret_cast<DWORD_PTR>(this),
        CALLBACK_FUNCTION);
    if (res != MMSYSERR_NOERROR) {
      handle_ = nullptr;
      return false;
    }
    midiInStart(handle_);
    return true;
  }

  void close() {
    if (handle_) {
      midiInStop(handle_);
      midiInReset(handle_);
      midiInClose(handle_);
      handle_ = nullptr;
    }
  }

 private:
  static void CALLBACK midi_proc(HMIDIIN, UINT msg, DWORD_PTR instance,
                                 DWORD_PTR param1, DWORD_PTR) {
    if (msg != MIM_DATA) return;
    auto* self = reinterpret_cast<WinMmMidiInput*>(instance);
    const uint8_t status = static_cast<uint8_t>(param1 & 0xFF) & 0xF0;
    const uint8_t data1 = static_cast<uint8_t>((param1 >> 8) & 0xFF);
    const uint8_t data2 = static_cast<uint8_t>((param1 >> 16) & 0xFF);
    if (status == 0x90) {
      self->cb_(static_cast<int>(data1), data2 > 0);
    } else if (status == 0x80) {
      self->cb_(static_cast<int>(data1), false);
    }
  }

  HMIDIIN handle_ = nullptr;
  NoteCallback cb_;
};

}  // namespace windows
}  // namespace magentart

#endif  // _WIN32
