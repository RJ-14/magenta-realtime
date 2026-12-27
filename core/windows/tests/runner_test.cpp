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

/// @file runner_test.cpp
/// @brief Tests the native runner in dry-run mode (no GPU, LibTorch or Windows).
/// Usage: runner_test <fake python command>. Run through tests/test_windows_runner.py.

#include <cmath>
#include <cstdlib>
#include <iostream>

#include "cuda_realtime_runner.h"

using namespace magentart::windows;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::cerr << __FILE__ << ":" << __LINE__ << ": " #cond "\n";      \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

template <typename F>
bool eventually(F&& f, int ms = 5000) {
  for (int i = 0; i < ms; ++i) {
    if (f()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

bool contains(const std::string& s, const std::string& part) {
  return s.find(part) != std::string::npos;
}

void test_ring_keeps_channels_together() {
  StereoRing ring;
  std::vector<float> in(1920 * 2), out(700 * 2);
  float next_in = 0.0f, next_out = 0.0f;
  for (int round = 0; round < 200; ++round) {  // wraps several times
    for (std::size_t i = 0; i < 1920; ++i, next_in += 1.0f) in[i * 2] = next_in, in[i * 2 + 1] = -next_in;
    CHECK(ring.write(in.data(), 1920));
    while (ring.available() > 0) {
      const std::size_t n = ring.read(out.data(), 700);
      for (std::size_t i = 0; i < 700; ++i) {
        CHECK(out[i * 2] == (i < n ? next_out : 0.0f));
        CHECK(out[i * 2 + 1] == -out[i * 2]);
        if (i < n) next_out += 1.0f;
      }
    }
  }
  while (ring.write(in.data(), 1920)) {}
  CHECK(ring.available() + 1920 > StereoRing::kCapacity);  // full: rejected whole
  ring.discard();
  CHECK(ring.available() == 0);
  CHECK(ring.read(out.data(), 700) == 0);
  CHECK(ring.write(in.data(), 1920));
  CHECK(ring.trim(100) == 1820 && ring.available() == 100);
}

/// A producer, a consumer and a discarding third thread, as in the app.
void test_ring_threads() {
  StereoRing ring;
  std::atomic<bool> done{false};
  std::thread producer([&] {
    std::vector<float> in(480 * 2);
    float value = 1.0f;
    for (int i = 0; i < 20000; ++i) {
      for (std::size_t j = 0; j < 480; ++j, value += 1.0f) in[j * 2] = in[j * 2 + 1] = value;
      while (!ring.write(in.data(), 480)) std::this_thread::yield();
    }
    done = true;
  });
  std::thread discarder([&] {
    while (!done) {
      ring.discard();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  std::vector<float> out(333 * 2);
  float last = 0.0f;
  while (!done || ring.available() > 0) {
    const std::size_t n = ring.read(out.data(), 333);
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(out[i * 2] == out[i * 2 + 1]);
      CHECK(out[i * 2] > last);  // in order, nothing twice
      last = out[i * 2];
    }
  }
  producer.join();
  discarder.join();
}

void test_playback(const std::vector<std::string>& python) {
  CudaRealtimeRunner runner(python);
  CHECK(runner.load_model(""));
  runner.start();
  runner.set_playing(true);
  CHECK(eventually([&] { return runner.get_metrics().buffer_avail >= 4096; }));
  std::vector<float> out(480 * 2);
  float previous = 0.0f;
  for (int block = 0; block < 50; ++block) {
    runner.read_audio_interleaved(out.data(), 480);
    for (std::size_t i = 0; i < 480; ++i) {
      CHECK(out[i * 2] == out[i * 2 + 1]);
      CHECK(std::fabs(out[i * 2] - previous) < 0.01f);  // no clicks, even at the start
      previous = out[i * 2];
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(runner.get_metrics().dropped_frames == 0);

  runner.set_param(45, 1.0f);  // MIDI gate with no key held fades to silence
  for (int i = 0; i < 20; ++i) runner.read_audio_interleaved(out.data(), 480);
  CHECK(std::fabs(out[0]) < 1e-6f);

  runner.set_playing(false);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  CHECK(runner.get_metrics().buffer_avail == 0);  // no frame left over from before
  runner.set_playing(true);
  runner.stop();
  runner.start();  // restartable
  runner.stop();
}

void test_ui_protocol(const std::vector<std::string>& python) {
  CudaRealtimeRunner runner(python);
  std::string js = runner.take_ui_script();
  CHECK(contains(js, "\"metrics\"") && !contains(js, "\"params\""));
  runner.handle_ui_message_json(R"({"type":"param","index":0,"value":0.75})");
  int opened = -1;
  runner.set_midi_sources({"Keys \"A\"", "Pads"}, -1, [&](int i) { opened = i; return true; });
  runner.handle_ui_message_json(R"({"type":"selectMidiSource","endpoint":1})");
  CHECK(opened == 1);
  js = runner.take_ui_script();
  CHECK(contains(js, "\"temperature\":0.75"));
  CHECK(contains(js, R"({"name":"Keys \"A\"","endpoint":0,"connected":false})"));
  CHECK(contains(js, R"({"name":"Pads","endpoint":1,"connected":true})"));
  CHECK(!contains(js, "textPrompts"));

  // The fake encoder answers "tokens n n ..." with n = length of the first prompt.
  runner.handle_ui_message_json(
      R"({"type":"textPrompts","value":[{"text":"a \"seq\": 3 ]","weight":1}],"seq":42})");
  js.clear();
  CHECK(eventually([&] { return contains(js += runner.take_ui_script(), "promptsApplied"); }));
  CHECK(contains(js, R"({"name":"promptsApplied","value":42})"));
  CHECK(runner.musiccoca_tokens()[0] == 12 && runner.musiccoca_tokens()[11] == 12);

  // A crashed helper keeps the old tokens and is restarted for the next prompt.
  runner.handle_ui_message_json(R"({"type":"textPrompts","value":[{"text":"crash"}],"seq":1})");
  CHECK(eventually([&] { return contains(runner.take_ui_script(), "promptsApplied"); }));
  CHECK(runner.musiccoca_tokens()[0] == 12);
  runner.handle_ui_message_json(R"({"type":"textPrompts","value":[{"text":"abc"}],"seq":2})");
  CHECK(eventually([&] { return contains(runner.take_ui_script(), "promptsApplied"); }));
  CHECK(runner.musiccoca_tokens()[0] == 3);

  runner.handle_ui_message_json(R"({"type":"downloadModel","name":"broken"})");
  js.clear();
  CHECK(eventually([&] { return contains(js = runner.take_ui_script(), "\"error\""); }));
  CHECK(contains(js, "Download failed: no such model"));

  // Shutting down must not wait for a prompt or download that hangs.
  runner.handle_ui_message_json(R"({"type":"textPrompts","value":[{"text":"hang"}]})");
  CHECK(eventually([&] { return contains(runner.take_ui_script(), "\"textEncoderStatus\":1"); }));
  CHECK(eventually([&] {
    runner.handle_ui_message_json(R"({"type":"downloadModel","name":"hang"})");
    return contains(runner.take_ui_script(), "[ 10%] hanging");
  }));
}

int main(int argc, char** argv) {
  const std::vector<std::string> python(argv + 1, argv + argc);
  CHECK(!python.empty());
  test_ring_keeps_channels_together();
  test_ring_threads();
  test_playback(python);
  test_ui_protocol(python);
  std::cout << "ok\n";
  return 0;
}
