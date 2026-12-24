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

/// @file prompt_encoder.h
/// @brief Encodes text prompts for the native app in a Python helper process.
///
/// MusicCoCa ships as TFLite models that only the Python package can run. The
/// helper (`python -m magenta_rt.torch.prompt_server`) starts with the first
/// prompt and stays loaded, so later prompts take milliseconds.

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "child_process.h"

namespace magentart {
namespace windows {

class PromptEncoder {
 public:
  using Tokens = std::array<int, 12>;
  /// Called on the encoder thread with the tokens of the newest prompts.
  using Callback = std::function<void(const Tokens&)>;

  PromptEncoder(std::vector<std::string> command, Callback on_tokens)
      : command_(std::move(command)), on_tokens_(std::move(on_tokens)) {}

  ~PromptEncoder() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      if (started_) child_.kill();  // unblocks a pending read
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
  }

  PromptEncoder(const PromptEncoder&) = delete;
  PromptEncoder& operator=(const PromptEncoder&) = delete;

  /// Queues a one-line `textPrompts` message. A newer one replaces it while it is
  /// still waiting; ``on_applied`` runs once it or its replacement was handled.
  void submit(std::string message, std::function<void()> on_applied) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_ = std::move(message);
      if (on_applied) applied_.push_back(std::move(on_applied));
      if (!thread_.joinable()) thread_ = std::thread(&PromptEncoder::run, this);
    }
    wake_.notify_all();
  }

  bool busy() const { return busy_.load(std::memory_order_relaxed); }

 private:
  void run() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stopping_) {
      if (pending_.empty()) {
        wake_.wait(lock);
        continue;
      }
      const std::string message = std::move(pending_);
      pending_.clear();
      const auto applied = std::move(applied_);
      applied_.clear();
      if (!started_) started_ = child_.start(command_);
      const bool ready = started_;
      lock.unlock();

      busy_.store(true, std::memory_order_relaxed);
      Tokens tokens{};
      std::string reply;
      const bool alive = ready && child_.write_line(message) && child_.read_line(reply);
      if (alive && parse(reply, tokens)) {
        on_tokens_(tokens);
      } else {
        std::cerr << "[Prompts] Encoding failed"
                  << (alive ? ": " + reply : std::string(" (is the Python environment installed?)"))
                  << "; keeping the previous style.\n";
      }
      busy_.store(false, std::memory_order_relaxed);
      for (const auto& notify : applied) notify();

      lock.lock();
      if (!alive && !stopping_) {
        child_.terminate();  // start a fresh helper for the next prompt
        started_ = false;
      }
    }
  }

  static bool parse(const std::string& reply, Tokens& tokens) {
    std::istringstream in(reply);
    std::string tag;
    if (!(in >> tag) || tag != "tokens") return false;
    for (int& token : tokens) {
      if (!(in >> token)) return false;
    }
    return true;
  }

  const std::vector<std::string> command_;
  const Callback on_tokens_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::string pending_;
  std::vector<std::function<void()>> applied_;
  bool stopping_ = false;
  bool started_ = false;
  std::atomic<bool> busy_{false};
  ChildProcess child_;
  std::thread thread_;
};

}  // namespace windows
}  // namespace magentart
