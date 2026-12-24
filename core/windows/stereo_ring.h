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

/// @file stereo_ring.h
/// @brief Lock-free single-producer / single-consumer ring of stereo frames.
///
/// Left and right share one buffer, so an underrun or overflow can never shift
/// the channels against each other (two mono rings could).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace magentart {
namespace windows {

class StereoRing {
 public:
  /// Capacity in frames; must be a power of two.
  static constexpr std::size_t kCapacity = 1u << 15;  // 683 ms @ 48 kHz

  StereoRing() : buffer_(kCapacity * 2, 0.0f) {}

  /// Frames ready to be read. Any thread.
  std::size_t available() const {
    const std::size_t write = write_pos_.load(std::memory_order_acquire);
    const std::size_t read = std::max(read_pos_.load(std::memory_order_acquire),
                                      discard_pos_.load(std::memory_order_acquire));
    return write > read ? write - read : 0;
  }

  /// Producer only. All or nothing.
  bool write(const float* interleaved, std::size_t frames) {
    const std::size_t write = write_pos_.load(std::memory_order_relaxed);
    if (kCapacity - (write - read_pos_.load(std::memory_order_acquire)) < frames) return false;
    copy(write, frames, [&](float* ring, std::size_t offset, std::size_t n) {
      std::memcpy(ring, interleaved + offset * 2, n * 2 * sizeof(float));
    });
    write_pos_.store(write + frames, std::memory_order_release);
    return true;
  }

  /// Consumer only. Zero-pads on underrun; returns the frames actually read.
  std::size_t read(float* interleaved, std::size_t frames) {
    const std::size_t begin = skip_discarded();
    const std::size_t n = std::min(frames, write_pos_.load(std::memory_order_acquire) - begin);
    copy(begin, n, [&](float* ring, std::size_t offset, std::size_t count) {
      std::memcpy(interleaved + offset * 2, ring, count * 2 * sizeof(float));
    });
    std::fill(interleaved + n * 2, interleaved + frames * 2, 0.0f);
    read_pos_.store(begin + n, std::memory_order_release);
    return n;
  }

  /// Consumer only. Drops the oldest frames so that at most ``keep`` remain.
  std::size_t trim(std::size_t keep) {
    const std::size_t begin = skip_discarded();
    const std::size_t have = write_pos_.load(std::memory_order_acquire) - begin;
    const std::size_t drop = have > keep ? have - keep : 0;
    read_pos_.store(begin + drop, std::memory_order_release);
    return drop;
  }

  /// Any thread. Everything written so far will never be read.
  void discard() {
    const std::size_t target = write_pos_.load(std::memory_order_acquire);
    std::size_t current = discard_pos_.load(std::memory_order_relaxed);
    while (current < target &&
           !discard_pos_.compare_exchange_weak(current, target, std::memory_order_acq_rel)) {
    }
  }

 private:
  /// Consumer only: applies pending discards and returns the read position.
  std::size_t skip_discarded() {
    const std::size_t read = std::max(read_pos_.load(std::memory_order_relaxed),
                                      discard_pos_.load(std::memory_order_acquire));
    read_pos_.store(read, std::memory_order_release);
    return read;
  }

  template <typename F>
  void copy(std::size_t pos, std::size_t frames, F&& f) {
    const std::size_t start = pos & (kCapacity - 1);
    const std::size_t first = std::min(frames, kCapacity - start);
    f(buffer_.data() + start * 2, 0, first);
    if (frames > first) f(buffer_.data(), first, frames - first);
  }

  std::vector<float> buffer_;
  alignas(64) std::atomic<std::size_t> write_pos_{0};
  alignas(64) std::atomic<std::size_t> read_pos_{0};
  std::atomic<std::size_t> discard_pos_{0};
};

}  // namespace windows
}  // namespace magentart
