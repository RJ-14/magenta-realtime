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

/// @file cuda_host_sim.h
/// @brief Minimal single-threaded CUDA block simulator for kernel unit tests.
///
/// Compiling the ``.cu`` files as plain C++ with ``-DMAGENTART_HOST_SIM`` runs
/// every CUDA thread of a block as a ``ucontext`` fiber. ``__syncthreads()`` and
/// warp shuffles are real barriers, so ordering bugs show up as wrong results or
/// a reported deadlock. It checks logic and numerics only, never performance.
///
/// Compile with ``-U_FORTIFY_SOURCE``: fortified longjmp rejects jumps between
/// fiber stacks.

#include <setjmp.h>
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__ __restrict

struct float4 { float x, y, z, w; };
struct dim3 {
  int x, y, z;
  dim3(int x_ = 1, int y_ = 1, int z_ = 1) : x(x_), y(y_), z(z_) {}
};
typedef void* cudaStream_t;

namespace host_sim {

struct Barrier { int waiting = 0; int generation = 0; };

struct State {
  dim3 thread_idx, block_idx, block_dim;
  std::vector<ucontext_t> ctx;
  std::vector<std::vector<char>> stacks;
  std::vector<char> done;
  std::vector<char> started;
  // Switches after a fiber's first entry use _setjmp/_longjmp, which unlike
  // swapcontext does not make a system call to save the signal mask.
  struct Jump { jmp_buf buf; };
  std::vector<Jump> fiber_jump;
  Jump scheduler_jump;
  int current = 0;
  int live = 0;
  bool progressed = false;
  Barrier block;
  std::vector<Barrier> warps;
  std::vector<uint32_t> lanes;
  std::function<void()> body;
};
inline State& state() { static State s; return s; }

inline void wait(Barrier& b, int count) {
  State& s = state();
  const int gen = b.generation;
  s.progressed = true;
  if (++b.waiting == count) {
    b.waiting = 0;
    ++b.generation;
    return;
  }
  const int me = s.current;
  while (b.generation == gen) {
    if (_setjmp(s.fiber_jump[me].buf) == 0) _longjmp(s.scheduler_jump.buf, 1);
  }
  s.progressed = true;
}

inline void entry() {
  State& s = state();
  s.body();
  s.done[s.current] = 1;
  s.progressed = true;
  _longjmp(s.scheduler_jump.buf, 1);
}

/// Runs fiber ``i`` until it blocks at a barrier or finishes.
__attribute__((noinline)) inline void resume(int i) {
  State& s = state();
  if (_setjmp(s.scheduler_jump.buf) != 0) return;
  if (s.started[i]) _longjmp(s.fiber_jump[i].buf, 1);
  s.started[i] = 1;
  setcontext(&s.ctx[i]);
}

inline void run_block() {
  State& s = state();
  const int n = s.block_dim.x;
  s.ctx.resize(n);
  s.stacks.resize(n);
  s.done.assign(n, 0);
  s.started.assign(n, 0);
  s.fiber_jump.resize(n);
  s.block = Barrier{};
  s.warps.assign((n + 31) / 32, Barrier{});
  s.lanes.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    s.stacks[i].resize(64 * 1024);
    getcontext(&s.ctx[i]);
    s.ctx[i].uc_stack.ss_sp = s.stacks[i].data();
    s.ctx[i].uc_stack.ss_size = s.stacks[i].size();
    s.ctx[i].uc_link = nullptr;
    makecontext(&s.ctx[i], entry, 0);
  }
  for (int left = n; left > 0;) {
    s.progressed = false;
    left = 0;
    for (int i = 0; i < n; ++i) {
      if (s.done[i]) continue;
      s.current = i;
      s.thread_idx = dim3(i, 0, 0);
      resume(i);
      left += s.done[i] ? 0 : 1;
    }
    if (left > 0 && !s.progressed) {
      std::fprintf(stderr, "host_sim: deadlock (%d threads stuck at a barrier)\n", left);
      std::abort();
    }
  }
}

template <typename F>
void launch(dim3 grid, dim3 block, F&& body) {
  State& s = state();
  s.block_dim = block;
  s.body = body;
  for (int y = 0; y < grid.y; ++y) {
    for (int x = 0; x < grid.x; ++x) {
      s.block_idx = dim3(x, y, 0);
      run_block();
    }
  }
}

template <typename T>
T shuffle(T v, int src) {
  static_assert(sizeof(T) == 4, "32-bit shuffles only");
  State& s = state();
  const int me = s.current;
  Barrier& b = s.warps[me / 32];
  std::memcpy(&s.lanes[me], &v, 4);
  wait(b, 32);
  T out;
  std::memcpy(&out, &s.lanes[me - me % 32 + src], 4);
  wait(b, 32);
  return out;
}

}  // namespace host_sim

#define threadIdx (host_sim::state().thread_idx)
#define blockIdx (host_sim::state().block_idx)
#define blockDim (host_sim::state().block_dim)

inline void __syncthreads() {
  host_sim::wait(host_sim::state().block, host_sim::state().block_dim.x);
}
template <typename T>
T __shfl_xor_sync(uint32_t, T v, int mask) {
  return host_sim::shuffle(v, (threadIdx.x % 32) ^ mask);
}
template <typename T>
T __shfl_down_sync(uint32_t, T v, int delta) {
  const int lane = threadIdx.x % 32;
  return host_sim::shuffle(v, lane + delta < 32 ? lane + delta : lane);
}
template <typename T>
T __ldg(const T* p) { return *p; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float rsqrtf(float v) { return 1.0f / std::sqrt(v); }

#define MAGENTART_LAUNCH(kernel, grid, block, stream, ...) \
  ((void)(stream), host_sim::launch((grid), (block), [=] { kernel(__VA_ARGS__); }))
