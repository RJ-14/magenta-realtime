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

/// @file child_process.h
/// @brief A helper process with line-based stdin/stdout, killed with its owner.
///
/// The native app uses Python only for work outside the audio path: encoding text
/// prompts and downloading/exporting models.

#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#include <mutex>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace magentart {
namespace windows {

class ChildProcess {
 public:
  ChildProcess() = default;
  ~ChildProcess() { terminate(); }
  ChildProcess(const ChildProcess&) = delete;
  ChildProcess& operator=(const ChildProcess&) = delete;

  /// Starts ``args`` (UTF-8, args[0] is the executable). stderr is inherited.
  bool start(const std::vector<std::string>& args);

  /// Writes ``line`` plus a newline to the child's stdin.
  bool write_line(const std::string& line);

  /// Blocks for the next stdout line; false once the child closed its stdout.
  bool read_line(std::string& line);

  /// Waits for the child to exit and returns its exit code (-1 if unknown).
  int wait();

  /// Kills the child and unblocks ``read_line``/``wait`` in other threads.
  void kill();

  /// Kills the child and releases every handle. Not thread-safe.
  void terminate();

 private:
  std::string pending_;
#ifdef _WIN32
  static std::wstring widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<std::size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
  }
  static void close(HANDLE& h) {
    if (h) CloseHandle(h);
    h = nullptr;
  }
  HANDLE process_ = nullptr;
  HANDLE job_ = nullptr;
  HANDLE stdin_ = nullptr;
  HANDLE stdout_ = nullptr;
#else
  std::mutex pid_mutex_;
  pid_t pid_ = -1;
  int stdin_ = -1;
  int stdout_ = -1;
#endif
  long read_some(char* buffer, unsigned long size);
};

inline bool ChildProcess::read_line(std::string& line) {
  for (;;) {
    const auto end = pending_.find('\n');
    if (end != std::string::npos) {
      line = pending_.substr(0, end);
      if (!line.empty() && line.back() == '\r') line.pop_back();
      pending_.erase(0, end + 1);
      return true;
    }
    char buffer[4096];
    const long n = read_some(buffer, sizeof(buffer));
    if (n <= 0) return false;
    pending_.append(buffer, static_cast<std::size_t>(n));
  }
}

#ifdef _WIN32

inline bool ChildProcess::start(const std::vector<std::string>& args) {
  terminate();
  std::wstring command;
  for (const auto& arg : args) {
    // Arguments here never contain quotes; paths may contain spaces.
    command += (command.empty() ? L"\"" : L" \"") + widen(arg) + L"\"";
  }

  SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
  HANDLE child_in = nullptr, child_out = nullptr;
  if (!CreatePipe(&child_in, &stdin_, &inherit, 0)) return false;
  if (!CreatePipe(&stdout_, &child_out, &inherit, 0)) {
    close(child_in);
    close(stdin_);
    return false;
  }
  SetHandleInformation(stdin_, HANDLE_FLAG_INHERIT, 0);
  SetHandleInformation(stdout_, HANDLE_FLAG_INHERIT, 0);

  // The job makes sure the helper dies with this app, even after a crash.
  job_ = CreateJobObjectW(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limits, sizeof(limits));

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = child_in;
  si.hStdOutput = child_out;
  si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
  // Share our console if there is one (stderr goes there); never pop up a new one.
  const DWORD console = GetConsoleWindow() ? 0 : CREATE_NO_WINDOW;
  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE,
                                 console | BELOW_NORMAL_PRIORITY_CLASS | CREATE_SUSPENDED,
                                 nullptr, nullptr, &si, &pi);
  close(child_in);
  close(child_out);
  if (!ok) {
    terminate();
    return false;
  }
  process_ = pi.hProcess;
  AssignProcessToJobObject(job_, process_);
  ResumeThread(pi.hThread);
  CloseHandle(pi.hThread);
  return true;
}

inline bool ChildProcess::write_line(const std::string& line) {
  const std::string data = line + "\n";
  DWORD written = 0;
  return stdin_ && WriteFile(stdin_, data.data(), static_cast<DWORD>(data.size()), &written, nullptr) &&
         written == data.size();
}

inline long ChildProcess::read_some(char* buffer, unsigned long size) {
  DWORD n = 0;
  if (!stdout_ || !ReadFile(stdout_, buffer, size, &n, nullptr)) return -1;
  return static_cast<long>(n);
}

inline int ChildProcess::wait() {
  if (!process_) return -1;
  WaitForSingleObject(process_, INFINITE);
  DWORD code = 0;
  return GetExitCodeProcess(process_, &code) ? static_cast<int>(code) : -1;
}

inline void ChildProcess::kill() {
  if (job_) TerminateJobObject(job_, 1);
}

inline void ChildProcess::terminate() {
  kill();
  close(stdin_);
  close(stdout_);
  close(process_);
  close(job_);
  pending_.clear();
}

#else  // POSIX, so the runner can be tested off Windows.

inline bool ChildProcess::start(const std::vector<std::string>& args) {
  terminate();
  int in[2], out[2];
  if (pipe(in) != 0) return false;
  if (pipe(out) != 0) {
    ::close(in[0]);
    ::close(in[1]);
    return false;
  }
  pid_ = fork();
  if (pid_ == 0) {
    dup2(in[0], 0);
    dup2(out[1], 1);
    for (int fd : {in[0], in[1], out[0], out[1]}) ::close(fd);
    std::vector<char*> argv;
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    _exit(127);
  }
  ::close(in[0]);
  ::close(out[1]);
  stdin_ = in[1];
  stdout_ = out[0];
  return pid_ > 0;
}

inline bool ChildProcess::write_line(const std::string& line) {
  const std::string data = line + "\n";
  return stdin_ >= 0 && ::write(stdin_, data.data(), data.size()) == static_cast<ssize_t>(data.size());
}

inline long ChildProcess::read_some(char* buffer, unsigned long size) {
  return stdout_ < 0 ? -1 : static_cast<long>(::read(stdout_, buffer, size));
}

inline int ChildProcess::wait() {
  pid_t pid;
  {
    std::lock_guard<std::mutex> lock(pid_mutex_);
    pid = pid_;
  }
  if (pid <= 0) return -1;
  // Block without reaping, so that ``kill`` can never hit a recycled pid.
  siginfo_t info;
  waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOWAIT);
  std::lock_guard<std::mutex> lock(pid_mutex_);
  int status = 0;
  pid_ = -1;
  return waitpid(pid, &status, 0) > 0 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

inline void ChildProcess::kill() {
  std::lock_guard<std::mutex> lock(pid_mutex_);
  if (pid_ > 0) ::kill(pid_, SIGKILL);
}

inline void ChildProcess::terminate() {
  kill();
  wait();
  if (stdin_ >= 0) ::close(stdin_);
  if (stdout_ >= 0) ::close(stdout_);
  stdin_ = stdout_ = -1;
  pending_.clear();
}

#endif

}  // namespace windows
}  // namespace magentart
