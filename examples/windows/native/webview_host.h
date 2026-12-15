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

/// @file webview_host.h
/// @brief Native Win32 + Microsoft Edge WebView2 window hosting examples/mrt2/ui.
///
/// Injects a tiny bridge shim mapping `window.webkit.messageHandlers.auHost`
/// to `window.chrome.webview.postMessage` so the official macOS MRT2 React UI
/// runs natively inside a Windows desktop window.

#if defined(_WIN32) && defined(MAGENTART_WITH_WEBVIEW2)

#include <windows.h>
#include <wrl.h>
#include <WebView2.h>

#include <filesystem>
#include <functional>
#include <iostream>
#include <string>

#include "cuda_realtime_runner.h"

namespace magentart {
namespace windows {

using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;

class WebView2Host {
 public:
  WebView2Host(CudaRealtimeRunner& runner, std::filesystem::path ui_dist_dir)
      : runner_(runner), ui_dist_dir_(std::move(ui_dist_dir)) {}

  int run_window() {
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    const wchar_t* kClassName = L"MagentaRTWindowsHost";
    WNDCLASSW wc{};
    wc.lpfnWndProc = &WebView2Host::wnd_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = kClassName;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    RegisterClassW(&wc);

    hwnd_ = CreateWindowExW(
        0, kClassName, L"Magenta RealTime — Windows CUDA",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1120, 760,
        nullptr, nullptr, wc.hInstance, this);
    if (!hwnd_) return 1;

    ShowWindow(hwnd_, SW_SHOW);
    UpdateWindow(hwnd_);

    init_webview();

    // 20 Hz UI telemetry timer (50 ms)
    SetTimer(hwnd_, 1, 50, nullptr);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0)) {
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
    }

    KillTimer(hwnd_, 1);
    CoUninitialize();
    return 0;
  }

 private:
  void init_webview() {
    CreateCoreWebView2EnvironmentWithOptions(
        nullptr, nullptr, nullptr,
        Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
            [this](HRESULT hr, ICoreWebView2Environment* env) -> HRESULT {
              if (FAILED(hr) || !env) {
                std::cerr << "[WebView2] Environment init failed.\n";
                return hr;
              }
              env->CreateCoreWebView2Controller(
                  hwnd_,
                  Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                      [this](HRESULT hr2, ICoreWebView2Controller* ctrl) -> HRESULT {
                        if (FAILED(hr2) || !ctrl) return hr2;
                        controller_ = ctrl;
                        controller_->get_CoreWebView2(&webview_);
                        resize();

                        // Inject macOS WKWebView -> WebView2 shim before page scripts run.
                        const wchar_t* shim = LR"(
                          window.webkit = window.webkit || {};
                          window.webkit.messageHandlers = window.webkit.messageHandlers || {};
                          window.webkit.messageHandlers.auHost = {
                            postMessage: function(msg) {
                              window.chrome.webview.postMessage(JSON.stringify(msg));
                            }
                          };
                        )";
                        webview_->AddScriptToExecuteOnDocumentCreated(shim, nullptr);

                        // Receive JS -> C++ messages
                        EventRegistrationToken token{};
                        webview_->add_WebMessageReceived(
                            Callback<ICoreWebView2WebMessageReceivedEventHandler>(
                                [this](ICoreWebView2*,
                                       ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
                                  LPWSTR raw = nullptr;
                                  if (SUCCEEDED(args->TryGetWebMessageAsString(&raw)) && raw) {
                                    int len = WideCharToMultiByte(CP_UTF8, 0, raw, -1, nullptr, 0, nullptr, nullptr);
                                    std::string utf8(len > 0 ? len - 1 : 0, '\0');
                                    if (len > 1) {
                                      WideCharToMultiByte(CP_UTF8, 0, raw, -1, utf8.data(), len, nullptr, nullptr);
                                    }
                                    CoTaskMemFree(raw);
                                    runner_.handle_ui_message_json(utf8);
                                  }
                                  return S_OK;
                                }).Get(),
                            &token);

                        // Map local examples/mrt2/ui/dist folder to https://mrt2.local/
                        ComPtr<ICoreWebView2_3> webview3;
                        if (SUCCEEDED(webview_.As(&webview3)) &&
                            std::filesystem::exists(ui_dist_dir_ / "index.html")) {
                          webview3->SetVirtualHostNameToFolderMapping(
                              L"mrt2.local",
                              ui_dist_dir_.wstring().c_str(),
                              COREWEBVIEW2_HOST_RESOURCE_ACCESS_KIND_ALLOW);
                          webview_->Navigate(L"https://mrt2.local/index.html");
                        } else {
                          webview_->NavigateToString(
                              L"<html><body style='background:#111318;color:#e8ecf2;font-family:system-ui;padding:32px'>"
                              L"<h2>Magenta RealTime — Native Windows Host</h2>"
                              L"<p>Build the MRT2 React UI (<code>npm --prefix examples/mrt2/ui run build</code>) "
                              L"to load the full UI automatically. Audio &amp; MIDI are running live.</p>"
                              L"</body></html>");
                        }
                        return S_OK;
                      }).Get());
              return S_OK;
            }).Get());
  }

  void resize() {
    if (!controller_) return;
    RECT bounds{};
    GetClientRect(hwnd_, &bounds);
    controller_->put_Bounds(bounds);
  }

  void push_state() {
    if (!webview_) return;
    const std::string js =
        "if(window.updateState){window.updateState(" + runner_.get_ui_state_json() + ");}";
    int wlen = MultiByteToWideChar(CP_UTF8, 0, js.c_str(), -1, nullptr, 0);
    std::wstring wjs(wlen > 0 ? wlen - 1 : 0, L'\0');
    if (wlen > 1) {
      MultiByteToWideChar(CP_UTF8, 0, js.c_str(), -1, wjs.data(), wlen);
    }
    webview_->ExecuteScript(wjs.c_str(), nullptr);
  }

  static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    WebView2Host* self = nullptr;
    if (msg == WM_NCCREATE) {
      auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
      self = reinterpret_cast<WebView2Host*>(cs->lpCreateParams);
      SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
      self = reinterpret_cast<WebView2Host*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
      if (msg == WM_SIZE) { self->resize(); return 0; }
      if (msg == WM_TIMER) { self->push_state(); return 0; }
      if (msg == WM_DESTROY) { PostQuitMessage(0); return 0; }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
  }

  CudaRealtimeRunner& runner_;
  std::filesystem::path ui_dist_dir_;
  HWND hwnd_ = nullptr;
  ComPtr<ICoreWebView2Controller> controller_;
  ComPtr<ICoreWebView2> webview_;
};

}  // namespace windows
}  // namespace magentart

#endif  // _WIN32 && MAGENTART_WITH_WEBVIEW2
