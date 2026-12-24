/*
 * SPDX-FileCopyrightText: 2026 StackChan-GPT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native OpenAI GPT-Live WebRTC transport for the CoreS3.
 * Signaling and media wiring follow the proven Layout from stack-chan-go
 * (realtime-conversation/esp32, Apache-2.0, Copyright 2026 Shinya Ishikawa),
 * adapted to the StackChan-GPT audio service.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <audio_render.h>
#include <av_render.h>
#include <esp_capture.h>
#include <esp_peer_default.h>
#include <esp_peer_signaling.h>
#include <esp_webrtc.h>
#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>
#include <freertos/task.h>

struct LiveTransportState;

class LiveWebRtcClient {
public:
    using DataCallback = std::function<void(const char*, int)>;

    LiveWebRtcClient();
    ~LiveWebRtcClient();

    LiveWebRtcClient(const LiveWebRtcClient&) = delete;
    LiveWebRtcClient& operator=(const LiveWebRtcClient&) = delete;

    // Starts a new OpenAI /v1/live/sessions WebRTC session in the background.
    bool Start(const std::string& api_key, const std::string& base_url,
               const std::string& session_json, DataCallback on_data);

    // Waits until session.started (or failure) arrives.
    bool WaitStarted(int timeout_ms);

    // Sends a JSON control message over the oai-events data channel.
    bool SendJson(const std::string& json);

    // Stops the session, closes WebRTC and waits for the transport task.
    void Stop();

    bool IsRunning() const;
    bool IsFailed() const;
    bool HasStopped() const;
    bool IsSessionStarted() const { return session_started_.load(); }
    std::string LastError() const;

    // Audio bridge from/to StackChan-GPT's AudioService.
    void FeedCapturePcm(const int16_t* samples, size_t count);
    void FlushCapture();
    bool IsPlaybackRecentlyActive(int64_t window_us = 600000) const;
    int64_t LastOutputAudioUs() const;
    bool TakeOutputStarted();
    uint32_t OutputFrames();

private:
    static void TaskEntry(void* arg);
    bool StartTask();
    void ControlTask();
    bool SetupAudio();
    bool HandleOffer(const std::string& offer_sdp);
    bool PostSessionJson(const std::string& body, std::string& response, int& status,
                         std::string& out_error);
    void CleanupAudio();
    void MarkFailed(const std::string& error);
    void SetStatusBit(EventBits_t bit);

    static int SignalStart(esp_peer_signaling_cfg_t* cfg,
                           esp_peer_signaling_handle_t* handle);
    static int SignalSend(esp_peer_signaling_handle_t handle,
                          esp_peer_signaling_msg_t* msg);
    static int SignalStop(esp_peer_signaling_handle_t handle);
    static int CustomData(esp_webrtc_custom_data_via_t via, uint8_t* data, int size,
                          void* ctx);
    static int WebrtcEvent(esp_webrtc_event_t* event, void* ctx);

    static esp_capture_err_t SourceOpen(esp_capture_audio_src_if_t* source);
    static esp_capture_err_t SourceCodecs(esp_capture_audio_src_if_t* source,
                                          const esp_capture_format_id_t** codecs,
                                          uint8_t* count);
    static esp_capture_err_t SourceNegotiate(esp_capture_audio_src_if_t* source,
                                             esp_capture_audio_info_t* in,
                                             esp_capture_audio_info_t* out);
    static esp_capture_err_t SourceStart(esp_capture_audio_src_if_t* source);
    static esp_capture_err_t SourceRead(esp_capture_audio_src_if_t* source,
                                        esp_capture_stream_frame_t* frame);
    static esp_capture_err_t SourceStop(esp_capture_audio_src_if_t* source);

    static void* RenderInit(void* cfg, int cfg_size);
    static int RenderOpen(audio_render_handle_t render, av_render_audio_frame_info_t* info);
    static int RenderWrite(audio_render_handle_t render, av_render_audio_frame_t* frame);
    static int RenderLatency(audio_render_handle_t render, uint32_t* latency);
    static int RenderInfo(audio_render_handle_t render, av_render_audio_frame_info_t* info);
    static int RenderClose(audio_render_handle_t render);
    static void RenderDeinit(audio_render_handle_t render);

    struct CaptureSource {
        esp_capture_audio_src_if_t iface;
        LiveWebRtcClient* owner;
    };

    struct OutgoingMessage {
        std::string text;
    };

    std::string api_key_;
    std::string base_url_;
    std::string session_json_;
    DataCallback on_data_;

    mutable std::mutex mutex_;
    std::string error_;
    std::string offer_sdp_;
    bool offer_ready_ = false;
    std::vector<OutgoingMessage> outgoing_;
    size_t outgoing_bytes_ = 0;

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> task_exited_{true};
    std::atomic<bool> failed_{false};
    std::atomic<bool> session_started_{false};
    std::atomic<bool> session_closed_{false};
    std::atomic<bool> connected_{false};
    std::atomic<bool> data_channel_open_{false};
    std::atomic<bool> have_rendered_audio_{false};
    std::atomic<int64_t> last_output_us_{0};
    std::atomic<uint32_t> output_frames_{0};
    std::atomic<bool> output_started_flag_{false};

    EventGroupHandle_t status_events_ = nullptr;
    TaskHandle_t task_ = nullptr;

    void* media_ready_ = nullptr;
    esp_peer_default_cfg_t peer_default_cfg_{};
    esp_peer_signaling_cfg_t signal_cfg_{};
    esp_webrtc_handle_t rtc_ = nullptr;
    CaptureSource capture_source_{};
    esp_capture_handle_t capture_ = nullptr;
    audio_render_handle_t render_ = nullptr;
    av_render_handle_t player_ = nullptr;
    uint32_t capture_pts_ = 0;
    int64_t next_capture_us_ = 0;
    std::atomic<bool> capture_reading_{false};

    mutable std::mutex capture_mutex_;
    std::vector<int16_t> capture_ring_;
    size_t capture_head_ = 0;
    size_t capture_count_ = 0;
};
