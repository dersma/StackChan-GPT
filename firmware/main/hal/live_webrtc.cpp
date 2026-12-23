/*
 * SPDX-FileCopyrightText: 2026 StackChan-GPT Contributors
 * SPDX-License-Identifier: MIT
 *
 * Native OpenAI GPT-Live WebRTC transport for the CoreS3.
 * Portions of the WebRTC media setup and signaling flow follow stack-chan-go
 * (Apache-2.0, Copyright 2026 Shinya Ishikawa).
 */
#include "live_webrtc.h"
#include "debug_prompt_pcm.h"

#include <application.h>
#include <audio_service.h>
#include <esp_heap_caps.h>
#include <esp_http_client.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/idf_additions.h>
#include <freertos/task.h>

#include <esp_audio_dec_default.h>
#include <esp_audio_enc_default.h>
#include <esp_capture.h>
#include <esp_capture_defaults.h>
#include <esp_peer_default.h>
#include <esp_webrtc_defaults.h>
#include <media_lib_adapter.h>
#include <media_lib_os.h>

#include <cJSON.h>

#include <algorithm>
#include <cstring>
#include <mutex>

static const char* TAG = "LiveWebRtc";

extern "C" bool webrtc_tracing;

namespace {

constexpr EventBits_t kStarted = (1 << 0);
constexpr EventBits_t kFailed = (1 << 1);
constexpr EventBits_t kStopped = (1 << 2);
constexpr int kCaptureRate = 16000;
constexpr size_t kCaptureRingSamples = 16000;  // one second of 16 kHz mono

std::string json_to_string(cJSON* root)
{
    char* str = cJSON_PrintUnformatted(root);
    std::string out(str ? str : "{}");
    if (str) cJSON_free(str);
    return out;
}

void LogHeap(const char* stage)
{
    ESP_LOGI(TAG, "Heap %s: int_free=%u int_largest=%u int_min=%u dma_free=%u psram_free=%u", stage,
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL)),
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_DMA)),
             static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
}

void ThreadScheduler(const char* name, media_lib_thread_cfg_t* cfg)
{
    if (strcmp(name, "pc_task") == 0) {
        cfg->stack_size = 25 * 1024;
        cfg->priority   = 18;
        cfg->core_id    = 1;
    } else if (strcmp(name, "Adec") == 0) {
        cfg->stack_size = 40 * 1024;
        cfg->priority   = 15;
        cfg->core_id    = 0;
    } else if (strcmp(name, "pc_send") == 0) {
        cfg->stack_size = 8 * 1024;
        cfg->priority   = 19;
        cfg->core_id    = 1;
    } else if (strcmp(name, "ARender") == 0) {
        // RenderWrite pushes into AudioService (resampler + std::vector), which
        // needs more than media_lib's 4KB default stack.
        cfg->stack_size = 16 * 1024;
        cfg->priority   = 20;
        cfg->core_id    = 0;
    } else if (strcmp(name, "start") == 0) {
        cfg->stack_size = 6 * 1024;
    }
}

void CaptureScheduler(const char* name, esp_capture_thread_schedule_cfg_t* cfg)
{
    cfg->stack_in_ext = true;
    if (strcmp(name, "AUD_SRC") == 0) {
        // Must run even while AFE/capture tasks keep Core 0 busy.
        cfg->priority = 20;
        cfg->core_id  = 0;
    } else if (strcmp(name, "aenc_0") == 0) {
        // Opus encoder needs the larger stack; keep it in PSRAM so internal
        // SRAM remains available for DMA, TLS and the capture task.
        cfg->stack_size   = 28 * 1024;
        cfg->stack_in_ext = true;
        cfg->priority     = 19;
        cfg->core_id      = 1;
    }
}

bool InitMediaOnce()
{
    static std::mutex init_mutex;
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(init_mutex);
    if (initialized) {
        return true;
    }
    int err = media_lib_add_default_adapter();
    if (err) {
        ESP_LOGE(TAG, "media_lib_add_default_adapter failed: %d", err);
        return false;
    }
    media_lib_thread_set_schedule_cb(ThreadScheduler);
    esp_capture_set_thread_scheduler(CaptureScheduler);
    err = esp_audio_enc_register_default();
    if (!err) {
        err = esp_audio_dec_register_default();
    }
    if (err) {
        ESP_LOGE(TAG, "Audio codec registration failed: %d", err);
        return false;
    }
    initialized = true;
    return true;
}

}  // namespace

LiveWebRtcClient::LiveWebRtcClient()
{
    status_events_ = xEventGroupCreate();
    capture_ring_.assign(kCaptureRingSamples, 0);
}

LiveWebRtcClient::~LiveWebRtcClient()
{
    Stop();
    if (status_events_) {
        vEventGroupDelete(status_events_);
        status_events_ = nullptr;
    }
}

bool LiveWebRtcClient::IsRunning() const { return running_.load(); }
bool LiveWebRtcClient::IsFailed() const { return failed_.load(); }
bool LiveWebRtcClient::HasStopped() const { return task_exited_.load(); }

std::string LiveWebRtcClient::LastError() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return error_;
}

void LiveWebRtcClient::MarkFailed(const std::string& error)
{
    bool was_failed = failed_.exchange(true);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_.empty()) {
            error_ = error;
        }
    }
    if (!was_failed) {
        ESP_LOGE(TAG, "%s", error.c_str());
        LogHeap("mark_failed");
    }
    SetStatusBit(kFailed);
}

void LiveWebRtcClient::SetStatusBit(EventBits_t bit)
{
    if (status_events_) {
        xEventGroupSetBits(status_events_, bit);
    }
}

bool LiveWebRtcClient::Start(const std::string& api_key, const std::string& base_url,
                             const std::string& session_json, DataCallback on_data)
{
    if (api_key.empty() || session_json.empty()) {
        ESP_LOGE(TAG, "Missing API key or session configuration");
        return false;
    }
    if (running_.load() || !task_exited_.load()) {
        ESP_LOGW(TAG, "Previous WebRTC session is still stopping");
        return false;
    }
    api_key_      = api_key;
    base_url_     = base_url.empty() ? std::string("https://api.openai.com/v1") : base_url;
    while (!base_url_.empty() && base_url_.back() == '/') {
        base_url_.pop_back();
    }
    session_json_ = session_json;
    on_data_      = std::move(on_data);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error_.clear();
        offer_sdp_.clear();
        offer_ready_ = false;
        outgoing_.clear();
        outgoing_bytes_ = 0;
    }
    {
        std::lock_guard<std::mutex> lock(capture_mutex_);
        capture_head_  = 0;
        capture_count_ = 0;
        std::fill(capture_ring_.begin(), capture_ring_.end(), 0);
    }
    failed_                = false;
    session_started_       = false;
    session_closed_        = false;
    connected_             = false;
    data_channel_open_     = false;
    have_rendered_audio_   = false;
    stop_requested_        = false;
    output_started_flag_   = false;
    last_output_us_        = 0;
    output_frames_         = 0;
    capture_pts_           = 0;
    next_capture_us_       = 0;
    capture_reading_       = false;
    if (status_events_) {
        xEventGroupClearBits(status_events_, kStarted | kFailed | kStopped);
    }
    task_exited_ = false;
    running_     = true;
    // The transport task talks HTTP/TLS and waits on WebRTC callbacks; it does
    // not touch flash, so its stack can live in PSRAM and leave internal RAM
    // for lwIP, DMA and TLS bookkeeping.
    BaseType_t created = xTaskCreatePinnedToCoreWithCaps(
        &LiveWebRtcClient::TaskEntry, "live_rtc", 12288, this, 6, &task_, 1,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (created != pdPASS) {
        created = xTaskCreatePinnedToCore(&LiveWebRtcClient::TaskEntry, "live_rtc", 12288, this, 6, &task_, 1);
    }
    if (created != pdPASS) {
        running_     = false;
        task_exited_ = true;
        task_        = nullptr;
        ESP_LOGE(TAG, "Failed to create live_rtc task");
        return false;
    }
    LogHeap("live_rtc_started");
    return true;
}

bool LiveWebRtcClient::WaitStarted(int timeout_ms)
{
    if (!status_events_) {
        return false;
    }
    EventBits_t bits = xEventGroupWaitBits(status_events_, kStarted | kFailed, pdFALSE, pdFALSE,
                                           pdMS_TO_TICKS(timeout_ms));
    if ((bits & kFailed) || failed_.load()) {
        return false;
    }
    return (bits & kStarted) != 0;
}

void LiveWebRtcClient::Stop()
{
    if (!running_.load() && task_exited_.load()) {
        on_data_ = nullptr;
        return;
    }
    stop_requested_ = true;
    // Give the transport task time to send session.close, close WebRTC and release
    // its media handles. Keep the wait bounded so UI stop actions never hang.
    for (int i = 0; i < 450 && !task_exited_.load(); ++i) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }
    if (!task_exited_.load()) {
        ESP_LOGW(TAG, "WebRTC transport task did not stop in time");
    }
    on_data_ = nullptr;
    running_ = false;
}

bool LiveWebRtcClient::SendJson(const std::string& json)
{
    if (json.empty() || stop_requested_.load() || failed_.load()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    constexpr size_t kMaxQueuedBytes = 128 * 1024;
    constexpr size_t kMaxQueuedMessages = 32;
    if (outgoing_.size() >= kMaxQueuedMessages || outgoing_bytes_ + json.size() > kMaxQueuedBytes) {
        ESP_LOGW(TAG, "Dropping queued WebRTC message (queue full)");
        return false;
    }
    outgoing_.push_back({json});
    outgoing_bytes_ += json.size();
    return true;
}

void LiveWebRtcClient::FeedCapturePcm(const int16_t* samples, size_t count)
{
    if (!samples || count == 0 || !capture_reading_.load() || stop_requested_.load()) {
        return;
    }
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (capture_ring_.empty()) {
        return;
    }
    // If the ring is full, drop the oldest samples so the mic stays current.
    size_t overflow = capture_count_ + count > capture_ring_.size()
                          ? capture_count_ + count - capture_ring_.size()
                          : 0;
    if (overflow > 0) {
        size_t drop = std::min(overflow, capture_count_);
        capture_head_ = (capture_head_ + drop) % capture_ring_.size();
        capture_count_ -= drop;
        overflow -= drop;
        count = std::min(count, count > overflow ? count - overflow : size_t{0});
    }
    if (count == 0) {
        return;
    }
    size_t tail = (capture_head_ + capture_count_) % capture_ring_.size();
    size_t first = std::min(count, capture_ring_.size() - tail);
    std::memcpy(&capture_ring_[tail], samples, first * sizeof(int16_t));
    if (first < count) {
        std::memcpy(&capture_ring_[0], samples + first, (count - first) * sizeof(int16_t));
    }
    capture_count_ += count;
}

void LiveWebRtcClient::FlushCapture()
{
    std::lock_guard<std::mutex> lock(capture_mutex_);
    capture_head_  = 0;
    capture_count_ = 0;
}

bool LiveWebRtcClient::IsPlaybackRecentlyActive(int64_t window_us) const
{
    int64_t last = last_output_us_.load();
    return last != 0 && (esp_timer_get_time() - last) < window_us;
}

int64_t LiveWebRtcClient::LastOutputAudioUs() const { return last_output_us_.load(); }

bool LiveWebRtcClient::TakeOutputStarted()
{
    return output_started_flag_.exchange(false);
}

uint32_t LiveWebRtcClient::OutputFrames() { return output_frames_.load(); }

// ---------------------------------------------------------------------------
// Signaling callbacks (called by esp_webrtc)
// ---------------------------------------------------------------------------

int LiveWebRtcClient::SignalStart(esp_peer_signaling_cfg_t* cfg,
                                  esp_peer_signaling_handle_t* handle)
{
    if (!cfg || !cfg->extra_cfg || !handle) {
        return ESP_PEER_ERR_INVALID_ARG;
    }
    auto* self = *static_cast<LiveWebRtcClient**>(cfg->extra_cfg);
    if (!self) {
        return ESP_PEER_ERR_INVALID_ARG;
    }
    self->signal_cfg_ = *cfg;
    *handle = self;
    esp_peer_signaling_ice_info_t ice = {};
    ice.is_initiator                  = true;
    int err = cfg->on_ice_info ? cfg->on_ice_info(&ice, cfg->ctx) : ESP_PEER_ERR_NONE;
    if (err) {
        return err;
    }
    return cfg->on_connected ? cfg->on_connected(cfg->ctx) : ESP_PEER_ERR_NONE;
}

int LiveWebRtcClient::SignalSend(esp_peer_signaling_handle_t handle,
                                 esp_peer_signaling_msg_t* msg)
{
    auto* self = static_cast<LiveWebRtcClient*>(handle);
    if (!self || !msg) {
        return ESP_PEER_ERR_INVALID_ARG;
    }
    if (msg->type == ESP_PEER_SIGNALING_MSG_SDP && msg->data && msg->size > 0) {
        std::lock_guard<std::mutex> lock(self->mutex_);
        self->offer_sdp_.assign(reinterpret_cast<const char*>(msg->data),
                                static_cast<size_t>(msg->size));
        self->offer_ready_ = true;
    }
    return 0;
}

int LiveWebRtcClient::SignalStop(esp_peer_signaling_handle_t handle)
{
    (void)handle;
    return 0;
}

int LiveWebRtcClient::CustomData(esp_webrtc_custom_data_via_t via, uint8_t* data, int size,
                                 void* ctx)
{
    auto* self = static_cast<LiveWebRtcClient*>(ctx);
    if (!self || via != ESP_WEBRTC_CUSTOM_DATA_VIA_DATA_CHANNEL || !data || size <= 0) {
        return 0;
    }
    std::string text(reinterpret_cast<const char*>(data), static_cast<size_t>(size));
    auto contains = [&text](const char* token) { return text.find(token) != std::string::npos; };
    if (contains("\"session.started\"") || contains("\"session.created\"") ||
        contains("\"session.updated\"")) {
        if (!self->session_started_.exchange(true)) {
            ESP_LOGI(TAG, "GPT-Live WebRTC session started");
            LogHeap("session_started_dc");
        }
        self->SetStatusBit(kStarted);
    }
    if (contains("\"session.closed\"")) {
        self->session_closed_ = true;
    }
    if (self->on_data_) {
        self->on_data_(text.c_str(), static_cast<int>(text.size()));
    }
    return 0;
}

int LiveWebRtcClient::WebrtcEvent(esp_webrtc_event_t* event, void* ctx)
{
    auto* self = static_cast<LiveWebRtcClient*>(ctx);
    if (!self || !event) {
        return 0;
    }
    ESP_LOGI(TAG, "WebRTC transport event %d", static_cast<int>(event->type));
    LogHeap("webrtc_event");
    switch (event->type) {
        case ESP_WEBRTC_EVENT_DATA_CHANNEL_CONNECTED: {
            ESP_LOGI(TAG, "Data channel connected, creating oai-events channel");
            esp_peer_handle_t peer = nullptr;
            int err = esp_webrtc_get_peer_connection(self->rtc_, &peer);
            if (!err && peer) {
                esp_peer_data_channel_cfg_t dc = {};
                dc.type                        = ESP_PEER_DATA_CHANNEL_RELIABLE;
                dc.ordered                     = true;
                dc.label                       = const_cast<char*>("oai-events");
                err                            = esp_peer_create_data_channel(peer, &dc);
            }
            if (err) {
                self->MarkFailed("Failed to create oai-events data channel");
            }
            break;
        }
        case ESP_WEBRTC_EVENT_DATA_CHANNEL_OPENED:
            ESP_LOGI(TAG, "oai-events data channel opened");
            self->data_channel_open_ = true;
            break;
        case ESP_WEBRTC_EVENT_CONNECTED:
        case ESP_WEBRTC_EVENT_PAIRED:
            if (!self->connected_.exchange(true)) {
                ESP_LOGI(TAG, "WebRTC peer connected (event %d)", static_cast<int>(event->type));
            }
            break;
        case ESP_WEBRTC_EVENT_CONNECT_FAILED:
            self->MarkFailed("WebRTC connection failed");
            break;
        case ESP_WEBRTC_EVENT_DISCONNECTED:
        case ESP_WEBRTC_EVENT_DATA_CHANNEL_CLOSED:
        case ESP_WEBRTC_EVENT_DATA_CHANNEL_DISCONNECTED:
            ESP_LOGW(TAG, "WebRTC disconnected/closed (event %d)", static_cast<int>(event->type));
            self->data_channel_open_ = false;
            if (!self->stop_requested_.load() && !self->session_closed_.load()) {
                self->MarkFailed("WebRTC disconnected");
            }
            break;
        default:
            break;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Audio capture source / render adapter
// ---------------------------------------------------------------------------

esp_capture_err_t LiveWebRtcClient::SourceOpen(esp_capture_audio_src_if_t* source)
{
    (void)source;
    return ESP_CAPTURE_ERR_OK;
}

esp_capture_err_t LiveWebRtcClient::SourceCodecs(esp_capture_audio_src_if_t* source,
                                                 const esp_capture_format_id_t** codecs,
                                                 uint8_t* count)
{
    (void)source;
    static const esp_capture_format_id_t pcm = ESP_CAPTURE_FMT_ID_PCM;
    *codecs                                  = &pcm;
    *count                                   = 1;
    return ESP_CAPTURE_ERR_OK;
}

esp_capture_err_t LiveWebRtcClient::SourceNegotiate(esp_capture_audio_src_if_t* source,
                                                    esp_capture_audio_info_t* in,
                                                    esp_capture_audio_info_t* out)
{
    (void)source;
    if (!in || !out || in->format_id != ESP_CAPTURE_FMT_ID_PCM) {
        return ESP_CAPTURE_ERR_NOT_SUPPORTED;
    }
    esp_capture_audio_info_t info = {};
    info.format_id                = ESP_CAPTURE_FMT_ID_PCM;
    info.sample_rate              = kCaptureRate;
    info.channel                  = 1;
    info.bits_per_sample          = 16;
    *out                          = info;
    return ESP_CAPTURE_ERR_OK;
}

esp_capture_err_t LiveWebRtcClient::SourceStart(esp_capture_audio_src_if_t* source)
{
    auto* cs   = reinterpret_cast<CaptureSource*>(source);
    auto* self = cs ? cs->owner : nullptr;
    if (!self) {
        return ESP_CAPTURE_ERR_NOT_SUPPORTED;
    }
    self->capture_pts_     = 0;
    self->next_capture_us_ = 0;
    self->capture_reading_ = true;
    return ESP_CAPTURE_ERR_OK;
}

esp_capture_err_t LiveWebRtcClient::SourceRead(esp_capture_audio_src_if_t* source,
                                               esp_capture_stream_frame_t* frame)
{
    auto* cs   = reinterpret_cast<CaptureSource*>(source);
    auto* self = cs ? cs->owner : nullptr;
    if (!self || !frame || !frame->data || frame->size < 2) {
        return ESP_CAPTURE_ERR_NOT_SUPPORTED;
    }
    if (!self->capture_reading_.load()) {
        return ESP_CAPTURE_ERR_NOT_SUPPORTED;
    }
    const size_t samples = frame->size / sizeof(int16_t);

    // Software pacing: keep sending 16 kHz PCM in real time even while the mic
    // gate is closed (assistant speaking) so RTP continues with silence.
    int64_t now = esp_timer_get_time();
    if (self->next_capture_us_ == 0) {
        self->next_capture_us_ = now;
    }
    int64_t wait_us = self->next_capture_us_ - now;
    if (wait_us > 1000) {
        vTaskDelay(pdMS_TO_TICKS((wait_us + 999) / 1000));
    } else if (wait_us < -200000) {
        self->next_capture_us_ = now;
    }
    self->next_capture_us_ += static_cast<int64_t>(samples) * 1000000 / kCaptureRate;

    auto* out = reinterpret_cast<int16_t*>(frame->data);
    static bool debug_prompt_started = false;
    static size_t debug_prompt_pos   = 0;
    if (!debug_prompt_started && self->session_started_.load() && self->data_channel_open_.load()) {
        debug_prompt_started = true;
        webrtc_tracing = true;
        ESP_LOGI(TAG, "Injecting debug prompt PCM (%u samples, frame_bytes=%u, s0=%d)",
                 static_cast<unsigned>(kDebugPromptSamples), static_cast<unsigned>(frame->size),
                 static_cast<int>(kDebugPromptPcm[0]));
    }
    if (debug_prompt_started && debug_prompt_pos < kDebugPromptSamples) {
        const size_t remaining = kDebugPromptSamples - debug_prompt_pos;
        const size_t copy      = std::min(samples, remaining);
        std::memcpy(out, &kDebugPromptPcm[debug_prompt_pos], copy * sizeof(int16_t));
        if (copy < samples) {
            std::memset(out + copy, 0, (samples - copy) * sizeof(int16_t));
        }
        debug_prompt_pos += copy;
        frame->pts = self->capture_pts_ / 16;
        self->capture_pts_ += static_cast<uint32_t>(samples);
        if (debug_prompt_pos >= kDebugPromptSamples) {
            webrtc_tracing = false;
            ESP_LOGI(TAG, "Debug prompt injection finished");
        }
        return ESP_CAPTURE_ERR_OK;
    }
    size_t copied = 0;
    {
        std::lock_guard<std::mutex> lock(self->capture_mutex_);
        if (self->capture_ring_.size() > 0 && self->capture_count_ > 0) {
            copied = std::min(samples, self->capture_count_);
            size_t first = std::min(copied, self->capture_ring_.size() - self->capture_head_);
            std::memcpy(out, &self->capture_ring_[self->capture_head_], first * sizeof(int16_t));
            if (first < copied) {
                std::memcpy(out + first, &self->capture_ring_[0], (copied - first) * sizeof(int16_t));
            }
            self->capture_head_ = (self->capture_head_ + copied) % self->capture_ring_.size();
            self->capture_count_ -= copied;
        }
    }
    if (copied < samples) {
        std::memset(out + copied, 0, (samples - copied) * sizeof(int16_t));
    }
    frame->pts = self->capture_pts_ / 16;
    self->capture_pts_ += static_cast<uint32_t>(samples);
    return ESP_CAPTURE_ERR_OK;
}

esp_capture_err_t LiveWebRtcClient::SourceStop(esp_capture_audio_src_if_t* source)
{
    auto* cs   = reinterpret_cast<CaptureSource*>(source);
    auto* self = cs ? cs->owner : nullptr;
    if (self) {
        self->capture_reading_ = false;
    }
    return ESP_CAPTURE_ERR_OK;
}

void* LiveWebRtcClient::RenderInit(void* cfg, int cfg_size)
{
    (void)cfg_size;
    return cfg;
}

int LiveWebRtcClient::RenderOpen(audio_render_handle_t render,
                                 av_render_audio_frame_info_t* info)
{
    (void)render;
    if (!info || info->sample_rate != kCaptureRate || info->channel != 1 ||
        info->bits_per_sample != 16) {
        return -1;
    }
    return 0;
}

int LiveWebRtcClient::RenderWrite(audio_render_handle_t render,
                                  av_render_audio_frame_t* frame)
{
    auto* self = static_cast<LiveWebRtcClient*>(render);
    if (!self || !frame || !frame->data || frame->size < 2) {
        return 0;
    }
    const size_t samples = static_cast<size_t>(frame->size) / sizeof(int16_t);
    if (samples == 0) {
        return 0;
    }
    self->last_output_us_.store(esp_timer_get_time());
    const bool first_render = !self->have_rendered_audio_.exchange(true);
    if (first_render) {
        LogHeap("first_render_write");
    }
    self->output_started_flag_.store(true);
    const uint32_t frame_index = self->output_frames_.fetch_add(1) + 1;

    std::vector<int16_t> pcm(samples);
    std::memcpy(pcm.data(), frame->data, samples * sizeof(int16_t));
    auto& audio_svc = Application::GetInstance().GetAudioService();
    const bool psram_before = first_render && heap_caps_check_integrity(MALLOC_CAP_SPIRAM, true);
    audio_svc.PushPcmToPlaybackQueue(std::move(pcm), kCaptureRate, false);
    if (first_render) {
        const bool psram_after = heap_caps_check_integrity(MALLOC_CAP_SPIRAM, true);
        ESP_LOGI(TAG, "RenderWrite first: in=%u psram_ok=%d->%d", static_cast<unsigned>(samples),
                 static_cast<int>(psram_before), static_cast<int>(psram_after));
        ESP_LOGI(TAG, "ARender stack high-water mark: %u words",
                 static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    } else if (frame_index == 250) {
        ESP_LOGI(TAG, "ARender stack high-water mark after 250 frames: %u words",
                 static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)));
    }
    return 0;
}

int LiveWebRtcClient::RenderLatency(audio_render_handle_t render, uint32_t* latency)
{
    (void)render;
    if (latency) {
        *latency = 20;
    }
    return 0;
}

int LiveWebRtcClient::RenderInfo(audio_render_handle_t render,
                                 av_render_audio_frame_info_t* info)
{
    (void)render;
    if (!info) {
        return -1;
    }
    info->sample_rate     = kCaptureRate;
    info->channel         = 1;
    info->bits_per_sample = 16;
    return 0;
}

int LiveWebRtcClient::RenderClose(audio_render_handle_t render)
{
    (void)render;
    return 0;
}

void LiveWebRtcClient::RenderDeinit(audio_render_handle_t render) { (void)render; }

bool LiveWebRtcClient::SetupAudio()
{
    if (!InitMediaOnce()) {
        return false;
    }
    capture_source_.iface             = {};
    capture_source_.iface.open        = &LiveWebRtcClient::SourceOpen;
    capture_source_.iface.get_support_codecs = &LiveWebRtcClient::SourceCodecs;
    capture_source_.iface.negotiate_caps     = &LiveWebRtcClient::SourceNegotiate;
    capture_source_.iface.start              = &LiveWebRtcClient::SourceStart;
    capture_source_.iface.read_frame         = &LiveWebRtcClient::SourceRead;
    capture_source_.iface.abort              = &LiveWebRtcClient::SourceStop;
    capture_source_.iface.stop               = &LiveWebRtcClient::SourceStop;
    capture_source_.iface.close              = &LiveWebRtcClient::SourceStop;
    capture_source_.owner                    = this;

    esp_capture_cfg_t capture_cfg = {};
    capture_cfg.sync_mode         = ESP_CAPTURE_SYNC_MODE_AUDIO;
    capture_cfg.audio_src         = &capture_source_.iface;
    int err                       = esp_capture_open(&capture_cfg, &capture_);
    if (err) {
        ESP_LOGE(TAG, "esp_capture_open failed: %d", err);
        CleanupAudio();
        return false;
    }

    audio_render_ops_t ops = {};
    ops.init               = &LiveWebRtcClient::RenderInit;
    ops.open               = &LiveWebRtcClient::RenderOpen;
    ops.write              = &LiveWebRtcClient::RenderWrite;
    ops.get_latency        = &LiveWebRtcClient::RenderLatency;
    ops.get_frame_info     = &LiveWebRtcClient::RenderInfo;
    ops.close              = &LiveWebRtcClient::RenderClose;
    ops.deinit             = &LiveWebRtcClient::RenderDeinit;
    audio_render_cfg_t render_cfg = {};
    render_cfg.ops                = ops;
    render_cfg.cfg                = this;
    render_cfg.cfg_size           = sizeof(this);
    render_                       = audio_render_alloc_handle(&render_cfg);
    if (!render_) {
        ESP_LOGE(TAG, "audio_render_alloc_handle failed");
        CleanupAudio();
        return false;
    }

    av_render_cfg_t player_cfg = {};
    player_cfg.audio_render    = render_;
    player_cfg.audio_raw_fifo_size    = 16384;
    player_cfg.audio_render_fifo_size = 32768;
    player_cfg.allow_drop_data        = false;
    player_                           = av_render_open(&player_cfg);
    if (!player_) {
        ESP_LOGE(TAG, "av_render_open failed");
        CleanupAudio();
        return false;
    }
    av_render_audio_frame_info_t frame_info = {};
    frame_info.sample_rate                  = kCaptureRate;
    frame_info.channel                      = 1;
    frame_info.bits_per_sample              = 16;
    // av_render 1.1.0 can return WRONG_STATE after storing the fixed frame info;
    // accept that known result like stack-chan-go does.
    int fixed_err = av_render_set_fixed_frame_info(player_, &frame_info);
    if (fixed_err) {
        ESP_LOGD(TAG, "av_render_set_fixed_frame_info returned %d", fixed_err);
    }
    return true;
}

void LiveWebRtcClient::CleanupAudio()
{
    capture_reading_ = false;
    if (capture_) {
        esp_capture_close(capture_);
        capture_ = nullptr;
    }
    if (player_) {
        av_render_close(player_);
        player_ = nullptr;
    }
    if (render_) {
        audio_render_free_handle(render_);
        render_ = nullptr;
    }
    capture_source_ = {};
    capture_source_.owner = this;
}

// ---------------------------------------------------------------------------
// Signaling HTTP and transport task
// ---------------------------------------------------------------------------

bool LiveWebRtcClient::PostSessionJson(const std::string& body, std::string& response,
                                       int& status, std::string& out_error)
{
    std::string url = base_url_ + "/live/sessions";
    LogHeap("http_before_init");
    esp_http_client_config_t config = {};
    config.url                      = url.c_str();
    config.method                   = HTTP_METHOD_POST;
    config.timeout_ms               = 20000;
    config.buffer_size              = 4096;
    config.buffer_size_tx           = 2048;
    esp_http_client_handle_t client = esp_http_client_init(&config);
    if (!client) {
        out_error = "HTTP init failed";
        return false;
    }
    LogHeap("http_after_init");
    std::string auth_header = "Bearer " + api_key_;
    esp_http_client_set_header(client, "Authorization", auth_header.c_str());
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_err_t err = esp_http_client_open(client, body.size());
    if (err != ESP_OK) {
        out_error = std::string("HTTP open failed: ") + esp_err_to_name(err);
        esp_http_client_cleanup(client);
        return false;
    }
    LogHeap("http_after_open");
    size_t sent = 0;
    while (sent < body.size()) {
        int written = esp_http_client_write(client, body.data() + sent,
                                            std::min<size_t>(8192, body.size() - sent));
        if (written <= 0) {
            out_error = "HTTP write failed";
            esp_http_client_close(client);
            esp_http_client_cleanup(client);
            return false;
        }
        sent += static_cast<size_t>(written);
    }
    LogHeap("http_before_headers");
    esp_http_client_fetch_headers(client);
    status = esp_http_client_get_status_code(client);
    LogHeap("http_after_headers");
    response.clear();
    char buf[2048];
    while (true) {
        int r = esp_http_client_read(client, buf, sizeof(buf));
        if (r < 0) {
            out_error = "HTTP read failed";
            esp_http_client_close(client);
            esp_http_client_cleanup(client);
            return false;
        }
        if (r == 0) {
            break;
        }
        if (response.size() + static_cast<size_t>(r) > 256 * 1024) {
            out_error = "Live session response exceeds limit";
            esp_http_client_close(client);
            esp_http_client_cleanup(client);
            return false;
        }
        response.append(buf, r);
    }
    esp_http_client_close(client);
    esp_http_client_cleanup(client);
    if (status < 200 || status >= 300) {
        out_error = "Live session HTTP " + std::to_string(status);
        cJSON* root = cJSON_Parse(response.c_str());
        if (root) {
            cJSON* err_obj = cJSON_GetObjectItem(root, "error");
            cJSON* msg     = err_obj ? cJSON_GetObjectItem(err_obj, "message") : nullptr;
            if (cJSON_IsString(msg) && msg->valuestring) {
                out_error += ": ";
                out_error += msg->valuestring;
            }
            cJSON_Delete(root);
        }
        return false;
    }
    return true;
}

bool LiveWebRtcClient::HandleOffer(const std::string& offer_sdp)
{
    cJSON* session = cJSON_Parse(session_json_.c_str());
    if (!session) {
        MarkFailed("Invalid Live session configuration JSON");
        return false;
    }
    cJSON* root      = cJSON_CreateObject();
    cJSON* transport = cJSON_CreateObject();
    cJSON_AddStringToObject(transport, "type", "webrtc");
    cJSON_AddStringToObject(transport, "sdp", offer_sdp.c_str());
    if (!root || !transport) {
        if (root) cJSON_Delete(root);
        if (transport) cJSON_Delete(transport);
        cJSON_Delete(session);
        MarkFailed("Out of memory building Live session request");
        return false;
    }
    cJSON_AddItemToObject(root, "session", session);
    cJSON_AddItemToObject(root, "transport", transport);
    std::string body = json_to_string(root);
    cJSON_Delete(root);

    std::string response, error;
    int status = 0;
    if (!PostSessionJson(body, response, status, error)) {
        MarkFailed(error);
        return false;
    }
    cJSON* answer_root = cJSON_Parse(response.c_str());
    if (!answer_root) {
        MarkFailed("Invalid Live session response JSON");
        return false;
    }
    cJSON* answer_transport = cJSON_GetObjectItem(answer_root, "transport");
    cJSON* answer_sdp       = answer_transport ? cJSON_GetObjectItem(answer_transport, "sdp") : nullptr;
    cJSON* answer_session   = cJSON_GetObjectItem(answer_root, "session");
    cJSON* session_id       = answer_session ? cJSON_GetObjectItem(answer_session, "id") : nullptr;
    if (!cJSON_IsString(answer_sdp) || !answer_sdp->valuestring ||
        strncmp(answer_sdp->valuestring, "v=0", 3) != 0) {
        cJSON_Delete(answer_root);
        MarkFailed("Live session response has no SDP answer");
        return false;
    }
    std::string remote_sdp = answer_sdp->valuestring;
    if (cJSON_IsString(session_id) && session_id->valuestring) {
        ESP_LOGI(TAG, "GPT-Live WebRTC session created: %s", session_id->valuestring);
    }
    cJSON_Delete(answer_root);
    ESP_LOGI(TAG, "Received GPT-Live WebRTC SDP answer (%u bytes)", static_cast<unsigned>(remote_sdp.size()));

    if (!signal_cfg_.on_msg) {
        MarkFailed("WebRTC signaling callback missing");
        return false;
    }
    esp_peer_signaling_msg_t answer_msg = {};
    answer_msg.type                     = ESP_PEER_SIGNALING_MSG_SDP;
    answer_msg.data                     = reinterpret_cast<uint8_t*>(remote_sdp.data());
    answer_msg.size                     = static_cast<int>(remote_sdp.size());
    int err = signal_cfg_.on_msg(&answer_msg, signal_cfg_.ctx);
    if (err) {
        MarkFailed("Failed to apply WebRTC SDP answer");
        return false;
    }
    return true;
}

void LiveWebRtcClient::TaskEntry(void* arg)
{
    static_cast<LiveWebRtcClient*>(arg)->ControlTask();
}

void LiveWebRtcClient::ControlTask()
{
    constexpr esp_peer_signaling_impl_t kSignalingImpl = {
        .start     = &LiveWebRtcClient::SignalStart,
        .send_msg  = &LiveWebRtcClient::SignalSend,
        .stop      = &LiveWebRtcClient::SignalStop,
    };
    bool audio_ready          = false;
    int64_t next_heap_log_us  = 0;
    int64_t session_ready_us  = 0;
    bool stats_dumped         = false;
    bool debug_playback_started    = false;
    bool debug_auto_response_sent  = false;
    LogHeap("control_task_entry");
    if (!SetupAudio()) {
        MarkFailed("Audio pipeline setup failed");
        goto finish;
    }
    audio_ready = true;
    LogHeap("audio_setup_done");
    {
        peer_default_cfg_                            = {};
        peer_default_cfg_.agent_recv_timeout         = 500;
        peer_default_cfg_.ice_use_lite_mode          = false;
        peer_default_cfg_.tcp_support                = false;
        peer_default_cfg_.rtp_cfg.audio_recv_jitter.cache_size = 32768;
        peer_default_cfg_.rtp_cfg.send_pool_size     = 32768;
        peer_default_cfg_.rtp_cfg.send_queue_num     = 64;
        signal_cfg_                                  = {};

        const esp_peer_ops_t* peer_impl = esp_peer_get_default_impl();
        if (!peer_impl) {
            MarkFailed("Default WebRTC peer implementation unavailable");
            goto finish;
        }
        // esp_webrtc copies extra_cfg bytes; store the client pointer itself in
        // that copied block (same convention as stack-chan-go).
        LiveWebRtcClient* self_ptr = this;
        esp_webrtc_cfg_t cfg                          = {};
        cfg.peer_cfg.audio_info.codec                 = ESP_PEER_AUDIO_CODEC_OPUS;
        cfg.peer_cfg.audio_info.sample_rate           = kCaptureRate;
        cfg.peer_cfg.audio_info.channel               = 1;
        cfg.peer_cfg.audio_dir                        = ESP_PEER_MEDIA_DIR_SEND_RECV;
        cfg.peer_cfg.video_dir                        = ESP_PEER_MEDIA_DIR_NONE;
        cfg.peer_cfg.enable_data_channel              = true;
        cfg.peer_cfg.manual_ch_create                 = true;
        cfg.peer_cfg.no_auto_reconnect                = true;
        cfg.peer_cfg.on_custom_data                   = &LiveWebRtcClient::CustomData;
        cfg.peer_cfg.ctx                              = this;
        cfg.peer_cfg.extra_cfg                        = &peer_default_cfg_;
        cfg.peer_cfg.extra_size                       = sizeof(peer_default_cfg_);
        cfg.signaling_cfg.extra_cfg                   = &self_ptr;
        cfg.signaling_cfg.extra_size                  = sizeof(self_ptr);
        cfg.peer_impl                                 = peer_impl;
        cfg.signaling_impl                            = &kSignalingImpl;

        int err = esp_webrtc_open(&cfg, &rtc_);
        if (err) {
            ESP_LOGE(TAG, "esp_webrtc_open failed: %d", err);
            MarkFailed("esp_webrtc_open failed");
            goto finish;
        }
        LogHeap("webrtc_open");
        esp_webrtc_media_provider_t provider = {};
        provider.capture                     = capture_;
        provider.player                      = player_;
        err = esp_webrtc_set_media_provider(rtc_, &provider);
        if (err) {
            ESP_LOGE(TAG, "esp_webrtc_set_media_provider failed: %d", err);
            MarkFailed("WebRTC media provider setup failed");
            goto finish;
        }
        LogHeap("webrtc_media_provider");
        err = esp_webrtc_set_event_handler(rtc_, &LiveWebRtcClient::WebrtcEvent, this);
        if (err) {
            ESP_LOGE(TAG, "esp_webrtc_set_event_handler failed: %d", err);
            MarkFailed("WebRTC event handler setup failed");
            goto finish;
        }
        err = esp_webrtc_start(rtc_);
        if (err) {
            ESP_LOGE(TAG, "esp_webrtc_start failed: %d", err);
            MarkFailed("esp_webrtc_start failed");
            goto finish;
        }
        LogHeap("webrtc_started");
        ESP_LOGI(TAG, "WebRTC started, waiting for SDP offer");
    }

    next_heap_log_us = esp_timer_get_time() + 1000000;
    while (!stop_requested_.load()) {
        if (esp_timer_get_time() >= next_heap_log_us) {
            LogHeap("loop");
            next_heap_log_us = esp_timer_get_time() + 1000000;
        }
        if (session_started_.load()) {
            const int64_t now_us = esp_timer_get_time();
            if (session_ready_us == 0) {
                session_ready_us = now_us;
            }
            if (!stats_dumped && now_us - session_ready_us >= 5000000) {
                stats_dumped = true;
                char* stats = static_cast<char*>(
                    heap_caps_malloc(4096, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
                if (stats) {
                    vTaskGetRunTimeStats(stats);
                    ESP_LOGI(TAG, "Runtime stats (5 s after session start):\n%s", stats);
                    heap_caps_free(stats);
                }
            }
            if (!debug_playback_started && data_channel_open_.load()) {
                debug_playback_started = true;
                BaseType_t created = xTaskCreatePinnedToCoreWithCaps(
                    [](void* arg) {
                        (void)arg;
                        vTaskDelay(pdMS_TO_TICKS(1000));
                        auto& audio_svc = Application::GetInstance().GetAudioService();
                        audio_svc.SetLivePlaybackMode(true);
                        ESP_LOGI(TAG, "Debug local playback start");
                        constexpr size_t kChunk = 320;  // 20 ms @ 16 kHz
                        size_t pos = 0;
                        while (pos < kDebugPromptSamples) {
                            std::vector<int16_t> pcm(kChunk, 0);
                            const size_t n = std::min(kChunk, kDebugPromptSamples - pos);
                            std::memcpy(pcm.data(), &kDebugPromptPcm[pos], n * sizeof(int16_t));
                            pos += n;
                            audio_svc.PushPcmToPlaybackQueue(std::move(pcm), 16000, false);
                            vTaskDelay(pdMS_TO_TICKS(20));
                        }
                        for (int i = 0; i < 10; ++i) {
                            std::vector<int16_t> pcm(384, 0);
                            audio_svc.PushPcmToPlaybackQueue(std::move(pcm), 16000, false);
                            vTaskDelay(pdMS_TO_TICKS(20));
                        }
                        ESP_LOGI(TAG, "Debug local playback finished");
                        vTaskDelete(nullptr);
                    },
                    "dbg_play", 8192, nullptr, 9, nullptr, 1,
                    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
                ESP_LOGI(TAG, "Debug playback task created=%d", static_cast<int>(created));
            }
            if (!debug_auto_response_sent && now_us - session_ready_us >= 8000000) {
                debug_auto_response_sent = true;
                ESP_LOGI(TAG, "Sending debug response.create");
                SendJson(R"({"type":"response.create","event_id":"debug_auto"})");
            }
        }
        std::string offer;
        bool has_offer = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (offer_ready_) {
                offer.swap(offer_sdp_);
                offer_ready_ = false;
                has_offer    = true;
            }
        }
        if (has_offer) {
            ESP_LOGI(TAG, "SDP offer ready (%u bytes), creating GPT-Live WebRTC session",
                     static_cast<unsigned>(offer.size()));
            LogHeap("before_handle_offer");
            if (!HandleOffer(offer)) {
                break;
            }
            LogHeap("after_handle_offer");
        }
        if (data_channel_open_.load() && rtc_) {
            std::vector<OutgoingMessage> messages;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                messages.swap(outgoing_);
                outgoing_bytes_ = 0;
            }
            for (auto& message : messages) {
                int err = esp_webrtc_send_custom_data(
                    rtc_, ESP_WEBRTC_CUSTOM_DATA_VIA_DATA_CHANNEL,
                    reinterpret_cast<uint8_t*>(message.text.data()),
                    static_cast<int>(message.text.size()));
                if (err) {
                    ESP_LOGW(TAG, "Failed to send WebRTC control message: %d", err);
                    break;
                }
            }
        }
        if (failed_.load() && !session_started_.load()) {
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }

finish:
    if (rtc_ && session_started_.load() && !session_closed_.load() && data_channel_open_.load()) {
        static const char kClose[] = "{\"type\":\"session.close\"}";
        esp_webrtc_send_custom_data(rtc_, ESP_WEBRTC_CUSTOM_DATA_VIA_DATA_CHANNEL,
                                    reinterpret_cast<uint8_t*>(const_cast<char*>(kClose)),
                                    sizeof(kClose) - 1);
        vTaskDelay(pdMS_TO_TICKS(200));
    }
    if (rtc_) {
        esp_webrtc_close(rtc_);
        rtc_ = nullptr;
    }
    if (audio_ready) {
        CleanupAudio();
    }
    running_     = false;
    task_        = nullptr;
    task_exited_ = true;
    SetStatusBit(kStopped);
    vTaskDelete(nullptr);
}
