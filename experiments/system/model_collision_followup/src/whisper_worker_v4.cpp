// v4 = whisper_worker.cpp + abort of in-flight partial decodes when a final is pending (see final_pending).
// Resident whisper.cpp ASR worker (model loaded once).
// Listens on a Unix domain socket; one client connection at a time (the VAD/ASR gateway).
// Client -> worker messages: 16-byte header {u32 type, u32 utt_id, u32 seq, u32 n} + payload
//   type 1 AUDIO  : n int16 mono 16 kHz samples appended to utterance utt_id (first AUDIO starts it)
//   type 2 END    : utterance finished -> final decode of the whole buffer
//   type 3 CANCEL : drop utterance (no final)
// Worker -> client: one JSON object per line:
//   {"type":"start","utt":..,"t":mono}  first audio of an utterance received
//   {"type":"partial"|"final","utt":..,"audio_sec":..,"t_dec_start":..,"t_dec_end":..,"text":".."}
// Timestamps are CLOCK_MONOTONIC seconds (same clock as Python time.monotonic()).
// Partial: decoded when >= partial_step seconds of new audio arrived and the decoder is idle (skipped otherwise);
// only the newest utterance gets partials, over its last partial_window seconds. Finals have priority.
// audio_ctx is scaled to the audio length (whisper.cpp stream-example technique) unless disabled.
// usage: whisper_worker <model> <socket> [threads=4] [partial_step_s=1.0] [partial_window_s=8] [scale_audio_ctx=1]
#include "whisper.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <time.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static double mono() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

struct Utt { uint32_t id; std::vector<float> pcm; size_t decoded_upto = 0; bool ended = false; bool cancelled = false; };

static std::mutex mu;
static std::condition_variable cv;
static std::deque<Utt> utts;          // active utterances in arrival order
static std::atomic<bool> running{true};
// v4: a running partial decode is aborted as soon as a final becomes pending (whisper abort_callback)
static std::atomic<bool> final_pending{false};
static std::atomic<int> partial_aborts{0};
static bool abort_partial_cb(void *) { return final_pending.load(); }
static int client_fd = -1;
static std::mutex out_mu;

static void send_line(const std::string &s) {
    std::lock_guard<std::mutex> lk(out_mu);
    if (client_fd < 0) return;
    std::string l = s + "\n";
    size_t off = 0;
    while (off < l.size()) { ssize_t w = write(client_fd, l.data() + off, l.size() - off); if (w <= 0) return; off += w; }
}

static std::string jesc(const std::string &s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if (c == '\n') o += ' '; else o += c; }
    return o;
}

static bool read_full(int fd, void *buf, size_t n) {
    char *p = (char *)buf;
    while (n) { ssize_t r = read(fd, p, n); if (r <= 0) return false; p += r; n -= r; }
    return true;
}

static double g_partial_window = 8.0;   // partial: decode only the last N seconds
static bool g_scale_ctx = true;         // shrink the encoder context to the audio length (stream-example style)
static int g_ctx_min = 0;               // lower bound for the scaled encoder context (frames, 1500 = 30 s)

static void decoder(whisper_context *ctx, int threads, double partial_step) {
    while (running) {
        uint32_t id; std::vector<float> pcm; bool final_ = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(20));
            // drop cancelled utterances
            while (!utts.empty() && utts.front().cancelled) utts.pop_front();
            if (utts.empty()) continue;
            // finals first: any ended utterance is decoded before partials of a newer one
            Utt *pick = nullptr;
            for (auto &x : utts) if (x.ended && !x.cancelled) { pick = &x; break; }
            if (pick) { final_ = true; }
            else {
                pick = &utts.back();          // partial only for the newest (currently spoken) utterance
                if (pick->pcm.size() - pick->decoded_upto < (size_t)(partial_step * 16000)) continue;
            }
            id = pick->id;
            size_t from = 0;
            if (!final_ && pick->pcm.size() > (size_t)(g_partial_window * 16000)) from = pick->pcm.size() - (size_t)(g_partial_window * 16000);
            pcm.assign(pick->pcm.begin() + from, pick->pcm.end());
            pick->decoded_upto = pick->pcm.size();
            if (final_) for (auto it = utts.begin(); it != utts.end(); ++it) if (it->id == id) { utts.erase(it); break; }
        }
        whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        wp.language = "ko"; wp.n_threads = threads; wp.no_context = true; wp.single_segment = !final_;
        // encoder context: 1500 frames = 30 s; use the audio length (+64 frames margin) when shorter
        if (g_scale_ctx) {
            int ctxn = (int)(pcm.size() / 16000.0 * 50) + 64;
            if (ctxn < g_ctx_min) ctxn = g_ctx_min;
            wp.audio_ctx = ctxn < 1500 ? ctxn : 0;
        }
        // bounded decode time for a real-time worker: single greedy pass (no temperature fallback re-decodes),
        // token budget proportional to audio length, no timestamps, suppress non-speech tokens
        wp.temperature_inc = 0.0f;
        wp.no_timestamps = true;
        wp.suppress_nst = true;
        wp.max_tokens = (int)(pcm.size() / 16000.0 * 8) + 16;
        wp.print_progress = false; wp.print_realtime = false; wp.print_timestamps = false; wp.print_special = false;
        double t0 = mono();
        if (!final_) { wp.abort_callback = abort_partial_cb; wp.abort_callback_user_data = nullptr; }
        int rc = whisper_full(ctx, wp, pcm.data(), (int)pcm.size());
        if (final_) {
            std::lock_guard<std::mutex> lk(mu);
            bool more = false;
            for (auto &x : utts) if (x.ended && !x.cancelled) more = true;
            final_pending = more;
        } else if (rc != 0 && final_pending) {
            partial_aborts++;
            char s[160]; snprintf(s, sizeof s, "{\"type\":\"partial_aborted\",\"utt\":%u,\"t\":%.6f,\"aborts\":%d}", id, mono(), partial_aborts.load());
            send_line(s);
            continue;
        }
        double t1 = mono();
        std::string text;
        if (rc == 0) for (int i = 0; i < whisper_full_n_segments(ctx); ++i) text += whisper_full_get_segment_text(ctx, i);
        char head[256];
        snprintf(head, sizeof head, "{\"type\":\"%s\",\"utt\":%u,\"audio_sec\":%.3f,\"t_dec_start\":%.6f,\"t_dec_end\":%.6f,\"rc\":%d,\"text\":\"",
                 final_ ? "final" : "partial", id, pcm.size() / 16000.0, t0, t1, rc);
        send_line(std::string(head) + jesc(text) + "\"}");
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <model> <socket_path> [threads=4] [partial_step_s=1.0]\n", argv[0]); return 2; }
    const char *model = argv[1], *path = argv[2];
    int threads = argc > 3 ? atoi(argv[3]) : 4;
    double partial_step = argc > 4 ? atof(argv[4]) : 1.0;
    if (argc > 5) g_partial_window = atof(argv[5]);
    if (argc > 6) g_scale_ctx = atoi(argv[6]) != 0;
    if (argc > 7) g_ctx_min = atoi(argv[7]);
    fprintf(stderr, "{\"event\":\"config\",\"threads\":%d,\"partial_step\":%.2f,\"partial_window\":%.1f,\"scale_audio_ctx\":%d,\"ctx_min\":%d}\n",
            threads, partial_step, g_partial_window, (int)g_scale_ctx, g_ctx_min);
    double t0 = mono();
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(model, cp);
    if (!ctx) { fprintf(stderr, "model load failed\n"); return 1; }
    fprintf(stderr, "{\"event\":\"model_loaded\",\"load_sec\":%.3f,\"t\":%.6f}\n", mono() - t0, mono());
    std::thread dec(decoder, ctx, threads, partial_step);

    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{}; addr.sun_family = AF_UNIX; strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    unlink(path);
    if (bind(sfd, (sockaddr *)&addr, sizeof addr) < 0 || listen(sfd, 1) < 0) { perror("bind/listen"); return 1; }
    fprintf(stderr, "{\"event\":\"listening\",\"path\":\"%s\"}\n", path);
    while (running) {
        int fd = accept(sfd, nullptr, nullptr);
        if (fd < 0) continue;
        { std::lock_guard<std::mutex> lk(out_mu); client_fd = fd; }
        uint32_t h[4];
        std::vector<int16_t> buf;
        while (read_full(fd, h, sizeof h)) {
            uint32_t type = h[0], id = h[1], n = h[3];
            buf.resize(n);
            if (n && !read_full(fd, buf.data(), n * 2)) break;
            std::lock_guard<std::mutex> lk(mu);
            Utt *u = nullptr;
            for (auto &x : utts) if (x.id == id) u = &x;
            if (type == 1) {
                if (!u) { utts.push_back(Utt{id}); u = &utts.back();
                          char s[128]; snprintf(s, sizeof s, "{\"type\":\"start\",\"utt\":%u,\"t\":%.6f}", id, mono()); send_line(s); }
                for (uint32_t i = 0; i < n; ++i) u->pcm.push_back(buf[i] / 32768.0f);
            } else if (type == 2 && u) { u->ended = true; final_pending = true;
            } else if (type == 3 && u) { u->cancelled = true; }
            cv.notify_one();
        }
        { std::lock_guard<std::mutex> lk(out_mu); close(fd); client_fd = -1; }
    }
    running = false; dec.join(); whisper_free(ctx);
    return 0;
}
