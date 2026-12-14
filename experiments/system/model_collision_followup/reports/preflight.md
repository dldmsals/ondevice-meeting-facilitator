# Preflight — RUBIK Pi 3 follow-up validation

Checked: 2026-10-05 06:12 UTC (board time), before any follow-up experiment.
The parent project `~/rubik-model-collision` is used read-only. Everything new is under `~/rubik-model-collision-followup`.

## 1. Existing results (reused, not re-measured)

| File | Status |
|---|---|
| `~/rubik-model-collision/results/analysis.md` | present (36,544 B) |
| `~/rubik-model-collision/results/summary.json` | present (110,615 B) |
| `~/rubik-model-collision/report/model_collision_summary.csv` | present (11,631 B) |
| `~/rubik-model-collision/report/environment_info.md` | present (5,660 B) |
| `~/rubik-model-collision/report/model_collision_report.md` | present |

Reused facts:
- Qwen OpenCL GPU 29/29 layers
- HTP delegation: Face Detection 115/115, Landmark 106/106, KoELECTRA 540/540
- E5/E7 OOM, swap and crash all 0
- Whisper base single-run RTF: 0.209 pinned to A78, 0.763 pinned to A55
- VITS TTS single-run figures

## 2. Existing models and binaries

| Item | Path | Status |
|---|---|---|
| Qwen model | `~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf` | present, 1,066,227,232 B (unchanged) |
| llama-server | `~/dev/llm/llama.cpp/build/bin/llama-server` | present, commit `f6da8cb86`, working tree clean |
| Whisper base | `models/whisper_models/ggml-base-q5_1.bin` | present |
| libwhisper | `models/whisper.cpp/build/bin/libwhisper.so` | present (linked by the follow-up worker, not rebuilt) |
| Face detector | w8a8 and float TFLite | present |
| Face landmark | w8a8 TFLite | present |
| KoELECTRA | `koelectra_small_seq128_int8.tflite` | present |
| VITS TTS | `ko_KO-kss_low.onnx` | present |
| ODAS | `models/odas/build/bin/odaslive` | present (see §6: JSON output defect) |
| Video / speech / AVA annotations | `meeting_faces_60s.mp4`, `zeroth_test.parquet`, `data/raw/ava_as` | present |

Backends were not re-verified: no driver, SDK or runtime changed since the parent study.

## 3. Qwen wrapper

The parent wrapper (`scripts/run_qwen_benchmark.sh`) and the follow-up pipeline both launch the same binary with the same
arguments (`-ngl 99 -c 4096`), on ports 8090/8091/8092. A server on port 8091 loaded and answered in the follow-up smoke test.
Its log shows `cancel_tasks: cancel task` and `stop processing` lines, so request-level cancellation exists in this build.

## 4. Idle state

| Item | Value |
|---|---|
| MemAvailable | 6,724,464 kB |
| Temperatures | cpu0 56.4 °C, cpu4 56.4 °C, cpu7 56.1 °C, gpuss0 53.9 °C, nspss0 52.7 °C, ddr 56.2 °C (2 minutes after the extended runs) |
| Load average | 0.81 / 5.16 / 7.97 |
| Running benchmark processes | none |
| Disk | `/` 112G, used 19G, 89G free |

## 5. Dependencies

| Item | Status |
|---|---|
| ODAS build deps | `libfftw3-dev libconfig-dev libasound2-dev libpulse-dev` installed earlier with user approval. **No new sudo or apt needed.** |
| WebRTC VAD | `webrtcvad-wheels 2.0.14.post1` (cp312 aarch64 wheel), in the follow-up venv |
| pyroomacoustics | 0.10.1 (cp312 aarch64 wheel), in the follow-up venv |
| sherpa-onnx | 1.13.8, in the follow-up venv (VITS TTS) |
| whisper.cpp server / stream | `examples/server` exists but is not built. It keeps the model resident but has no partial results. `examples/stream` needs SDL2, and `libsdl2-dev` is not installed. A dedicated resident worker (`src/whisper_worker.cpp`) is built against the existing `libwhisper.so` instead. |
| llama-server JSON constraints | `--json-schema` / `response_format` with `schema` supported (server README of this build) |

## 6. Issue found during preflight: ODAS JSON output

The parent ODAS build prints only `}` lines for tracked/potential JSON on this system. Every sink formats with
`sprintf(obj->buffer, "%s...", obj->buffer, ...)`, an overlapping source and destination, which is undefined behaviour.
The parent study's ODAS CPU-load numbers are still valid, but its DoA output was never actually produced; the parent
report §24.4 was corrected.

For the follow-up:
- The source was copied to `models/odas_fixed` and only these sprintf calls were rewritten to append at `buffer+strlen(buffer)`.
  The patch is `configs/odas_sprintf_fix.patch`.
- The copy was rebuilt. The original build is untouched.
- Verified: 10 s of scenario audio gave 1,251 JSON frames (125/s, one per 8 ms hop), 993 of them with an active track.
  The first talker at 45° was tracked at (x 0.62, y 0.56), about 42°.

## 7. Plan

| Step | What | Notes |
|---|---|---|
| Data | 4-channel scenario (pyroomacoustics, `simulated_default_geometry` r = 35 mm) | single, 1-3 s overlap, 0.3-1 s rapid succession, ≥30 s long, noise-only, during-Qwen and during-TTS tags |
| VAD | WebRTC VAD mode 2, 20 ms, 1 s pre-roll ring | |
| Resident Whisper | C++ worker on Unix socket, model loaded once, partial + final | |
| ODAS + Whisper | 10 min × 3 | |
| Affinity | C0 / C1 / C2, 5 min × 3 each | |
| Qwen | prompt sizes ×10 each; event-driven 120 s vs 30 s; cancellation ≥20 | |
| TTS barge-in | ≥20 trials | software gating simulation |
| Detector selection | AVA frames ≥200 | |
| Handoff / IPC traces and 30-minute integration | | |
| 3-hour soak | only after approval | |
