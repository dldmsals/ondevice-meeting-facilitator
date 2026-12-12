# Environment Info — RUBIK Pi 3

Collected: 2026-10-04 (Phase 1, before any installation). All values are measured on the board unless marked otherwise.

## Board / OS
| Item | Value |
|---|---|
| Kernel | `Linux ubuntu 6.8.0-1080-qcom #85-Ubuntu SMP PREEMPT_DYNAMIC aarch64` |
| OS | Ubuntu 24.04.5 LTS (noble) |
| CPU | 8 cores: CPU0-3 Cortex-A55 (max 1958 MHz), CPU4-6 Cortex-A78 (max 2400 MHz), CPU7 Cortex-A78 (max 2707 MHz) — from `lscpu -e` |
| RAM | MemTotal 7,464,028 kB (7.1 GiB visible); MemAvailable at idle 6,813,088 kB |
| Swap | none (`swapon --show` empty, SwapTotal 0) |
| Storage | `/` 112G, 10G used, 98G available |
| Cooling | small fan (user-reported) |
| Thermal zones | 42 zones; relevant: cpu0..cpu11-thermal, cpuss0/1, gpuss0/1, nspss0/1 (HTP), ddr-thermal, sdm-skin. Idle ~38-41 °C |
| Toolchain | Python 3.12.3, cmake 3.28.3, gcc/g++ 13.3.0, git, make, ninja, ffmpeg, tmux, sysstat(pidstat), jq, /usr/bin/time, python3-venv, pip3 — all pre-installed |

## Qualcomm AI runtime (pre-installed, not modified)
| Component | Version / path |
|---|---|
| QAIRT / QNN / SNPE | 2.46.0 (`qairt-libs`, `qairt-tools`, `qnn-tools`, `snpe-tools`, `libqnn-dev`, `libsnpe1`, `qairt-dsp-binaries`) |
| QNN backends | `/usr/lib/libQnnHtp.so`, `libQnnGpu.so`, `libQnnCpu.so`, `libQnnDsp.so`, HTP V68 stub/skel |
| HTP check | `qnn-platform-validator --backend dsp`: Hexagon V68, Unit Test **Passed** |
| TFLite | `libtensorflow-lite-c-qcom2` 2.16.1, `/usr/bin/benchmark_model` (supports `--external_delegate_path`) |
| QNN TFLite delegate | `/usr/lib/libQnnTFLiteDelegate.so` |
| QNN tools | qnn-net-run, qnn-profile-viewer, qnn-throughput-net-run, qnn-context-binary-generator, snpe-net-run |
| Model converters | not installed on board (no qairt-converter / qnn-onnx-converter) |
| Python TFLite | `tflite_runtime` not installed in system Python |
| Device nodes | `/dev/kgsl-3d0` (group video; user is in video), `/dev/fastrpc-cdsp` (crw-rw-r--) |

## GPU
| Item | Value |
|---|---|
| GPU | Qualcomm Adreno 643, OpenCL 3.0, driver build 0855.3 (`qcom-adreno1 1.855.3`) |
| OpenCL | `/usr/lib/aarch64-linux-gnu/libOpenCL.so.1`, `libOpenCL_adreno.so.1` |
| Utilization readable | yes: `/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage`, `gpuclk` (idle: 0 %, 315 MHz) |
| HTP utilization | no sysfs counter found; `/sys/kernel/debug` not readable → **not_available** |

## Existing Qwen environment (preserved, read-only)
| Item | Value |
|---|---|
| Runtime | llama.cpp, build `6362 (f6da8cb86)`, commit 2025-09-03, at `~/dev/llm/llama.cpp` |
| Build config | `GGML_OPENCL=ON`, `GGML_OPENCL_USE_ADRENO_KERNELS=ON`, `GGML_VULKAN=OFF`, `GGML_NATIVE=ON`, Release |
| Binaries | `~/dev/llm/llama.cpp/build/bin/llama-server`, `llama-cli`, `llama-bench`, ... |
| Model | `~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf`, 1,066,227,232 bytes, sha256 `dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb`, source: HF `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (from shell history) |
| Previous run command (from `~/full_run.log`) | `llama-server -m ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf --port 8080 --host 127.0.0.1 -ngl 99 -c 4096` |
| Previous benchmark script | `~/bench_moderator.py` (HTTP client to llama-server) |
| Backend (verified from previous `~/full/llama-server.log`) | `using device GPUOpenCL (QUALCOMM Adreno(TM) 643)`, `offloaded 29/29 layers to GPU`, OpenCL model buffer 885.97 MiB, CPU_Mapped 125.19 MiB, OpenCL KV 112 MiB (n_ctx 4096), OpenCL compute 302.75 MiB; CPU threads n_threads=8 |
| Previous results (old log, not this study) | 5-turn prompt 277 tok: TTFT 4.545 s, gen 9.4 tok/s; 600 s soak temp up to 73.3 °C |
| Other | `~/llama-npu/` contains Genie (HTP) runtime files for a Llama 3.2 1B config — unrelated, untouched |
| Running services | no llama/qwen/AI services or processes running; no crontab; `weston-autostart.service` failed (unrelated) |

Qwen standalone (E1-Qwen, 5 min, measured in this study): llama-server RSS 424 MB; system memory used 706 MB (idle) -> 2,606 MB peak (MemAvailable min 4,683 MB); max temperature GPU 79.5 C, CPU 69.7 C; GPU busy avg 96.6 %.

## Risks noted
- No swap: memory exhaustion leads directly to OOM kill.
- llama.cpp uses 8 CPU threads by default; with GPU offload most work is on GPU, but CPU threads may still contend with Whisper.
- Previous run already shows Qwen 5-turn E2E ≈ 4.9 s, close to the 5 s realistic request period.
- HTP utilization cannot be read directly; HTP backend must be verified via QNN delegate logs/profiling.
- No on-board QNN model converters; HTP models must come as pre-quantized TFLite (QNN TFLite delegate) or be converted another way.

## Installed by this study (all inside `~/rubik-model-collision`, system packages: only the dev packages listed below (sudo apt, user-approved 2026-10-05))
| Item | Version / source | Location |
|---|---|---|
| Runtime venv `.venv` | numpy, pyarrow, pillow, sherpa-onnx 1.13.8 | `.venv/` |
| Conversion venv `.venv-convert` | tensorflow 2.21, tf-keras 2.21, transformers <5, torch (CPU) | `.venv-convert/` (used once for KoELECTRA conversion) |
| whisper.cpp | ggml-org/whisper.cpp commit 60c0be6 (2026-10-02), CPU-only build (`GGML_NATIVE=ON`) | `models/whisper.cpp/` |
| aihubshell | AI Hub CLI v0.6 (dataset listing only, nothing downloaded) | `tools/aihubshell` |
| MeloTTS | first attempt blocked (fugashi/MeCab); after user-approved `sudo apt install libmecab-dev` (2026-10-05) installed with relaxed pins (`--no-deps`, transformers 4.57.6, torch 2.14.1+cpu), see report §24 | `.venv-melo/`, `models/hf_cache/`, `~/nltk_data` |
| ODAS | introlab/odas bcb8454 built after user-approved `sudo apt install libfftw3-dev libconfig-dev libasound2-dev` + `libpulse-dev` (2026-10-05) | `models/odas/` |

Model files, sizes and sha256: `results/model_checksums.txt`.
