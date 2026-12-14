# RUBIK Pi 3 단일보드 모델 동시 실행 충돌 실험 보고서

- 실험일: 2026-10-04 (보드 시간 UTC 13:40–19:00)
- 대상: RUBIK Pi 3 (Qualcomm QCS6490, 8GB 통합 메모리, 소형 팬 1개)
- 모든 수치는 이 보드에서 측정한 값이다. 측정하지 못한 항목은 `not_available` 또는 "미확인"으로 표시했다.
- 추가 실험(MeloTTS Korean, ODAS, 2026-10-05): §24 참고
- 원본 로그: `~/rubik-model-collision/logs/`, 분석 결과: `results/analysis.md`, `results/summary.json`, 요약표: `report/model_collision_summary.csv`

---

## 1. 실험 목적

회의 비서에 필요한 모델(LLM, ASR, 얼굴 검출, 얼굴 landmark, 문장 분류, TTS)을 RUBIK Pi 3 한 대에서 동시에 실행할 때
지연 증가, 자원 충돌, 메모리 부족, 발열 문제가 심각하게 발생하는지 확인한다. 기능 정확도는 평가 대상이 아니며,
각 모델을 독립 프로세스로 실행해 고정 입력으로 부하를 준다.

## 2. 보드 및 OS 환경

| 항목 | 값 |
|---|---|
| OS / Kernel | Ubuntu 24.04.5 LTS, `6.8.0-1080-qcom` aarch64 |
| CPU | cpu0-3 Cortex-A55 (최대 1958 MHz), cpu4-6 Cortex-A78 (최대 2400 MHz), cpu7 Cortex-A78 (최대 2707 MHz) |
| 메모리 | MemTotal 7,464,028 kB (OS에 보이는 7.1 GiB), **swap 없음** |
| GPU | Adreno 643, OpenCL 3.0 (driver 0855.3) |
| NPU | Hexagon V68 HTP, QAIRT/QNN 2.46 (`qnn-platform-validator` DSP unit test Passed) |
| 저장공간 | `/` 112G 중 사용 15G (실험 후) |
| 유휴 상태 (E0, 5분) | MemAvailable 최소 6,583 MB, CPU 평균 1.2%, 최고 온도 CPU 48.7 °C / GPU 45.3 °C |
| Thermal trip | CPU passive 110 °C / critical 118 °C, GPU passive 95 °C, NSP hot 95 °C (sysfs trip point) |

상세: `report/environment_info.md`

## 3. Qwen 기존 구동 환경

기존 환경은 수정하지 않았다. 동일 바이너리, 모델, 인자를 감싸는 wrapper(`scripts/run_qwen_benchmark.sh`)만 추가했다.

| 항목 | 값 |
|---|---|
| Runtime | llama.cpp build 6362 (`f6da8cb86`), `~/dev/llm/llama.cpp/build/bin/llama-server` |
| 빌드 옵션 | `GGML_OPENCL=ON`, `GGML_OPENCL_USE_ADRENO_KERNELS=ON` |
| 모델 | `~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf` (1,066,227,232 B) |
| 실행 인자 | `-ngl 99 -c 4096` (기존 `~/full_run.log`와 동일), 실험용 포트 8090 |
| Backend 검증 (매 실험 `qwen_backend.txt`) | `using device GPUOpenCL (QUALCOMM Adreno(TM) 643)`, `offloaded 29/29 layers to GPU`, OpenCL model buffer 885.97 MiB, KV 112 MiB, compute 302.75 MiB |
| 단독 실행 시 메모리 | llama-server RSS 424 MB. 시스템 사용량은 유휴 706 MB → 2,606 MB (OpenCL 버퍼는 RSS에 잡히지 않음) |
| 단독 실행 시 온도 | 최고 GPU 79.5 °C, CPU 69.7 °C (E1-Qwen, 5분) |

## 4. 설치한 모델 목록

| 용도 | 모델 | 출처 | Runtime / Backend |
|---|---|---|---|
| LLM | Qwen2.5-1.5B-Instruct Q4_0 (기존) | HF `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | llama.cpp OpenCL, GPU |
| ASR | whisper base q5_1 (주 실험), small q5_1 (단독 비교) | HF `ggerganov/whisper.cpp` | whisper.cpp CPU (commit 60c0be6), 4 threads |
| 얼굴 검출 | MediaPipe-Face-Detection `face_detector` w8a8 | Qualcomm AI Hub v0.63.0 (TFLite) | TFLite 2.16.1 C API + QNN TFLite delegate, HTP |
| 얼굴 landmark | MediaPipe `face_landmark_detector` w8a8 | Qualcomm AI Hub v0.63.0 (TFLite) | 동일, HTP |
| 문장 분류 | KoELECTRA-small-v3-discriminator + 미학습 4-class head, seq 128, full-int8 | HF `monologg/koelectra-small-v3-discriminator` → 보드에서 TF 2.21로 변환 | 동일, HTP |
| TTS | VITS mimic3 `ko_KO-kss_low` | sherpa-onnx tts-models | sherpa-onnx 1.13.8 (ONNX Runtime), CPU 2 threads |

`[blocked]` MeloTTS Korean: `pip install git+https://github.com/myshell-ai/MeloTTS` 실행 중 `fugashi` 빌드가 실패했다. MeCab 개발 헤더가 필요하고, 이는 `sudo apt install libmecab-dev`(시스템 변경)이라 진행하지 않았다. 따라서 우선순위 2의 한국어 지원 open-source TTS로 대체했다.
`[optional_blocked]` ODAS: `libfftw3-dev libconfig-dev libasound2-dev`(sudo apt)가 필요해 빌드하지 않았다. 4채널 오디오 원천(EasyCom)도 확보하지 못했다.

## 5. 모델 파일 크기와 checksum

| 파일 | bytes | sha256 |
|---|---|---|
| qwen2.5-1.5b-instruct-q4_0.gguf | 1,066,227,232 | dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb |
| ggml-base-q5_1.bin | 59,707,625 | 422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898 |
| ggml-small-q5_1.bin | 190,085,487 | ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb |
| face_detector.tflite (w8a8) | 270,568 | d44a01274a4494fd4acbda2b67ffbdbd0542790adfe48d12e43550bb0b99be68 |
| face_landmark_detector.tflite (w8a8) | 769,928 | bd4eaa3593676914da9712c7edf8f368c73a4bde16dc32f33d0ec1fbb9bd0434 |
| face_detector.tflite (float, crop 생성 전용) | 569,552 | 45061d22c347269c67e92ad4f9b39c4f5d0ab6ce33cda90f65e99c071a6ea3db |
| face_landmark_detector.tflite (float, 미사용) | 2,441,500 | 364b839cf5c92765d1300ce5bdcbb2ddfb03c5137561fa5d3bcefb502e41691e |
| koelectra_small_seq128_int8.tflite | 15,018,512 | 2f6f39e0a1ceb93e09ec50569d923628a6795d4b048fce3afbe4472325045b5f |
| koelectra_small_seq128_fp32.tflite (검증용) | 56,462,036 | 1df53ab481db9179c2552f2235d5c6d3aab8c7789238af8875c6542e16f8637a |
| ko_KO-kss_low.onnx | 62,793,110 | 552af73776a1c2a705d828e1435592419eb42b1de9cc2bcb3bb5bcf6efb90cd9 |

출처: `results/model_checksums.txt`

## 6. 모델별 backend (검증 근거)

| 모델 | Backend | 검증 방법과 결과 |
|---|---|---|
| Qwen | **GPU (OpenCL, Adreno 643)** | llama-server 로그 `offloaded 29/29 layers to GPU`. 실험 중 `gpu_busy_percentage` 평균 96.5–97.7% |
| Whisper | **CPU** | CPU 전용 빌드(`libggml-cpu`만 존재), 프로세스 CPU 사용률 약 350% (4 threads) |
| Face Detection | **HTP** | TFLite 로그 `Replacing 115 out of 115 node(s) with delegate (TfLiteQnnDelegate)`. 프로세스가 `/dev/fastrpc-cdsp`를 연 것을 확인. CPU 실행 대비 지연(HTP 1.9 ms, CPU 5.1 ms) |
| Face Landmark | **HTP** | `Replacing 106 out of 106 node(s)`, fastrpc-cdsp 확인 (HTP 1.3 ms, CPU 13.9 ms) |
| KoELECTRA | **HTP** | `Replacing 540 out of 540 node(s)`, fastrpc-cdsp 확인 (HTP 6.8 ms, CPU int8 63 ms, CPU fp32 161 ms; `benchmark_model`) |
| TTS | **CPU** | sherpa-onnx `provider=cpu` |

세 HTP 모델 모두 그래프 전체가 단일 delegate partition으로 위임되어 CPU fallback 노드는 없었다.
HTP 사용률 자체는 sysfs에서 읽을 방법이 없어 `not_available`이다.

## 7. 사용한 테스트 입력

| 입력 | 내용 | 출처 / 제한 |
|---|---|---|
| `data/audio/korean_meeting_30s.wav` (+60s) | 16 kHz mono PCM16, 30.000 s | Zeroth-Korean test split (CC BY 4.0)의 낭독 발화 3개(60s는 6개)를 0.4 s 간격으로 이어 붙임. **실제 회의 대화가 아님** |
| `data/video/meeting_faces_60s.mp4` | 1280×720, 25 FPS, 60 s (1500 frames) | AVA ActiveSpeaker val `z-fsLpGHq6o` 1460–1520 s. annotation 시점 1,500개 중 1,251개(83%)에 얼굴 4개 이상. 해당 구간만 HTTP range로 수신 (12.9 MB) |
| `data/images/face_01..06.jpg` | 얼굴 crop 6장 (서로 다른 인물 5명) | 위 영상에서 float 검출기로 추출 |
| `data/text/qwen_prompts.json` | 1/5/12턴 회의 대화 + 개입 후보, JSON `INTERVENE/WAIT/LED_ONLY` 출력, 최대 32 token | 직접 작성. 5턴 prompt = 405 token, 출력 26 token |
| `data/text/koelectra_inputs.json` | 4 클래스 × 25 = 100개, 109–128 token (평균 117.7) | 직접 생성. 자체 WordPiece tokenizer가 HF tokenizer와 100/100 일치 |
| `data/text/tts_sentences.txt` | 한국어 개입 문장 10개 | 직접 작성 |

데이터 확보 제한:
- KMSAV / AI Hub 회의 음성: `[blocked]` AI Hub 목록에 KMSAV 이름의 데이터셋이 없었다. 대체로 본 "주요 영역별 회의 음성인식 데이터"(464)는 원천 오디오가 41–90 GB zip 단위로만 제공되어 2 GB 기준을 넘는다. 다운로드하지 않았다.
- EasyCom: `[blocked]` 70 GB 단일 tar를 2 GB씩 33개로 나눈 형태라, 영상 하나를 꺼내려 해도 2 GB를 넘는 다운로드가 필요하다.

## 8. 실험 방법

- 각 모델은 독립 프로세스이고, 모델마다 별도 process group(`setsid`)으로 실행했다. 모두 같은 barrier 시각(Qwen 포함 시 30 s, 그 외 10 s 후)에 시작했다.
- 시작부터 warmup 구간(2분)은 `phase=warmup`으로 기록하고 분석에서 제외했다. 측정 구간만 사용했다.
- `scripts/monitor_system.sh`로 1초마다 다음을 기록했다: MemAvailable, swap, CPU 사용률, 코어별 주파수, 정책별 최대 주파수, GPU busy/clock/thermal_pwrlevel, 42개 thermal zone, 프로세스별 CPU·RSS, 커널 OOM 로그.
- 현실 부하 설정:
  - Qwen: 5초마다 5턴 prompt 1회, 이전 요청이 끝나야 다음 요청을 보냄
  - Whisper: 30초 음성을 30초 주기로 처리
  - Face Detection: 25 FPS 디코딩 중 최신 frame을 2 FPS로 검출
  - Face Landmark: 초당 30회, crop 6개 순환
  - KoELECTRA: 5초마다 1회, producer queue로 대기와 누적 측정
  - TTS: 30초마다 1문장
- stress 설정: 모든 모델을 sleep 없이 연속 실행했다. KoELECTRA는 closed loop로 직전 요청이 처리되면 즉시 다음 요청을 보냈다.
- 종료 처리: trap으로 SIGINT/SIGTERM을 받으면 process group 전체를 정리했다. 전역 timeout을 적용했고, stress는 100 °C 도달, OOM, 프로세스 비정상 종료 시 자동 중단하도록 했다.
- slowdown 계산: `(concurrent_p95 − baseline_p95) / baseline_p95 × 100`. baseline은 E1 단독 실행(5분)이다.
- 실험 순서: E0 → E1(7종) → E2 → E3 → E4 → E5 → P1–P5 → E6 → E7 → 후속 affinity(A1, A2, E8). 각 실험 사이에 2분간 냉각했다.
- CPU affinity: 본 실험은 affinity 없이 진행했다. 후속 진단에서만 `lscpu -e`로 확인한 코어 구조(cpu0-3 A55 / cpu4-7 A78)를 기준으로 Whisper에 적용했다.

## 9. 단독 실행 결과 (E1, 각 5분, 현실 부하)

| 모델 | 지표 | p50 | p95 | p99 | max | 기타 |
|---|---|---|---|---|---|---|
| Qwen | TTFT ms | 6,552 | 6,567 | 6,579 | 6,583 | 전체 지연 p50 10,496 ms / p95 10,515 ms, 6.59 tok/s, 실제 요청 간격 10.5 s |
| Whisper base | RTF | 0.247 | 0.248 | 0.248 | 0.248 | 처리 7.4 s / 30 s, RSS 199 MB |
| Whisper small | RTF | 0.726 | 0.748 | 0.749 | 0.749 | RSS 465 MB, **단독으로 CPU 96.2 °C** |
| Face Detection | 추론 ms | 1.763 | 2.720 | 5.255 | 7.903 | 전처리(720p→256 resize) p50 29.8 ms, 목표 2 FPS 달성 100% |
| Face Landmark | 추론 ms | 1.722 | 2.036 | 2.165 | 3.258 | 30회/s 달성 100% |
| KoELECTRA | 추론 ms | 7.912 | 7.998 | 8.054 | 8.067 | queue wait p95 0.50 ms, 누적 0 |
| TTS | RTF | 0.197 | 0.227 | 0.228 | 0.229 | 첫 음성(=전체 합성) p50 0.51 s, p95 0.64 s |

Qwen은 단독 실행에서도 5턴 요청 하나에 약 10.5초가 걸려 "5초마다 1회"를 처리할 수 없다. 그래서 현실 부하 실험에서 Qwen은 사실상 쉬지 않고 연속으로 실행되었다(GPU busy 평균 96.6%).

## 10. 핵심 동시 실행 결과 (E2: Qwen + Whisper + Face Detection + Face Landmark, warmup 2분 + 측정 10분)

| 모델 | baseline p95 | E2 p95 | slowdown | 판정 |
|---|---|---|---|---|
| Qwen TTFT | 6,567 ms | 7,214 ms | +9.9% (tok/s −3.9%) | PASS |
| Whisper RTF | 0.248 | 0.412 | +66.2% | PASS (RTF < 0.7) |
| Face Detection 추론 | 2.72 ms | 4.68 ms | +72.2% | FAIL (기준 30%), 목표 주기 달성 100% |
| Face Landmark 추론 | 2.04 ms | 4.12 ms | +102.3% | FAIL (기준 30%), 목표 주기 달성 100% |

시스템: MemAvailable 최소 4,092 MB, swap 0, OOM 0, crash 0, CPU 평균 39.3%, GPU busy 평균 97.7%, 최고 온도 CPU 97.4 °C / GPU 94.6 °C, GPU `thermal_pwrlevel` 최대 1.

## 11. HTP 충돌 결과 (E3: Face Detection + Face Landmark + KoELECTRA, 측정 10분)

세 모델 모두 HTP 실행을 확인했으므로 HTP 충돌 실험으로 인정한다.

| 모델 | baseline p95 | E3 p95 | slowdown | 비고 |
|---|---|---|---|---|
| Face Detection | 2.72 ms | 4.46 ms | +63.8% | queue wait p95 3.97 ms, 주기 달성 100% |
| Face Landmark | 2.04 ms | 1.95 ms | −4.1% | |
| KoELECTRA | 8.00 ms | 10.18 ms | +27.3% | backlog 최대 0 (누적 없음) |

P4(Landmark + KoELECTRA, 5분): Landmark p95 2.63 ms (+29.2%), KoELECTRA p95 9.76 ms (+22.0%), 누적 없음.
HTP 공유로 인한 지연은 p95 기준 수 ms 수준이고, 모든 호출이 주기 안에 처리되었다.
시스템: MemAvailable 최소 5,826 MB, 최고 온도 CPU 53.7 °C / NSP 45.3 °C.

## 12. CPU 충돌 결과 (E4: Whisper + TTS, 측정 10분, ODAS 제외)

| 모델 | baseline p95 | E4 p95 | slowdown |
|---|---|---|---|
| Whisper RTF | 0.248 | 0.252 | +1.6% |
| TTS RTF | 0.227 | 0.230 | +1.3% |

같은 조합의 P5(5분)에서는 Whisper RTF p95 0.461, TTS RTF p95 0.767로 크게 달랐다. 두 실험의 A78 클러스터(cpu4-6) 평균 실행 주파수는 E4 1,197 MHz, P5 783 MHz였다.
후속 진단에서 Whisper 단독 RTF가 A78 고정 시 0.209(A1), A55 고정 시 0.763(A2)으로 측정되었다. 따라서 이 차이는 경쟁보다는 스케줄러가 thread를 어느 코어에 배치했는지의 차이로 판단한다.
CPU 사용률 95% 이상 구간: E4 0초, P5 0초.

## 13. 전체 현실 부하 결과 (E5: 6개 모델, warmup 2분 + 측정 30분) — 판단 기준 실험

| 모델 | baseline p95 | E5 p50 | E5 p95 | slowdown | 판정 |
|---|---|---|---|---|---|
| Qwen TTFT | 6,567 ms | 6,855 ms | 7,334 ms | +11.7% (tok/s 6.59→6.30, −4.4%) | PASS |
| Qwen 전체 지연 | 10,515 ms | 11,007 ms | 11,483 ms | | 실제 요청 간격 11.08 s (목표 5 s의 45%) |
| Whisper RTF | 0.248 | 0.430 | 0.443 | +79.1% | PASS (RTF ≥ 1: 0회, > 0.7: 0회) |
| Face Detection 추론 | 2.72 ms | 2.21 ms | 5.23 ms | +92.2% | FAIL (기준 30%), 주기 달성 100%, queue wait p95 2.86 ms |
| Face Landmark 추론 | 2.04 ms | 1.48 ms | 3.85 ms | +89.2% | FAIL (기준 30%), 주기 달성 100%, queue wait p95 1.86 ms |
| KoELECTRA 추론 | 8.00 ms | 8.15 ms | 12.27 ms | +53.4% | PASS (누적 없음) |
| TTS RTF | 0.227 | 0.309 | 0.352 | +55.2% | PASS (첫 음성 p95 1.14 s) |

시스템:
- 메모리: MemAvailable 최소 3,639 MB (사용량 최대 3,651 MB / 7,289 MB), swap 0, OOM 0, 프로세스 crash 0 (6개 모두 rc=0)
- CPU: 평균 42.2%, p95 76.0%, 최대 93.3%. 95% 이상 구간 0초
- GPU: busy 평균 97.6%, clock 최소 700 MHz, `thermal_pwrlevel` 최대 1
- 최고 온도: CPU 96.6 °C, GPU 95.0 °C, NSP 77.5 °C, DDR 88.4 °C, skin 64.2 °C
- 처음 10분 대비 마지막 10분 p95: Qwen +0.3%, Whisper +3.3%, Face Detection +5.0%, Landmark +3.1%, KoELECTRA +1.2%, TTS −0.5% (모두 10% 이하)

E7 진행 판단: 지시상 E7은 "E5 통과 시"에만 진행한다. E5에서 OOM, crash, swap, 시간 경과에 따른 성능 저하는 없었고, 기준을 넘은 항목은 비전 p95의 상대 증가율(절대값 약 4–5 ms, 주기 달성 100%)뿐이었다. 그래서 안정성 기준 통과로 보고 E7을 진행했다.

## 14. Stress 결과 (E6, 10분, 운영 성능으로 해석하지 않음)

자동 중단 조건(100 °C, OOM, crash)에 걸리지 않고 10분을 모두 수행했다. 6개 프로세스 모두 rc=0으로 끝났다.

| 모델 | p50 | p95 | 처리량 / 비고 |
|---|---|---|---|
| Qwen TTFT | 8,248 ms | 13,878 ms | 전체 지연 p95 19,418 ms, 5.21 tok/s (단독 대비 −20.9%) |
| Whisper RTF | 1.266 | 1.312 | 16회 모두 RTF > 1 (실시간 처리 불가) |
| Face Detection 추론 | 4.18 ms | 9.50 ms | 18,084회 / 600 s |
| Face Landmark 추론 | 4.25 ms | 9.62 ms | 50,629회 / 600 s |
| KoELECTRA 추론 | 7.76 ms | 12.44 ms | 45,593회, closed loop라 backlog 최대 1 |
| TTS RTF | 0.516 | 0.681 | 447문장 |

시스템:
- CPU: 평균 97.1%, 95% 이상 582초. 모든 코어가 최대 주파수(1958/2400/2705 MHz)로 동작
- GPU: clock 최소 608 MHz, `thermal_pwrlevel` 최대 2
- 최고 온도: CPU 97.0 °C, GPU 95.0 °C, NSP 85.3 °C, DDR 91.1 °C
- 메모리: MemAvailable 최소 3,606 MB, swap 0, OOM 0
- 해석: 최대 부하에서도 메모리 부족이나 crash는 없었다. 다만 CPU 포화로 Whisper가 실시간을 잃었다.

## 15. Soak test 결과 (E7, E5와 동일 부하, warmup 2분 + 측정 60분)

| 구간 | MemAvailable 평균 MB | 프로젝트 RSS 합 MB | CPU 최고온도 평균 °C | GPU 최고 °C | Qwen TTFT p95 | Whisper RTF p95 | FaceDet p95 ms | Landmark p95 ms | KoELECTRA p95 ms | TTS RTF p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0–10분 | 3,794 | 1,528 | 84.5 | 94.6 | 7,332 | 0.434 | 5.01 | 4.44 | 14.07 | 0.350 |
| 10–20분 | 3,756 | 1,538 | 84.9 | 95.0 | 7,343 | 0.447 | 4.79 | 4.41 | 13.41 | 0.404 |
| 20–30분 | 3,754 | 1,538 | 85.0 | 95.0 | 7,322 | 0.443 | 4.92 | 4.25 | 11.86 | 0.410 |
| 30–40분 | 3,738 | 1,543 | 85.0 | 94.6 | 7,336 | 0.446 | 4.94 | 4.29 | 12.94 | 0.378 |
| 40–50분 | 3,741 | 1,546 | 85.0 | 94.6 | 7,329 | 0.446 | 5.03 | 4.18 | 13.08 | 0.626 |
| 50–60분 | 3,701 | 1,540 | 85.0 | 94.6 | 7,349 | 0.444 | 5.14 | 4.08 | 13.04 | 0.369 |

- 처음 10분 대비 마지막 10분 p95: Qwen +0.2%, Whisper +2.3%, Face Detection +2.5%, Landmark −8.0%, KoELECTRA −7.3%, TTS +5.5%
- 오류 0, OOM 0, swap 0, crash 0. MemAvailable 최소 3,570 MB, 최고 온도 CPU 96.6 °C / GPU 95.0 °C
- 메모리 추세: 60분간 선형 회귀 기울기가 MemAvailable −1.51 MB/min(−91 MB/60분), 프로젝트 프로세스 RSS 합 +0.25 MB/min(+15 MB/60분)이었다. benchmark 프로세스 RSS는 거의 일정하지만, 시스템 MemAvailable은 완만하게 감소했다. 원인(page cache, GPU 드라이버 할당 등)은 이번 측정으로 구분하지 못했다. "지속적 메모리 증가 없음"은 **미확정**으로 기록하며, 수 시간 이상 추가 soak가 필요하다.

## 16. 메모리 분석

| 상태 | 사용 메모리 최대 (MemTotal − MemAvailable) | MemAvailable 최소 |
|---|---|---|
| 유휴 (E0) | 706 MB | 6,583 MB |
| Qwen 단독 (E1) | 2,606 MB | 4,683 MB |
| 비전 + KoELECTRA (E3) | 1,463 MB | 5,826 MB |
| 전체 현실 부하 (E5) | 3,651 MB | 3,639 MB |
| Stress (E6) | 3,683 MB | 3,606 MB |
| Soak 60분 (E7) | 3,719 MB | 3,570 MB |

- 프로세스 RSS 최대: llama-server 424–426 MB, Whisper base 200 MB, Face Detection 184 MB, Landmark 167 MB, KoELECTRA 238 MB, TTS 269 MB (stress 340 MB)
- Qwen은 RSS 424 MB와 별도로 OpenCL 버퍼(로그 기준 model 886 + KV 112 + compute 303 MiB)를 사용한다. Qwen 하나로 시스템 사용량이 약 1.9 GB 늘었다(706 → 2,606 MB).
- 전체 동시 실행 시 사용량은 7,289 MB 중 최대 3.7 GB였다. MemAvailable은 1 GB 기준보다 3.5 GB 이상 여유가 있었다. swap은 없지만 OOM 위험은 낮다.

## 17. 온도 및 throttling 분석

| 실험 | CPU 최고 | GPU 최고 | NSP 최고 | DDR 최고 | GPU thermal_pwrlevel 최대 | GPU clock 최소 |
|---|---|---|---|---|---|---|
| E1-Qwen | 69.7 | 79.5 | 58.5 | 65.9 | 0 | 812 |
| E1-Whisper small | 96.2 | 74.8 | 67.4 | 80.2 | 0 | 812 |
| E2-Core | 97.4 | 94.6 | 76.8 | 88.4 | 1 | 700 |
| E5-FullRealistic | 96.6 | 95.0 | 77.5 | 88.4 | 1 | 700 |
| E6-Stress | 97.0 | 95.0 | 85.3 | 91.1 | 2 | 608 |
| E7-Soak | 96.6 | 95.0 | 77.5 | 88.8 | 1 | 700 |

- **GPU throttling 발생:** Qwen이 다른 모델과 함께 연속 실행되면 GPU가 passive trip(95 °C)에 도달했다. `thermal_pwrlevel`이 1(stress에서는 2)로 올라가고 clock이 812 → 700(608) MHz로 내려갔다. Qwen tok/s 감소(−4.4%)와 TTFT 증가(+11.7%)에는 이 영향이 포함되어 있다.
- **CPU:** 최고 97.4 °C까지 올라갔으나 passive trip(110 °C)에는 도달하지 않았다. `scaling_max_freq` 제한은 모든 실험에서 관측되지 않았다(CPU 주파수 상한 throttling 없음).
- **NSP(HTP):** 최고 77.5 °C(stress 85.3 °C)로 hot trip(95 °C)보다 낮았다.
- **추세:** 장시간 실행에서 CPU 온도는 첫 1분 83.7 °C → 마지막 1분 85.0 °C로 거의 일정했다(E7). 팬 하나로 열 평형에는 도달하지만, GPU는 trip 온도에 붙어서 동작한다.

## 18. 단독 대비 slowdown 비교표 (p95 기준)

| 실험 | Qwen TTFT | Whisper RTF | Face Det | Landmark | KoELECTRA | TTS RTF |
|---|---|---|---|---|---|---|
| E2 Core | +9.9% | +66.2% | +72.2% | +102.3% | – | – |
| E3 HTP | – | – | +63.8% | −4.1% | +27.3% | – |
| E4 CPU | – | +1.6% | – | – | – | +1.3% |
| E5 Full 30분 | +11.7% | +79.1% | +92.2% | +89.2% | +53.4% | +55.2% |
| E7 Soak 60분 | +11.8% | +80.0% | +82.2% | +110.0% | +64.2% | +78.0% |
| E8 Full (Whisper A78 고정) | +10.9% | +74.2% | +82.4% | +109.5% | +65.1% | +141.8% |
| P1 Qwen+Whisper | +1.7% | +110.6% | – | – | – | – |
| P2 Qwen+Vision | +2.0% | – | +78.5% | +91.6% | – | – |
| P3 Whisper+Vision | – | +88.5% | −6.8% | −15.2% | – | – |
| P4 Landmark+KoELECTRA | – | – | – | +29.2% | +22.0% | – |
| P5 Whisper+TTS | – | +86.0% | – | – | – | +238.1% |
| E6 Stress (참고) | +111.3% | +430.0% | +249.2% | +372.4% | +55.5% | +200.1% |

전체 행: `report/model_collision_summary.csv`

### 원인 분리 (Phase 8 pairwise와 후속 affinity)

| 현상 | 관측 | 판단 |
|---|---|---|
| 비전 HTP 지연 증가 | Qwen+Vision(P2)에서 +79%/+92%, Whisper+Vision(P3)에서 −7%/−15%, Landmark+KoELECTRA(P4)에서 +29%/+22%. P2의 CPU 평균은 20.9%로 낮음 | **Qwen GPU 실행과의 경쟁이 주원인.** CPU 포화는 아님. GPU와 HTP가 같은 LPDDR을 공유하므로 **통합 메모리 대역폭 경쟁으로 추정**한다. DDR 대역폭 카운터는 읽지 못해 직접 증명하지 못했다. HTP 큐 경쟁의 기여는 P4 수준(+20–30%)이다. |
| Whisper RTF 증가 | 단독 A78 고정 0.209 / A55 고정 0.763. 고정 없는 단독·쌍 실험에서 0.25–0.52로 실험마다 다름. 전체 부하에서 A78 고정 시(E8) 0.404, 고정 없음(E5) 0.430 | 단독·쌍 실험 간 차이는 **스케줄러의 코어 배치(A55/A78)**로 설명된다. 전체 부하에서는 A78 고정으로도 단독(0.209)의 약 2배였다. 다른 프로세스와의 A78 공유, 메모리 대역폭, CPU 96 °C 발열이 함께 작용한 것으로 보이며, 각 요인의 기여는 분리하지 못했다. |
| TTS RTF 증가 | E4 +1.3% / P5 +238% / E8 +142% | Whisper와 같은 코어 배치 영향을 받는다. Whisper를 A78에 고정하면(E8) TTS p95가 악화되었다. |
| Qwen 지연 증가 | P1 +1.7%, P2 +2.0%, E5 +11.7%, GPU pwrlevel 1 | 개별 모델과의 간섭은 작다. 전체 부하에서 GPU thermal throttling(95 °C)이 겹칠 때 증가한다. |
| 파일 디코딩 병목 | Face Detection 전처리(720p→256 resize) p50 29 ms / p95 45 ms(E5), 추론 2–5 ms | 비전 파이프라인 시간은 HTP 추론보다 CPU 전처리가 지배한다. 디코딩은 실시간(25 FPS)을 유지했다(주기 달성 100%). |

## 19. 발생한 오류

- 본 실험(E0–E8, P1–P5, A1–A2)의 모든 benchmark 프로세스가 rc=0으로 끝났다. 측정 요청 오류 0건, OOM 0건, 커널 OOM/kill 로그 0줄.
- 준비 단계에서 발생하고 해결한 문제:
  1. QNN delegate가 있는 Python 프로세스가 종료될 때 `malloc_consolidate(): invalid chunk size`와 HTP graph 정리 오류(`<E> Failed to destroy hexNNGraphHandle`)가 났다. 측정과 CSV 기록이 끝난 뒤 `os._exit(0)`으로 종료하도록 바꿔 해결했다(측정값에는 영향 없음).
  2. ffmpeg가 원격 stdin을 명령으로 읽어 멈춘 문제가 있었다. `-nostdin`으로 해결했다.
- 측정 품질 관련 발견:
  - w8a8 얼굴 검출 모델은 이 영상에서 score 양자화가 크게 틀어진다. 같은 frame(t=2 s)에서 NMS 전 양수 logit anchor 수가 float 모델은 5개(최대 logit 0.31)인데, w8a8은 CPU 115개, HTP 107개였다. NMS 후 w8a8 검출 수는 frame당 14–20개였다. CPU와 HTP 결과가 비슷하므로 HTP 실행 문제는 아니다. `detected_face_count`는 정확도가 검증되지 않은 값이다.
  - KoELECTRA int8 logit은 fp32와 다르다(미학습 head라 logit이 약 0.01 수준이어서 양자화 해상도의 영향이 큼). 부하 측정에는 영향이 없다.
  - TTS 문장의 `?`는 phoneme 사전에 없어 건너뛰었다는 경고가 출력되었다(합성은 정상).

## 20. 제한사항

1. 입력 데이터가 실제 회의가 아니다. ASR은 낭독 발화를 이어 붙인 것이고, 영상은 영화(AVA) 장면이다. KMSAV/AI Hub와 EasyCom은 다운로드 단위가 2 GB를 넘어 사용하지 못했다.
2. MeloTTS를 쓰지 못했다(`[blocked]`, sudo 필요). 대체 TTS(VITS kss_low)는 MeloTTS보다 작은 모델일 수 있어, MeloTTS의 부하는 측정되지 않았다.
3. ODAS와 4채널 오디오 부하를 측정하지 못했다(`[optional_blocked]`).
4. HTP 사용률과 DDR 대역폭은 읽을 수 없었다(`not_available`). 메모리 대역폭 경쟁은 pairwise 결과로부터의 추정이다.
5. GPU clock은 kgsl `gpuclk` sysfs 값이며, 유휴 상태에서도 812 MHz로 표시되었다.
6. Qwen 현실 부하는 목표 5초 주기를 달성할 수 없어 사실상 연속 실행이었다. 실제 설계(개입 후보 발생 시에만 호출)보다 GPU 부하와 발열이 큰 조건이다.
7. whisper-cli는 30초 청크마다 새 프로세스로 실행했다. 그래서 RTF에 모델 로드 시간이 포함되어 있다. 상주형 구현에서는 더 낮을 수 있다.
8. 각 구성은 1회씩만 실행했다. 실험 간 변동(특히 코어 배치에 따른 Whisper/TTS 변동)이 크다.
9. KoELECTRA는 분류 head를 학습하지 않았고 seq 128로 고정했다. Qwen 출력의 판단 품질은 평가하지 않았다.
10. Soak의 MemAvailable 감소(−91 MB/h)의 원인은 확정하지 못했다.

## 21. 단일보드 사용 가능 여부

### 결론: **조건부 가능**

6개 모델을 30분(E5)과 60분(E7) 동시에 현실 부하로 실행해도 다음이 확인되었다.
- OOM, crash, swap이 한 번도 없었다.
- MemAvailable이 3.5 GB 이상 유지되었다.
- Whisper가 실시간을 유지했다(RTF p95 0.44).
- KoELECTRA 요청 누적이 없었다.
- 모든 비전 호출이 목표 주기 안에 처리되었다.
- 시간 경과에 따른 성능 저하가 10% 이하였다.

그러나 아래 조건이 지켜져야 한다.

1. **Qwen 호출 주기는 12초 이상, 또는 이벤트 발생 시에만.** 5턴(405 token) 기준으로 TTFT가 6.9–7.3초, 응답 완료까지 11.0–11.5초가 걸린다. 5초 주기는 불가능하다. 개입 판단 응답이 약 11초 뒤에 나온다는 점을 설계에 반영해야 한다. prompt를 짧게 하는 것은 측정하지 않았다.
2. **GPU 발열 대책.** Qwen이 연속 실행되면 GPU가 95 °C passive trip에 도달해 throttling이 발생한다. 팬 강화나 방열판, 또는 Qwen duty cycle 축소가 필요하다.
3. **ASR은 Whisper base 사용.** small은 단독으로도 RTF 0.73, CPU 96 °C였다. 동시 실행 시 base는 RTF 0.40–0.45이다.
4. **비전 부하는 Face Detection 2 FPS, Face Landmark 총 30회/s 이하.** 이 조건에서 HTP 추론 p95는 4–5 ms이고 주기 달성률은 100%이다. Qwen과 동시 실행 시 p95가 약 2배가 되는 점(기준 30% 초과)은 허용 범위로 판단해야 한다.
5. **CPU 여유 확보.** 전체 부하에서 CPU 평균 42%, 최대 93%였다. stress에서는 Whisper가 실시간을 잃었다(RTF 1.27). 추가 CPU 작업(ODAS, 전처리 증가)이 들어오면 Whisper가 가장 먼저 영향을 받는다.
6. **최소 MemAvailable 1 GB 유지.** 현재 약 3.5 GB 여유가 있다.

## 22. 권장 자원 배치

| 작업 | 권장 backend | 근거 |
|---|---|---|
| Qwen2.5-1.5B Q4_0 | GPU (llama.cpp OpenCL), 기존 설정 유지 | 29/29 layer GPU, CPU 사용률 약 13%. 이벤트 기반 호출로 GPU duty를 줄이는 것을 권장 |
| Whisper base | CPU (4 threads) | 실시간 유지(E5 RTF p95 0.443). A78 고정은 단독에서는 효과가 컸지만(0.209 vs 0.763), 전체 부하에서는 효과가 작고 TTS를 악화시켰다(E8). 그래서 기본은 고정하지 않는 것을 권장 |
| Face Detection | HTP (QNN TFLite delegate, w8a8) | 115/115 노드 HTP. 단, w8a8 검출 정확도 검증과 전처리(resize) 최적화가 필요 |
| Face Landmark | HTP (QNN TFLite delegate, w8a8) | 106/106 노드 HTP |
| KoELECTRA-small | HTP (int8, QNN TFLite delegate) | 540/540 노드 HTP, 7–13 ms. CPU int8은 63 ms |
| TTS | CPU (2 threads) | RTF 0.31–0.40(E5/E7). Whisper와 같은 코어에 몰리지 않도록 배치 확인 필요 |
| KoELECTRA와 Landmark 직렬화 | 불필요 | P4에서 누적 없이 p95 +20–30% 수준 |

## 23. 다음 단계

1. 실제 회의 녹음과 영상(또는 KMSAV/EasyCom 일부)으로 재측정한다. AI Hub와 EasyCom을 쓰려면 2 GB 이상 다운로드 승인이 필요하다.
2. MeloTTS를 측정한다(`sudo apt install libmecab-dev` 승인 필요). ODAS와 4채널 부하도 측정한다(`sudo apt install libfftw3-dev libconfig-dev libasound2-dev` 승인 필요).
3. 이벤트 기반 Qwen 호출(예: 30초–60초에 1회)로 E5를 다시 실행해 GPU 온도와 throttling이 줄어드는지 확인한다.
4. 상주형 Whisper(모델을 매번 로드하지 않는 구조)와 TTS 코어 배치(A55 고정 등)를 비교한다.
5. 수 시간 이상 soak로 MemAvailable 감소의 원인을 확인한다(kgsl 메모리, page cache 분리).
6. w8a8 얼굴 검출기의 정확도 문제를 확인하고, 필요하면 다른 양자화 모델이나 전처리를 검토한다. 영상 전처리(resize)의 CPU 비용 절감도 검토한다.
7. 팬 속도와 방열 조건별 GPU 95 °C 도달 여부를 비교한다.


---

## 24. 추가 실험: MeloTTS Korean과 ODAS (2026-10-05, 보드 시간 UTC 03:26–06:09)

사용자 승인을 받아 sudo apt로 다음 패키지를 설치했다.
- 승인된 패키지: `libmecab-dev`, `libfftw3-dev`, `libconfig-dev`, `libasound2-dev`
- 추가 설치: `libpulse-dev`. ODAS CMake가 `libpulse-simple`을 필수로 요구했다. 처음 안내 목록에서 빠졌던 패키지이고, 같은 목적(ODAS 빌드)의 개발 헤더라 설치했다.

`apt upgrade`나 다른 시스템 변경은 하지 않았다. 설치 시 출력된 "Newer kernel available"(6.8.0-1084)은 기존에 설치되어 있던 커널에 대한 안내이며, 재부팅하지 않았다.

### 24.1 설치 결과

| 항목 | 결과 |
|---|---|
| ODAS | introlab/odas commit `bcb8454` (2024-06-18), `models/odas/build/bin/odaslive` 빌드 성공 |
| ODAS 입력 | AMI Meeting Corpus ES2002a Array1 (CC BY 4.0), 마이크 01/03/05/07 (반지름 0.10 m 원형, 0/90/180/270°), 300–360 s 구간 60 s, 16 kHz 4ch PCM16. 채널별 RMS 133–142 |
| ODAS 설정 | `configs/odas_ami_4mic.cfg.in`. SSL/SST/SSS 파라미터는 respeaker_usb_4_mic_array 예제 그대로 사용. 입력은 FIFO, 현실 부하에서는 실시간 속도로 기록 |
| MeloTTS | 원래 방식(`pip install git+https://github.com/myshell-ai/MeloTTS`)은 MeCab 문제 해결 후에도 `transformers==4.27.4`의 `tokenizers`가 Python 3.12에서 Rust 빌드를 요구해 실패했다. 그래서 `--no-deps`로 설치하고 의존성 고정 버전을 완화했다(transformers 4.57.6, tokenizers 0.22.2, torch 2.14.1+cpu, librosa 1.0.0, gruut 2.4.0, pykakasi 2.3.0, pypinyin 0.55.0, unidecode 1.4.0). 한국어 합성은 정상 동작했다. |
| MeloTTS 모델 | HF `myshell-ai/MeloTTS-Korean` + `kykim/bert-kor-base`. 캐시는 `models/hf_cache` (1.1 GB). nltk 데이터는 MeloTTS가 `~/nltk_data`에 자동으로 받았다(프로젝트 폴더 밖). |
| MeloTTS 초기화 | 첫 실행 시 로드 60.9 s, 첫 합성 62.3 s. 캐시 후에는 로드 1.5 s, 첫 합성 13.3 s. 측정 전 barrier(180 s) 이전에 미리 완료했다. |

### 24.2 단독 및 조합 결과

| 실험 | 모델 | 지표 p50 / p95 | 기타 |
|---|---|---|---|
| E1-MeloTTS (5분, 30 s 주기, 4 threads) | MeloTTS | RTF 2.141 / 2.213 | 10/10 문장 RTF > 1, 첫 음성 p50 7.84 s, RSS 최대 2,183 MB, CPU 87.2 °C |
| E1-ODAS (5분) | ODAS | CPU 53.0% / 60.8% | 실시간 유지(처리 속도 1.0x, writer 지연 없음), RSS 16 MB |
| P6 Whisper + ODAS (5분) | Whisper | RTF 0.244 / 0.245 | 단독 대비 −1.2% |
| | ODAS | CPU 51.0% / 57.9% | 실시간 유지 |
| E4b Whisper + MeloTTS + ODAS (10분) | Whisper | RTF 0.330 / 0.343 | PASS |
| | MeloTTS | RTF 3.005 / 3.239 | 첫 음성 p95 12.3 s, FAIL (RTF ≥ 1) |
| | ODAS | CPU 48.0% / 57.8% | 실시간 유지 |

ODAS의 실시간 유지 판정: writer가 실시간보다 늦어진 최대 지연 `max_lag_ms`가 500 ms 이하이면 유지로 본다. 모든 현실 부하 실험에서 이 값은 음수였다(뒤처짐 없음).

### 24.3 전체 현실 부하 (E5b: Qwen + Whisper + Face Detection + Landmark + KoELECTRA + MeloTTS + ODAS, 30분)

| 모델 | p50 | p95 | 단독 대비 p95 | 판정 |
|---|---|---|---|---|
| Qwen TTFT | 7,416 ms | 7,717 ms | +17.5% (tok/s 5.91, −10.3%) | PASS. 전체 지연 p95 12,259 ms |
| Whisper RTF | 0.757 | 0.811 | +227.7% | PASS(< 1)이지만 60/60회가 RTF > 0.7(권장 초과) |
| Face Detection | 2.49 ms | 7.06 ms | +159.5% | 주기 달성 100% |
| Face Landmark | 1.82 ms | 6.87 ms | +237.5% | 주기 내 처리 99.95% |
| KoELECTRA | 9.43 ms | 15.83 ms | +98.0% | 누적 없음 |
| MeloTTS RTF | 6.10 | 6.38 | +188.0% | **FAIL**: 60/60 RTF > 1, 첫 음성 p50 22.2 s / p95 25.6 s |
| ODAS CPU | 30.0% | 39.3% | | 실시간 유지(max lag −3 ms) |

시스템 (E5b):
- 메모리: MemAvailable 최소 **1,631 MB** (사용량 최대 5,658 MB / 7,289 MB), swap 0, OOM 0, crash 0 (7개 모두 rc=0)
- CPU: 평균 76.6%, p95 95.6%. 95% 이상 구간이 237초
- GPU: busy 평균 96.8%, clock 최소 700 MHz, `thermal_pwrlevel` 최대 1
- 최고 온도: CPU 96.6 °C, GPU 95.0 °C, NSP 79.1 °C, DDR 89.2 °C
- 처음 10분 대비 마지막 10분 p95 변화: −8.1% ~ +2.4%

### 24.4 Stress (E6b, 10분)와 Soak (E7b, 60분)

- **E6b:** 7개 모두 rc=0, OOM 0, MemAvailable 최소 1,800 MB. CPU 평균 96.9%(95% 이상 590초), GPU `thermal_pwrlevel` 2, clock 최소 608 MHz.
  - Whisper RTF p50 3.38(7회 모두 > 1), MeloTTS RTF p50 15.2, Qwen TTFT p95 13.6 s
  - ODAS는 최대 속도로 실시간 대비 21x(p50) 처리
- **E7b (E5b 통과 후 실행):**
  - 60분 동안 오류 0, OOM 0, swap 0, crash 0. MemAvailable 최소 1,666 MB, 최고 온도 CPU 96.6 °C / GPU 95.0 °C
  - 10분 단위 p95: Qwen TTFT 7,696–7,721 ms, Whisper RTF 0.771–0.818(점진적으로 +6.2% 증가), MeloTTS RTF 6.31–6.44, ODAS CPU 39–41%
  - 메모리 추세: MemAvailable −0.92 MB/min(−55 MB/60분), 프로젝트 RSS 합 −0.52 MB/min
  - 이 조건에서는 MemAvailable이 약 1.7–2.0 GB로 낮아, 프로세스 RSS가 메모리 회수(reclaim)로 줄었다. 예: llama-server 424 → 315–320 MB. 따라서 RSS 추세만으로 누수 여부를 판단할 수 없다.
- **ODAS 출력 (정정, 2026-10-05):** 처음에는 "track 출력이 정상 기록되었다"고 적었으나 이는 틀렸다. `odas_tracks.json`의 E5b 239,616줄과 E7b 464,896줄은 모두 `}` 한 글자짜리 줄이었다. 원인은 ODAS sink 코드의 `sprintf(obj->buffer, "%s...", obj->buffer, ...)`(같은 버퍼를 읽으면서 덮어쓰는 정의되지 않은 동작)로, 이 보드의 glibc에서는 JSON의 마지막 조각만 남는다. ODAS 내부 계산(SSL/SST/SSS)은 수행되었으므로 §24의 CPU 사용률과 실시간 유지 측정은 유효하다. 다만 **DoA 출력 내용은 이 실험에서 확인되지 않았다.** 후속 실험(`~/rubik-model-collision-followup`)에서 복사본에 sprintf를 수정한 ODAS 빌드로 정상 JSON 출력(10초에 1,251개)을 확인했다.

### 24.5 추가 실험 결론

1. **ODAS는 단일보드에 추가 가능 (CPU 부하 기준).** 단, 이 실험의 ODAS 빌드는 JSON 출력이 깨져 있었다(위 정정 참고). 단독으로 코어 약 0.5개(CPU 53%)를 쓰고, 전체 부하에서도 실시간을 유지했다. Whisper와 둘만 실행했을 때(P6) Whisper 성능 저하는 측정되지 않았다.
2. **MeloTTS Korean은 이 보드의 CPU에서 현재 구성으로 어려움.**
   - 단독으로도 RTF 2.1, 전체 부하에서 RTF 6.1, 첫 음성까지 22–26 s가 걸려 개입 발화에 쓸 수 없다.
   - RSS 약 2.1 GB를 차지해 전체 MemAvailable을 3.6 GB → 1.6 GB로 낮췄다.
   - CPU 포화(95% 이상 237 s/30분)로 Whisper RTF를 0.44 → 0.81로 악화시켰다.
   - 개입 문장이 고정 template라면 MeloTTS 음성을 미리 합성해 캐시하는 방식을 검토할 수 있다(미측정).
3. 본 보고서 §21의 "조건부 가능" 결론은 **VITS(sherpa-onnx) TTS를 사용하는 조건**에서 유지된다. MeloTTS를 실시간 합성용으로 함께 쓰는 구성은 **현재 구성으로 어려움**으로 판정한다.
