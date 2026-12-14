# RUBIK Pi 3 모델 충돌 후속 검증 보고서

- 기간: 2026-10-05 06:12 – 15:19 (보드 시간 UTC)
- 위치: `~/rubik-model-collision-followup` (기존 `~/rubik-model-collision`은 읽기 전용으로 사용)
- 원본 데이터:
  - 실행별 분석: `results/summary/<run>.json`
  - 실행별 로그: `logs/<group>/<run>/` (`config.json`, `run_meta.json`: 명령·입력 checksum·시작 온도·종료 코드, 프로세스별 JSONL trace, `system/`)
- 모든 수치는 보드에서 측정했다. 측정하지 못한 항목은 NOT_RUN 또는 INCONCLUSIVE로 표시했다.
- 4채널 오디오는 합성 데이터(`simulated_default_geometry`, 반지름 35 mm)이다. DoA 정확도는 판정에 사용하지 않았다.

---

## 0. 요약: 14개 질문에 대한 답

| # | 질문 | 답 | 근거 |
|---|---|---|---|
| 1 | ODAS를 추가해도 Whisper가 실시간을 유지하는가? | **ODAS 때문에 실시간을 잃지는 않는다.** 다만 Whisper 자체가 기준(RTF p95 < 0.7)을 넘는다. | X2 ×3: ODAS 출력 125/s, 입력 drop 0, queue 최대 0~1. 같은 조건에서 ODAS를 뺀 X1과 Whisper 결과가 같다(RTF p50 0.60, p95 2.6~2.7). |
| 2 | 상주형 Whisper의 실제 RTF는? | **A78 고정 시 발화별 RTF p50 0.32~0.34, p95 1.47~1.60** (모델 로드 제외) | C1/W4/I30. 짧은 발화(1~3 s)에도 encoder 고정 비용이 약 1.8~2.1 s라 p95가 1을 넘는다. 30분 통합에서 final p95 6.5 s. |
| 3 | 어떤 CPU affinity가 가장 안정적인가? | **C1: Whisper → cpu4-7 (A78), ODAS/VAD/TTS/기타 → cpu0-3 (A55)** | 반복 간 RTF p95 변동계수: C1 1.8%, C2 1.7%, C0 23.6%. RTF p50: C1 0.339, C0 0.593. C2는 VAD deadline miss가 2회 생기고 TTS도 개선되지 않았다. |
| 4 | 감지 결과를 판단 모델로 넘기는 데 몇 ms가 걸리는가? | **IPC/queue 전달은 p95 0.7~10.6 ms.** 지연의 대부분은 모델 처리와 대기에서 생긴다. | §11 경로표. 예: Whisper final → KoELECTRA 결과 p95 10.6 ms, KoELECTRA → Qwen 요청 p95 1.3 ms, VAD start → decision p95 3.3 ms. |
| 5 | 현재 화자 상태를 500 ms 안에 갱신하는가? | **예.** | I30: 비전 근거 → 화자 갱신 p95 53 ms, ODAS 근거 → 갱신 p95 104 ms. |
| 6 | Whisper final부터 KoELECTRA까지 100 ms 안에 처리되는가? | **예.** | I30: p95 10.6 ms (추론 p95 7.3 ms + IPC 대기 p95 2.6 ms). queue 최대 0. |
| 7 | 짧은 Qwen prompt로 5초 안에 판단 가능한가? | **아니오 (근소하게 초과).** | 129 token prompt + JSON 출력 20 token: 전체 p95 5.41 s(단독), 5.70 s(I30). 출력 생성(5.5 tok/s)에만 약 3.6 s가 걸린다. → **Qwen synchronous intervention unsuitable** |
| 8 | Qwen을 서버 종료 없이 취소할 수 있는가? | **예. 다만 즉시 멈추지는 않는다.** | QC_t2 24/24: 요청 단위 취소(`cancel_tasks: cancel task`), 직후 검증 요청 24/24 성공(약 0.3 s), crash 0. 서버가 실제로 멈추기까지 p50 5.5 s / p95 6.8 s(520 token prompt). llama.cpp가 prompt 처리 batch가 끝난 뒤에야 취소를 반영한다. |
| 9 | Qwen 중 새 발화의 첫 1초가 보존되는가? | **예 (실제 trial 기준 23/23).** | QC_t2: 24회 중 1회는 파일 시작의 오검출이다. I30에서는 14/15이며, 1회는 VAD가 발화 시작 5.8 s 뒤에야 감지했다(§8.3). |
| 10 | 이벤트 기반 Qwen으로 GPU throttling이 줄어드는가? | **예.** | 기존 연속 실행(E5): GPU 95.0 °C, thermal_pwrlevel 1. 120 s 간격: GPU busy 평균 4.4 %, 최고 91.9 °C, pwrlevel 0. 30 s 간격: 14.6 %, 94.6 °C, pwrlevel 0. I30(120 s + 취소 trial): 94.2 °C, pwrlevel 1 단발, 95 °C 이상 0 s. |
| 11 | TTS 중 새 발화를 500 ms 안에 ASR로 전환하는가? | **예 (VAD 감지 이후 기준). 다만 echo gating이 불완전하다.** | BI_t2 25회: VAD → ASR 재개 p95 3.4 ms, VAD → TTS 정지 p95 5.1 ms, 사람 음성 손실 0. 사람 발화 → VAD 감지 p95 150 ms. TTS echo만으로 ASR이 시작된 경우가 11회 있었다(§9). |
| 12 | w8a8 detector를 실제 운영에 쓸 수 있는가? | **아니오.** float CPU detector를 선택한다. | AVA 250 frame(GT 얼굴 1,767개): w8a8 F1 0.023, frame당 FP 143.5. float F1 0.173(thr 0.5) / 0.249(thr 0.3), FP 2.6. float 추론 p95는 50 ms(단독) / 108 ms(I30)로 2 FPS 주기 안에 처리된다(I30 deadline 100 %). |
| 13 | 지연의 주원인은 모델인가, IPC/queue인가? | **모델 처리와 모델 앞의 대기.** | IPC 구간은 모두 p95 ≤ 11 ms였다. 큰 지연은 Whisper decode와 decode 대기(final 대기 p95 3.9 s), Qwen prompt/생성(5.6 s), 취소 반영 대기(수 초)에서 나온다. |
| 14 | 실제 상태 전환 구조로 단일보드 운영이 가능한가? | **조건부 가능** | I30_t2 30분: 9개 프로세스 모두 정상 종료, OOM/swap 0, audio drop 0, ODAS·KoELECTRA queue 누적 없음, 비전 deadline 100 %, MemAvailable 최소 3.5 GB. 실패 항목: Whisper RTF p95, final 지연, Qwen 5 s, VAD 시작 p95(echo gating 영향), TTS echo의 ASR 유입. 조건은 §14. |

---

## 1. 이번 후속 실험의 범위와 원칙

- 기존 결과를 다시 측정하지 않았다: Qwen 29/29 GPU, HTP 115/106/540 위임, OOM 0, Whisper small 발열, VITS 단독 성능, 5 s 주기 Qwen.
- MeloTTS는 사용하지 않았다(지시대로 VITS 사용). KoELECTRA는 HTP 부하용으로 실제 실행했지만, 분류 결과는 판정에 쓰지 않았다(scripted ground-truth event).
- sudo/apt 설치 0건, 기존 파일 수정 0건, 1 GB 이상 다운로드 0건.
  - ODAS 의존성은 이전 단계에서 승인받아 이미 설치되어 있었다.
- 3시간 soak는 실행하지 않았다. 계획만 §15에 작성하고 승인을 기다린다.

## 2. Preflight 요약 (`reports/preflight.md`)

- 기존 결과 파일, 모델, 바이너리는 모두 있었고 변경되지 않았다.
- **기존 ODAS 빌드의 JSON 출력 결함을 발견했다.** sink 코드가 `sprintf(buf, "%s…", buf, …)`(같은 버퍼를 읽으면서 덮어씀) 형태라, 이 glibc에서는 `}`만 출력된다.
  - 기존 보고서 §24.4의 "track 출력 정상" 서술을 정정했다.
  - 후속 실험은 복사본 `models/odas_fixed`에 sprintf 수정 패치(`configs/odas_sprintf_fix.patch`)를 적용해 사용했다.
  - 수정 후 125 JSON/s를 확인했고, 45° 음원이 약 42°로 추정되었다.
- **실험 도중 커널이 바뀌었다.** 보드가 분리·재부팅되면서, 이미 설치되어 있던 `6.8.0-1084-qcom`이 적용되었다(이전 `1080`). 사용자가 변경한 것이 아니고 GPU/QAIRT 패키지 버전은 같다.
  - 재부팅 후 backend를 재검증했다(`logs/preflight_kernel1084/`).
    - HTP 115/106/540 노드 위임, 1.93/1.30/6.37 ms (이전 1.91/1.31/6.76 ms)
    - Qwen OpenCL 29/29
    - Whisper sweep 1.85 s/발화, CER 0.207 (이전 2.10 s, 0.207)
  - **I30_t2만 1084 커널에서 측정했고, 나머지는 1080 커널에서 측정했다.**

## 3. 구현한 구성 (`src/pipeline.py`)

모든 구성요소는 독립 프로세스로 실행된다. 시간은 monotonic clock으로 기록하고, 모든 메시지에 ID를 붙였다(utterance_id, audio seq, frame_id, track_id, qwen rid).

| 구성요소 | 구현 | 통신 |
|---|---|---|
| 4채널 audio producer | 20 ms chunk를 실시간 속도로 공급(chunk가 완성되는 시각에 발행). TTS 재생 신호를 −20 dB echo로 혼합(AEC 없음 시뮬레이션) | `multiprocessing.Queue` |
| VAD | WebRTC VAD mode 2, 시작 2 frame / 종료 15 frame(300 ms), 1 s pre-roll ring buffer. TTS 재생 중에는 기준 신호 에너지 대비 4배 이상일 때만 사람 발화로 인정(software gating) | – |
| 상주형 Whisper | `bin/whisper_worker_v4` (C++, 기존 `libwhisper.so`에 링크) | Unix domain socket |
| ODAS | `models/odas_fixed`, 입력은 FIFO, track JSON은 stdout으로 출력 | FIFO / pipe |
| Vision | ffmpeg 최신 frame, float CPU face detection 2 FPS, IoU tracker(ByteTrack 방식을 단순화한 1단계 연결, Kalman 없음), 후보 landmark 15 FPS / 나머지 3 FPS(HTP), mouth motion(입술 4점 MAR의 표준편차) | 최신값 queue(크기 1) |
| KoELECTRA | int8 HTP | `multiprocessing.Queue` |
| Decision | 화자 융합, scripted event, Qwen·TTS 지시, 취소 | `multiprocessing.Queue` |
| Qwen | 기존 llama-server(`-ngl 99 -c 4096`, 포트 8091), streaming, 연결 종료로 취소 + `/slots`로 서버가 실제로 멈췄는지 확인 | HTTP |
| TTS | sherpa-onnx VITS ko(2 threads). 개입 문구 10개는 시작할 때 미리 합성(cache) | `multiprocessing.Queue` |

상주형 Whisper worker 설계 과정 (`logs/asr_design/`, `logs/superseded/`):

1. v1: 발화마다 버퍼 전체로 partial 생성. 긴 발화에서 decode 비용이 폭증해 final p95 15 s가 되었다.
2. v2: partial을 최근 8 s로 제한하고 final을 우선 처리, encoder context를 오디오 길이에 맞춰 축소. 출력이 깨지고(CER 1.29) 반복 생성으로 decode가 40~50 s까지 늘어났다.
3. v3: temperature fallback 끔, 출력 token 상한 설정, non-speech token 억제, timestamp 생성 끔(최대 decode 시간 제한).
   - encoder context 하한 sweep(`ctx_sweep_A78`, 15발화, A78):

   | ctx 하한 | CER 평균 | 발화당 decode p50 |
   |---|---|---|
   | 0 | 0.596 | 1.14 s |
   | 500 | 0.522 | 1.19 s |
   | 750 | 0.238 | 1.59 s |
   | **1000** | **0.207** | **2.10 s** |
   | 1500 (30 s 전체) | 0.214 | 3.29 s |

   → 정확도 손실 없이 가장 빠른 **1000**을 선택했다.
4. v4: final이 대기 중이면 진행 중인 partial을 `abort_callback`으로 중단하고, partial 간격을 3 s로 했다. C1 대비 final p50 4.3 s → 3.3 s, p95 14.4 s → 12.3 s (W4 ×3).

## 4. 4채널 데이터 (`src/gen_scenario.py`)

- pyroomacoustics로 생성했다: shoebox 6×5×3 m, RT60 0.3 s, 화자 거리 1.2 m, 8방향(0~315°), 원형 4-mic r = 35 mm(`simulated_default_geometry`).
  - 채널별 noise는 음성 RMS 대비 약 −25 dB이다.
  - 30분 시나리오는 메모리 때문에 음원별로 따로 시뮬레이션해 합산했다(시작 시각을 1 sample 단위로 반올림한 것 외에는 동등).
- 채널 검증(45° 음원, mic0 기준 지연): 0 / −2.19 / −2.06 sample (이론값 0 / −2.3 / −2.3), 채널 RMS가 서로 다르다. mono 복제가 아니다.

| 파일 | 길이 | 구성 | sha256 |
|---|---|---|---|
| `scenario_A_4ch.wav` | 300 s | 23 발화(single 12, overlap 4, rapid 6, long 1), during_qwen 2, during_tts 2 | eec37ac1…4978b93 |
| `scenario_B_4ch.wav` | 1800 s | 138 발화(single 72, overlap 24, rapid 36, long 6), during_qwen 12, during_tts 12 | efcca022…f741b |

- 음성은 Zeroth-Korean test(CC BY 4.0)를 무음 구간을 잘라 사용했다.
- 각 시나리오의 ground truth와 checksum은 `data/scenario_*.json`에 있다.

## 5. VAD (기준: chunk p99 < 20 ms, 시작 p95 ≤ 100 ms, 종료 p95 ≤ 500 ms, drop 0, queue 증가 없음)

| 실행 | chunk 처리 p99 (capture→완료) | deadline miss (>20 ms) | drop | queue 최대 | 시작 p95 | 종료 p95 | 놓침 | 오검출 |
|---|---|---|---|---|---|---|---|---|
| X1 (VAD + Whisper, 10분) | 2.52 ms | 0 / 30,000 | 0 | 1 | 120.5 ms | 438.4 ms | 0 / 38 | 1 |
| X2 ×3 (+ODAS) | 2.23~2.37 ms | 0 | 0 | 0~1 | 120.4~121.1 ms | 437.5~437.6 ms | 0 | 1 |
| I30_t2 (전체, 30분) | 7.01 ms | 7 / 90,000 | 0 | 1 | **328.6 ms** | 441.5 ms | 0 / 119 | 3 |

- **chunk 처리, drop, queue, 종료 지연은 PASS.**
- **시작 지연은 FAIL.** 조용한 상태에서도 p95가 120 ms로 기준 100 ms를 넘는다. p50은 57~59 ms이다.
  - 원인: 20 ms frame 2개 연속 확인 + WebRTC VAD 판정 지연. 시작 확인 frame을 1개로 줄이면 오검출이 늘어나는데, 이 trade-off는 측정하지 않았다.
- I30에서 시작 p95가 328 ms로 커진 원인은 두 가지다. 겹침 발화 영역, 그리고 TTS 재생 중 echo gating(사람 음성이 echo의 4배를 넘어야 인정)이다. 최대 1.03 s.
- 오검출 1회는 모든 실행에서 시나리오 시작 0.04 s 시점에 생긴다(noise 시작 과도 현상). I30의 나머지 2회는 TTS echo에 의한 것이다.

## 6. 상주형 Whisper (기준: VAD→ASR start p95 ≤ 200 ms, RTF p95 < 0.7, final p95 ≤ 1 s 목표, audio loss 0, 재시작 0)

| 실행 (worker, 배치) | 발화 수 | VAD→ASR start p95 | RTF p50 / p95 | first partial p95 | final(발화 종료 후) p50 / p95 | final 대기 p50 | CER 평균 | audio loss | 재시작 |
|---|---|---|---|---|---|---|---|---|---|
| X1 (v3, 배치 없음) | 82 | 1.27 ms | 0.62 / 2.59 | 9.7 s | 10.9 / 29.7 s | 7.9 s | 0.25 | 0 | 0 |
| X2 t1~3 (v3, 배치 없음, +ODAS) | – | 1.05~1.35 ms | 0.60 / 2.60~2.67 | 9.8~10.2 s | – / 29.8~30.0 s | 9.2~9.3 s | 0.25 | 0 | 0 |
| C1 t1~3 (v3, A78) | – | 2.8~3.2 ms | 0.339 / 1.49~1.55 | 6.9~7.3 s | 4.2~4.4 / 14.3~14.6 s | 2.0~2.1 s | 0.25 | 0 | 0 |
| W4 t1~3 (v4, A78) | – | 2.6~3.4 ms | 0.323~0.325 / 1.49~1.53 | 6.1~6.3 s | 3.3~3.4 / 12.2~12.5 s | 1.3~1.4 s | 0.25 | 0 | 0 |
| I30_t2 (v4, A78, 전체 부하) | 231 | 3.15 ms | 0.325 / 1.60 | 6.4 s | 2.9 / 6.5 s | 0.7 s | 0.23 | 0 | 0 |

- 모델 로드: 0.12~0.14 s, 실행마다 1회.
- 메모리(I30, 30분 동안 231발화 후): whisper_worker RSS 104 → 224 MB, PSS 101 → 221 MB. 기울기 +3.1 MB/min이고 30분 동안 계속 증가했다. 원인은 분석하지 않았으며(**INCONCLUSIVE**), 장시간 soak에서 확인이 필요하다.
- 판정:
  - VAD→ASR start, audio loss 0, 재시작 0: **PASS**
  - RTF p95 < 0.7: **FAIL**
  - final p95 ≤ 1 s: **FAIL**
- 원인: whisper base encoder의 고정 비용(ctx 1000 기준 발화당 약 1.8~2.1 s, A78 4 threads)과 partial이 decoder를 점유하는 시간.
  - 발화가 5~8 s마다 들어오면 decoder 사용률이 1에 가까워진다.
  - 긴 발화와 짧은 발화가 섞이면 대기가 생긴다.
- I30_t2가 W4보다 final이 짧은 이유는 시나리오 B의 발화 간격 차이로 보이며 검증하지 않았다(커널도 다름).

## 7. ODAS + Whisper (10분 × 3, X2)

| 실행 | ODAS 출력 | ODAS 지연 p50 / 최대 | 지연 추세 | 입력 queue 최대 | drop | ODAS CPU | Whisper RTF p95 | VAD 시작 p95 |
|---|---|---|---|---|---|---|---|---|
| X2_t1 | 125.0/s | 48.4 / 105.2 ms | +0.07 ms/min | 0 | 0 | 12.4 % | 2.67 | 121.1 ms |
| X2_t2 | 125.0/s | 48.4 / 106.0 ms | +0.07 ms/min | 0 | 0 | 12.5 % | 2.66 | 120.4 ms |
| X2_t3 | 125.0/s | 48.4 / 105.0 ms | +0.08 ms/min | 0 | 0 | 12.5 % | 2.60 | 120.8 ms |

- ODAS 지연은 오디오 frame 시각에서 JSON 수신까지(8 ms hop, frameSize 256 포함).
- ODAS는 실시간 입력 속도를 유지하고(125/s 고정), 입력 drop 0, queue 누적 없음이다: **PASS**.
- **Whisper RTF p95 < 0.7은 FAIL**이다. 원인은 ODAS가 아니라 Whisper가 A55에 배치된 것이다.
  - 배치 없음 조건에서 A55 클러스터 사용률 71 %, A78(cpu4-6) 7 %였다.
  - ODAS를 뺀 X1도 결과가 같다.
- 코어별 사용률과 주파수는 `results/summary/X2-*.json`의 `system.core_util_avg_pct`와 `cluster_freq_avg_mhz`에 있다.

## 8. CPU affinity (5분 × 3, Whisper + ODAS + VAD + TTS 30 s 주기)

| 조건 | 배치 | Whisper RTF p50 평균 (CV) | RTF p95 (3회) | p95 CV | final p95 | TTS RTF p95 | VAD miss 합 | drop | ODAS queue | 시작 CPU 온도 |
|---|---|---|---|---|---|---|---|---|---|---|
| C0 | 없음 | 0.593 (2.7 %) | 1.53 / 2.72 / 2.62 | 23.6 % | 14.6~29.6 s | 0.34 / 0.71 / 0.72 | 1 | 0 | ≤1 | 51~54 °C |
| **C1** | Whisper 4-7, 나머지 0-3 | **0.339 (0.0 %)** | 1.49 / 1.50 / 1.55 | **1.8 %** | 14.3~14.6 s | 0.81 / 0.83 / 0.78 | 0 | 0 | ≤1 | 53~57 °C |
| C2 | Whisper 4-7, ODAS/VAD/producer 0-1, TTS 2-3 | 0.339 (0.3 %) | 1.47 / 1.53 / 1.49 | 1.7 % | 13.5~14.5 s | 0.83 / 0.82 / 0.82 | 2 | 0 | ≤1 | 49~54 °C |

- 선택 기준 결과:
  - audio drop 0: 세 조건 모두 PASS
  - Whisper RTF p95 < 0.7: 세 조건 모두 FAIL
  - ODAS queue 미누적: PASS
  - TTS RTF < 1: PASS
  - CV < 20 %: C1·C2 PASS, C0 FAIL
- **C1을 선택했다.** C2는 TTS가 개선되지 않았고 VAD deadline miss가 2회 늘었다.
- C0이 불안정한 이유: 스케줄러가 Whisper thread를 A55와 A78 중 어디에 두는지가 실행마다 달랐다(C0 t1은 A78 65 %, t3는 A78 7 %).
- 그 대가로 TTS는 A55로 밀려 RTF p95가 0.34 → 0.8로 나빠졌다.

### 8.3 VAD 감지 지연이 큰 경우
- I30_t2의 Qwen 취소 trial 중 한 번은 사람 발화 → VAD가 5.8 s였다. 해당 발화가 TTS 재생 중에 시작되어 echo gating에 걸린 것으로 보인다(같은 시나리오 구간에 tts 태그가 있음).
- 이 trial은 첫 1초 보존에도 실패했다(14/15).

## 9. TTS barge-in (software gating simulation, BI_t2: 25회)

- TTS echo는 −20 dB로 마이크 신호에 혼합했다.

| 항목 | 결과 | 기준 | 판정 |
|---|---|---|---|
| 사람 발화 → VAD | p50 97 ms, p95 150 ms | – | – |
| VAD → TTS 정지 | p95 5.1 ms | – | – |
| VAD → ASR 재개 | p95 3.4 ms | ≤ 500 ms | PASS |
| 사람 음성 손실 | 0 / 25 (pre-roll이 발화 시작을 포함) | 0 | PASS |
| TTS 문장의 ASR 재입력 | 사람 발화 trial에서 0. 하지만 **echo만으로 ASR이 시작된 경우 11회**이고, 일부 transcript에 TTS 문장 조각이 들어 있다("남은 시간이 삼 분" → "3분의 3분의…", I30의 "고데장 시간이 있습니다") | 0 | **FAIL** |

- 1차 실행(BI, 18회)도 결과가 같았다: 재개 p95 3.8 ms, 손실 0, echo 오판 6.
- 결론:
  - 사람 발화가 감지된 뒤의 전환(정지, 재개)은 수 ms 안에 이루어진다.
  - 에너지 비율 기반의 software gating만으로는 echo를 막지 못한다. 실제 장치에는 AEC(echo 제거)나, 재생 중에는 ASR 결과를 버리는 정책이 필요하다.

## 10. Qwen

### 10.1 prompt 크기 (단독, 10회씩, 기존 llama-server)

| 조건 | 입력 token | prompt 처리 p50 | TTFT p95 | 전체 p95 | 출력 token | tok/s | JSON 유효 | GPU 최고 온도 |
|---|---|---|---|---|---|---|---|---|
| QP1 JSON schema, max 16 — short | 129 | 1.74 s | 1.79 s | 4.82 s | 16 (잘림) | 5.5 | **0/10** | 63 °C |
| QP1 — medium | 262 | 4.37 s | 4.43 s | 7.43 s | 16 (잘림) | 5.5 | 0/10 | 65 °C |
| QP1 — existing | 520 | 8.53 s | 8.59 s | 11.30 s | 16 | 6.0 | 10/10 | 64 °C |
| QP2 공백 없는 GBNF, max 16 — short | 129 | 1.74 s | 1.79 s | 4.80 s | 16 (잘림) | 5.5 | 0/10 | 65 °C |
| QP2 — medium | 262 | 4.36 s | 4.42 s | 7.63 s | 16 | 5.0 | 10/10 | 61 °C |
| QP2 — existing | 520 | 8.54 s | 8.61 s | 11.23 s | 15 | 5.8 | 10/10 | 66 °C |
| **QP3 GBNF, max 24 — short** | 129 | 1.74 s | 1.79 s | **5.41 s** | 20 | 5.7 | **10/10** | 62 °C |
| QP3 — medium | 262 | 4.37 s | 4.43 s | 7.83 s | 17 | 5.1 | 10/10 | 61 °C |
| QP3 — existing | 520 | 8.54 s | 8.61 s | 11.21 s | 15 | 5.8 | 10/10 | 64 °C |

- **지시 대비 변경:** 예시 형식 `{"decision":"…","template":"…"}`은 Qwen tokenizer로 15~20 token이다. 그래서 16 token 제한으로는 JSON 100 % 유효를 달성할 수 없었다. 운영 후보는 max_tokens 24로 측정했다.
- JSON schema 모드에서는 모델이 공백에 token을 써서 잘렸다. 공백 없는 GBNF grammar로 바꿨다.
- **목표(전체 p95 ≤ 5 s)는 FAIL**이다. prompt 처리는 약 13.5 ms/token이고, 출력 생성이 약 3.6 s를 차지한다.
  - 판정: **Qwen synchronous intervention unsuitable**
  - 권고: 규칙 엔진이 즉시 개입(템플릿 TTS)하고, Qwen은 비동기로 문구 선택이나 후속 검토를 맡는다.

### 10.2 이벤트 기반 호출 (15분씩, 배경 부하: Whisper/ODAS/Vision/KoELECTRA/TTS, C1 배치)

| 조건 | Qwen 요청 / 완료 | 전체 p95 | GPU busy 평균 | GPU 최고 | ≥95 °C 시간 | thermal_pwrlevel 최대 | GPU clock 최소 |
|---|---|---|---|---|---|---|---|
| 기존 E5 (연속, 비교용) | – | 11.5 s | 97.6 % | 95.0 °C | 있음 | 1 | 700 MHz |
| QE Normal (120 s) | 7 / 6 | 5.81 s | **4.4 %** | 91.9 °C | 0 s | **0** | 315 MHz (idle) |
| QE Busy (30 s) | 29 / 22 | 5.79 s | 14.6 % | 94.6 °C | 0 s | **0** | 315 MHz (idle) |
| I30_t2 (120 s + 취소 trial 15회) | 26 / 11 | 5.70 s | 10.0 % | 94.2 °C | 0 s | 1 | 315 MHz |

- 요청이 없을 때 GPU busy가 내려가는 것을 확인했다(I30 취소 trial 직후 busy 0~50 %).
- 이벤트 기반 호출로 throttling이 사라졌다(QE 두 조건). I30에서는 짧은 순간 pwrlevel 1이 있었다.
- 측정 시간이 시나리오 3회 반복(900 s)이라, 완료된 요청 수가 적다(Normal 6건).

### 10.3 취소 (QC_t2: 24회, 연결 종료 + `/slots` 확인 + 직후 검증 요청)

| 항목 | 결과 | 기준 | 판정 |
|---|---|---|---|
| 발화 시작 → VAD | p50 66 ms, p95 121 ms | – | – |
| VAD → 취소 요청 | p50 약 1~3 ms | – | – |
| VAD → ASR start | p95 3.4 ms | ≤ 200 ms | PASS |
| 취소 명령 → 서버 실제 정지(`/slots` idle) | p50 5.50 s, p95 6.76 s, 최대 7.37 s | – | 서버 로그 `cancel_tasks: cancel task` 24회 |
| 첫 1초 보존 | 23/23 (실제 발화) | 20/20 | PASS |
| Qwen crash | 0 | 0 | PASS |
| 취소 후 다음 요청 | 24/24 성공 (2 token 요청, 약 0.30 s) | 20/20 | PASS |
| audio drop | 0 | 0 | PASS |

- 판정: **요청 단위 취소는 지원된다.** 서버를 종료할 필요가 없다.
- 단, 취소는 prompt 처리 batch가 끝난 뒤에 반영된다. 520 token prompt에서는 약 4~7 s 동안 GPU가 계속 일한다. 짧은 prompt(129 token, 처리 1.7 s)를 쓰면 이 꼬리가 짧아질 것으로 예상되지만 측정하지 않았다.
- 1차 실행(QC)은 검증 요청이 없어서 "다음 요청 성공"을 판정하지 못했다(INCONCLUSIVE). 그래서 QC_t2를 다시 실행했다.
- I30_t2 취소 15회: 서버 정지 p50 4.7 s / p95 8.3 s, 검증 요청 14/14 성공(1회는 실행 종료로 미확인), 첫 1초 보존 14/15.
- **설계 문제 발견:** Qwen 클라이언트가 취소 확인(`/slots` polling)을 하는 동안 다음 명령을 받지 못한다. 그래서 I30에서 Qwen 요청 전달 p99가 1.96 s, 최대 2.61 s였다. 취소 확인은 별도 thread로 분리해야 한다.

## 11. 얼굴 detector 선택 (`logs/vision/DET-detector-eval/`)

- AVA ActiveSpeaker val `z-fsLpGHq6o` 1460–1520 s, annotation이 있는 250 frame, GT 얼굴 1,767개.
- AVA는 모든 얼굴에 annotation이 있지 않으므로 precision은 하한값이다.

| detector | backend | F1 @0.5 | 최고 F1 (thr) | precision / recall @0.5 | FP/frame @0.5 | resize p50 | 추론 p50 / p95 | decode+NMS p50 | 프로세스 CPU |
|---|---|---|---|---|---|---|---|---|---|
| w8a8 | QNN HTP | 0.023 | 0.023 (0.3) | 0.012 / 0.251 | **143.5** | 4.98 ms | 1.27 / 1.77 ms | 6.85 ms | 91 % |
| float | TFLite CPU 2 threads | 0.173 | **0.249 (0.3)** | 0.261 / 0.130 | 2.6 | 4.45 ms | 22.5 / 50.4 ms | 0.62 ms | 174 % |

- w8a8은 F1이 float보다 10 %p 이상 낮고 FP가 2배를 넘는다 → **운영 후보에서 제외**.
- float CPU는 2 FPS deadline을 만족한다(I30: 추론 p95 108 ms, 전처리 p95 30 ms, deadline 100 %, 2.001 Hz) → **float CPU를 선택**.
- 두 모델 모두 256×256 입력이라 작은 얼굴의 recall이 낮다. 양자화 재학습은 하지 않았다.
- 평가 스크립트를 한 프로세스로 300 frame 돌리면 메모리(가상 메모리와 HTP 매핑)가 늘어 OOM으로 종료되었다(09:05, 이 스크립트만 종료). 그래서 50 frame 단위 batch 프로세스로 나눠 실행했다. 운영 파이프라인(I30)의 vision 프로세스에서는 같은 현상이 관측되지 않았다.

## 12. 모델 간 정보 전달 (I30_t2 기준, 일반 발화 trace 231개, 취소 trace 15 + QC_t2 24개)

| 경로 | 측정 | p50 | p95 | 기준 | 판정 |
|---|---|---|---|---|---|
| 1. audio chunk → VAD 완료 | chunk capture → VAD 처리 완료 | 1.52 ms | 4.71 ms (p99 7.01) | p99 < 20 ms | PASS |
| (내역) IPC queue (send → dequeue) | | 0.75 ms | 3.24 ms | – | – |
| (내역) VAD 연산 | | 0.18 ms | 0.39 ms | – | – |
| 2. VAD start → Whisper worker 수신 | UDS | 0.92 ms | 3.15 ms | ≤ 200 ms | PASS |
| 3. 4ch chunk → ODAS 결과 | audio frame 시각 → JSON 수신 | 52.2 ms (1 s 단위 p50의 중앙값) | 최대 135.5 ms | – | 실시간 유지 |
| 4. ODAS 근거 → 현재 화자 갱신 | | 87.5 ms | 104.1 ms | ≤ 500 ms | PASS |
| 4. 비전 근거(frame capture) → 현재 화자 갱신 | | 32.5 ms | 53.1 ms | ≤ 500 ms | PASS |
| (내역) 비전 publish → decision | 최신값 queue | 3.48 ms | 6.39 ms | ≤ 50 ms | PASS |
| (내역) ODAS publish → decision | 최신값 queue | 6.29 ms | 10.58 ms | ≤ 50 ms | PASS |
| 5. frame → detection → track → landmark → mouth | 후보 landmark: capture → mouth 결과 | 28.9 ms | 49.8 ms | 후보 p95 < 66 ms | PASS |
| (내역) detection 추론(float CPU) | | 85.3 ms | 108.4 ms | 2 FPS deadline | 100 % |
| (내역) tracker / landmark 추론 / mouth | | 0.23 / 1.01 / 0.55 ms | 0.85 / 1.77 / 1.01 ms | – | – |
| 6. Whisper final → KoELECTRA 결과 | | 8.55 ms | 10.60 ms | ≤ 100 ms | PASS |
| (내역) KoELECTRA 추론 / IPC 대기 | | 6.61 / 1.38 ms | 7.30 / 2.63 ms | – | queue 최대 0 |
| 7. KoELECTRA 결과 → Qwen 요청 | decision 처리 | 0.75 ms | 1.33 ms | ≤ 50 ms | PASS |
| (내역) Qwen 요청 → Qwen 프로세스 수신 | | 0.79 ms | 3.85 ms (p99 1.96 s) | ≤ 50 ms | p95 PASS, p99 FAIL(§10.3) |
| 8. Qwen 결과 → TTS 첫 오디오 준비 (cache) | | 3.3 ms | 267.7 ms | ≤ 1 s | PASS |
| 8'. 같은 경로, 실시간 합성 (QE, A55) | | 2.05 s | 2.51~2.94 s | ≤ 1 s | FAIL |
| 9. VAD → Qwen 취소 요청 | | 약 1.1~1.7 ms | 4.9 ms (최대 7.3) | – | – |
| 9. 취소 요청 → 서버 실제 정지 | | 4.7 s | 8.3 s | – | prompt 처리 종료 대기 |
| 10. barge-in: VAD → TTS 정지 / → ASR 재개 | | 2.9 / 1.5 ms | 4.9 / 1.7 ms | 재개 ≤ 500 ms | PASS |
| ASR partial / final → decision | | 1.26 / 1.42 ms | 2.79 / 3.24 ms | ≤ 50 ms | PASS |

- **stale state:**
  - decision은 이전 frame_id 이하의 결과를 적용하지 않는다.
  - 버려진 1,886건은 모두 같은 frame_id가 다시 publish된 경우였다(landmark tick 사이에 새 frame이 디코딩되지 않은 경우). 더 오래된 frame이 늦게 도착한 경우는 0건이다.
  - 따라서 오래된 상태로 덮어쓴 경우는 0이다: **PASS**.
- 최신값 queue에서 덮어쓴 개수: ODAS 83,294(125/s를 decision이 최신값만 읽음, 설계상 정상), vision 145.

### Latency waterfall (I30_t2, 중앙값 기준. 괄호는 모델 처리 / 전달·대기)

```
사람 발화 시작
 → VAD 시작 감지                +59 ms   (WebRTC VAD 2 frame 확인. 처리 0.2 ms, IPC 0.8 ms)
 → Whisper worker 수신          +0.9 ms  (UDS 전달, pre-roll 1 s 포함)
 → 첫 partial                   +4.1 s   (decode 약 1.8~2.1 s + 3 s 누적 대기)
 … 발화 종료
 → VAD 종료 감지                +408 ms  (300 ms 무음 hangover + 잔향)
 → final transcript             +2.9 s   (대기 0.7 s + decode 약 2 s)
 → KoELECTRA 결과               +8.6 ms  (추론 6.6 ms + IPC 1.4 ms + 기타)
 → decision → Qwen 요청         +0.75 ms (scripted 개입 시점인 경우)
 → Qwen 첫 token                +1.8 s   (prompt 129 token 처리)
 → Qwen 완료                    +5.6 s   (출력 약 20 token 생성 약 3.6 s)
 → TTS 첫 오디오 준비 (cache)   +3.3 ms
```

- 발화 종료부터 개입 음성이 준비되기까지: 약 0.4 + 2.9 + 0.01 + 5.6 s ≈ **8.9 s (중앙값)**.
- 이 중 IPC와 queue 전달은 10 ms 미만이다. 나머지는 모두 모델 처리이거나, decode·Qwen 생성을 기다리는 시간이다.

## 13. 최종 30분 통합 실험 (I30_t2, scenario_B 1800 s, C1 배치, worker v4, float detector, TTS cache)

- 이벤트 발생 수:
  - Qwen 실행 중 신규 발화(취소) 15회 (기준 ≥ 5)
  - 겹침 발화 12쌍 (≥ 3)
  - TTS barge-in 11회 (≥ 3)
  - 짧은 연속 발화 36, 긴 발화 6, 일반 발화 72
  - Qwen 이벤트(120 s) 11회 완료
- 첫 실행(I30)은 보드 분리 때문에 약 11분에 중단했다(`STOPPED_EARLY.txt`, INCONCLUSIVE). 재부팅 후 1084 커널에서 I30_t2로 처음부터 다시 실행했다.

| 기준 | 결과 | 판정 |
|---|---|---|
| audio drop = 0 | VAD 0, ODAS 입력 0, seq gap 0 | PASS |
| Whisper RTF p95 < 0.7 | 1.60 (p50 0.325) | FAIL |
| VAD → ASR start p95 ≤ 200 ms | 3.15 ms | PASS |
| ODAS queue 미누적 | 최대 1, 125.0/s, 지연 추세 +0.001 ms/min | PASS |
| Face Detection 2 FPS deadline 100 % | 100 % (3,621회, 2.001 Hz) | PASS |
| 후보 Landmark p95 < 66 ms | 49.8 ms (capture → mouth 결과), 14.0 Hz | PASS |
| KoELECTRA queue 미누적 | 최대 0 | PASS |
| 일반 handoff p95 ≤ 50 ms | §12 IPC 구간 모두 ≤ 10.6 ms. 단 Qwen 명령 전달 p99 1.96 s | PASS (p99 예외) |
| Whisper final → KoELECTRA p95 ≤ 100 ms | 10.6 ms | PASS |
| KoELECTRA → Qwen start p95 ≤ 50 ms | 1.33 ms (decision) / 수신까지 p95 3.85 ms | PASS |
| Qwen → TTS first audio p95 ≤ 1 s | 267.7 ms (cache) | PASS (cache 조건) |
| stale state overwrite = 0 | 0 | PASS |
| barge-in ASR 복귀 p95 ≤ 500 ms | 1.7 ms | PASS |
| MemAvailable 최소 1 GB | 3,521 MB, swap 0 | PASS |
| OOM / crash = 0 | OOM 0. 9개 프로세스 rc 0. whisper/llama는 종료 시 SIGTERM으로 정리 | PASS |
| Qwen 전체 ≤ 5 s | p95 5.70 s | **Qwen synchronous intervention unsuitable** |
| VAD 시작 p95 ≤ 100 ms | 328.6 ms | FAIL |
| 발화 종료 → final ≤ 1 s (목표) | p95 6.47 s | FAIL |
| TTS echo의 ASR 유입 | echo만으로 ASR 시작 2회 | FAIL |

- 시스템:
  - CPU 평균 58.6 %, p95 79.8 %, 최대 95.2 %
  - 클러스터 사용률: A55 48.8 %, A78(4-6) 67.8 %, cpu7 69.9 %
  - 평균 주파수: 1924 / 2157 / 2312 MHz
  - 최고 온도: CPU 96.6 °C, GPU 94.2 °C, NSP 73.3 °C, DDR 86.4 °C
  - GPU busy 평균 10.0 %
- 프로세스 PSS 최대:
  - llama-server 1,297 MB (모델을 처음 쓸 때 mmap 영역이 올라오며 66 → 443 MB → 최대)
  - whisper_worker 221 MB, ffmpeg 191 MB, ODAS 13 MB
  - Python 프로세스 9개 합계 PSS 약 245 MB 이하

## 14. 결론: 조건부 가능

다음 조건이 지켜지면 실제 상태 전환 구조로 단일보드 운영이 가능하다. 이번 측정에서 crash·OOM·drop·queue 누적 없이 30분을 유지했다.

1. **Whisper는 A78(cpu4-7)에 고정**하고 나머지 audio·control은 A55에 둔다(C1). 고정하지 않으면 실행마다 RTF가 2배 가까이 흔들린다.
2. **ASR 응답성 목표를 바꾼다.** whisper base CPU의 final 지연은 p50 약 3 s, p95 약 6.5 s이다. RTF p95 < 0.7과 final ≤ 1 s는 현재 구성으로 달성하지 못한다. 대안(미측정):
   - partial 비활성화나 빈도 축소
   - 더 작은 모델(tiny)
   - HTP/GPU 기반 ASR
   - 긴 발화 분할
3. **Qwen은 동기 개입에 쓰지 않는다.** 규칙 엔진이 즉시 템플릿을 선택하고 cache된 TTS로 개입하며(Qwen → TTS 3 ms), Qwen은 비동기 판단에만 쓴다. 호출 간격은 30 s 이상이어야 GPU throttling이 없었다.
4. **개입 문구는 미리 합성해 둔다.** 실시간 합성은 A55에서 2~3 s가 걸린다.
5. **echo 대책이 필요하다.** AEC가 없는 software gating으로는 TTS echo가 ASR로 들어간다(BI 11회, I30 2회). 재생 중 ASR 결과를 폐기하거나 하드웨어 AEC가 필요하다.
6. **Qwen 클라이언트의 취소 확인은 비동기로 처리한다.** 그리고 취소가 prompt 처리 종료 후에야 반영된다는 점(최대 약 8 s GPU 점유)을 감안한다. 짧은 prompt를 쓴다.
7. **얼굴 검출은 float CPU detector, 2 FPS.** w8a8은 쓸 수 없다.
8. **VAD 시작 지연(p95 120 ms)은 기준 100 ms를 넘는다.** 시작 확인 frame 수를 조정하는 실험이 필요하다.

## 15. 3시간 soak 계획 (실행하지 않음, 승인 대기)

30분 통합 실험이 안정적으로 끝났으므로 계획만 제안한다.

- 구성: I30_t2와 동일(scenario_B 6회 반복, 3 h). 처음 30분은 안정화 구간으로 분리한다. 종료 후 20분 cooldown 동안 회복량을 측정한다.
- 추가 수집:
  - `/proc/meminfo`: Cached, Buffers, Slab, SReclaimable, Shmem, PageTables
  - 프로세스별 RSS·PSS·Private_Dirty(이미 수집 중)
  - KGSL 메모리(`/sys/class/kgsl/kgsl/page_alloc` 등 읽을 수 있는 항목)
  - Qwen 호출 횟수별 llama-server PSS
- 판정 규칙: 지시서 §17과 같다(PSS 지속 증가 → userspace leak 의심 등).
- 특히 확인할 항목: whisper_worker RSS가 30분 동안 +120 MB(+3.1 MB/min) 증가한 현상.
- 필요 시간: 약 3시간 50분 (안정화 30분 + 측정 3시간 + cooldown 20분). 저장 공간 약 1 GB.
- 승인 요청: **3시간 이상 실험이므로 승인 후 실행한다.**

## 16. 제한사항

1. 오디오는 합성 데이터이다(낭독 음성 + 방 시뮬레이션 + 단순 echo). 실제 회의 대화, 실제 마이크 배열, 실제 스피커 echo 경로가 아니다.
2. I30_t2(1084 커널)와 나머지 실험(1080 커널)은 커널이 다르다. backend와 단독 성능은 같게 재확인했다.
3. Qwen 출력 token 제한을 16에서 24로 바꿨다(§10.1).
4. 상주형 Whisper worker는 여러 번 개선했다(v1~v4). 비교 실험(X1/X2/C*)과 최종 실험(W4/I30)의 worker 버전이 다르며, 표에 명시했다.
5. IoU tracker는 ByteTrack을 단순화한 버전이다. mouth motion은 MAR 표준편차 기반이며 정확도는 평가하지 않았다.
6. 실제 스피커 출력은 하지 않았다. TTS 재생은 공유 메모리 신호를 마이크에 혼합해 시뮬레이션했다.
7. KoELECTRA 분류 결과와 Qwen 판단 품질은 평가하지 않았다.
8. QE 실험은 15분, 완료 요청 6~22건으로 표본이 작다.
9. DoA 정확도, HTP 사용률, DDR 대역폭은 측정하지 않았다.
10. detector 평가 스크립트의 메모리 증가 원인은 규명하지 못했다(batch로 우회).

## 17. 재현

```bash
cd ~/rubik-model-collision-followup
.venv/bin/python src/gen_scenario.py scenario_A 300; .venv/bin/python src/gen_scenario.py scenario_B 1800
W=~/rubik-model-collision/models/whisper.cpp
g++ -O2 -std=c++17 -I$W/include -I$W/ggml/include src/whisper_worker_v4.cpp -o bin/whisper_worker_v4 -L$W/build/bin -lwhisper -lpthread -Wl,-rpath,$W/build/bin
# ODAS copy with sprintf fix: cp -r ~/rubik-model-collision/models/odas models/odas_fixed; git -C models/odas_fixed apply ../../configs/odas_sprintf_fix.patch; cmake build
AFF='{"whisper": "4-7", "odas": "0-3", "vad": "0-3", "tts": "0-3", "producer": "0-3", "decision": "0-3"}'
AFF="$AFF" DET=float_cpu QPROMPT=short scripts/run_followup_seq.sh "X1 X2 C0 C1 W4 QP3 QC BI QEN QEB I30"
C2_AFF='{"whisper": "4-7", "odas": "0-1", "vad": "0-1", "producer": "0-1", "decision": "0-1", "tts": "2-3"}' scripts/run_followup_seq.sh C2
.venv/bin/python src/whisper_ctx_sweep.py logs/asr_design/ctx_sweep_A78 15 0,500,750,1000,1500 4 4-7
for lo in 0 250 500 750 1000 1250; do .venv/bin/python src/detector_eval.py logs/vision/DET 300 $lo $((lo+250)); done
.venv/bin/python src/detector_eval.py logs/vision/DET 300 merge
.venv/bin/python src/analyze_followup.py      # -> results/summary/<run>.json
```
`scripts/run_exp.py`는 실행마다 정확한 명령, 입력 checksum, 시작 온도, trial 번호, 종료 코드를 `run_meta.json`에 기록하고, 기존 실행 폴더는 덮어쓰지 않는다.
