# stt_engine_compare — 받아쓰기 모델 비교

- 언제: 2026-11-18, RUBIK Pi 3 CPU 큰 코어 4개(NPU Whisper만 NPU)
- 질문: Whisper base는 실제 낭독에서 글자 오류가 약 20%다. 실시간을 지키면서 더 정확한 모델이 있는가
- 평가 세트: Zeroth-Korean test 깨끗한 음성 100문장, 방 안 시뮬레이션 72문장, 직접 녹음 20문장

## 결과 (글자 오류율)

| 모델 | 깨끗한 음성 | 방 안 | 직접 녹음 | 처리 시간 ÷ 음성 길이 |
|---|---|---|---|---|
| Whisper base | 13.1% | 19.2% | 20.6% | 0.45 |
| Whisper small (빠른 설정 + 반복 제거) | 8.2% | 12.2% | 22.2% | 0.49 |
| **SenseVoice-small int8** | **2.4%** | **2.6%** | **11.8%** | **0.05** |
| 한국어 Zipformer (offline / streaming) | 34% / 72% | 82% / 98% | - | 0.04 / 0.16 |
| NPU Whisper-Small | 42% | 51% | 53% | 0.23 |

GPU(OpenCL)로 빌드한 Whisper는 CPU보다 4~30배 느려서 쓰지 않았다.

## 파일

| 위치 | 무엇 |
|---|---|
| `build_set.py` | 평가 세트 만들기 |
| `run_stt.py` | 모델별 실행 |
| `npu_whisper.py` | NPU Whisper 실행 코드 |
| `summarize.py` | 오류율 · 속도 요약 |
| `plan_*.sh`, `run_*.sh` | 차례로 돌리는 스크립트 |
| `E12/` | Whisper small 빠른 설정 측정(`quick_greedy.py`), GPU Whisper가 죽는 원인을 찾던 코드(`dbg/segv.c`) |

## 이어진 것

SenseVoice-small int8을 서비스 받아쓰기로 정했다. `app/input/board_live.py`가 같은 모델과 설정(`language=ko`, `use_itn=True`)을 쓴다.

## 저장소에 없는 것

입력 데이터 · 원본 출력 · 로그 · 녹음 · 모델은 `.gitignore` 원칙대로 넣지 않았다. 코드 안의 경로(`~/…`)는 보드에서 돌리던 위치 그대로다.
