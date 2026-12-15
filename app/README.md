# app — 보드에서 실제로 도는 서비스

RUBIK Pi 3 위에서 도는 회의 진행 보조. 휴대폰 브라우저로 접속한다(같은 와이파이, PIN).
발표 순서(입력 → 이탈 판단 → 개입 → 기록)와 폴더가 1:1로 맞는다.

| 폴더 | 무엇 | 도는 칩 |
|---|---|---|
| `server/` | 웹 서버 · 회의 상태 · 휴대폰 화면(`web/`) | CPU |
| `input/` | 마이크 · 카메라 실시간 입력, 화자 분리(소리 방향 + 입 움직임), 받아쓰기(SenseVoice), LED | CPU · NPU |
| `detection/` | 분류기(안건 관련 확률) · Qwen 판단 · 안건 전환 말 | NPU · GPU |
| `intervention/` | 진행 보조 본체 · 말 끝 판단(Smart Turn) · 말할지 검사 · 문장 틀 · TTS | CPU |
| `records/` | 결정 후보 카드(규칙 v2) · 중간 정리 | CPU |
| `deploy/` | 보드 찾기 · 연결 · 배포 · 점검 (맥에서 실행) | 맥 |

## 파일

| 파일 | 하는 일 |
|---|---|
| `server/meet_server.py` | 서비스 입구. 회의 시작 · 자리 등록 · 안건 넘기기 · 결정 후보 카드 · 회의 끝 기록. `board_live.py`를 띄우고 그 출력을 받는다 |
| `server/web/index.html` | 휴대폰 화면 (발언 비율 · 결정 후보 · 회의록) |
| `input/board_live.py` | 마이크 · 카메라 → 화자 분리 → 받아쓰기 → 진행 보조(`facilitator.py`)로 넘김 |
| `input/doa_logger.py` | ReSpeaker 마이크의 소리 방향(DOA) 읽기 |
| `input/mic_led.py` | 마이크 LED (주황 = 딴 얘기 이어짐) |
| `input/cam_live.py` | 카메라 입 움직임 — `board_live.py`가 따로 프로세스로 띄움 (얼굴 검출 · 입 랜드마크 모두 NPU) |
| `input/cam_mouth.py` · `yunet_npu.py` | 360° 화면 펴기 · 입 움직임 계산 / YuNet 얼굴 검출 NPU (`cam_live.py`가 부름) |
| `detection/cls_board.py` | 분류기 CPU 판 (ONNX) |
| `detection/cls_npu.py` | 분류기 NPU 판 (TFLite int8 + QNN) |
| `detection/qwen_board_run.py` | Qwen 판단 요청 · 응답 해석 (llama-server, GPU) |
| `detection/qwen_system_v01.txt` | Qwen 판단 시스템 프롬프트 |
| `detection/agenda_cue.py` | "다음은 ○○ 얘기" 같은 전환 말로 안건 바로 바꾸기 |
| `intervention/facilitator.py` | 진행 보조 본체: 분류기 → 기준 초 → Qwen → 말할지 → 말 끝 틈에 TTS |
| `intervention/smart_turn.py` | 말 끝남 판단 (Smart Turn v3.2) |
| `intervention/speak_gate.py` | 말하기 전 검사 (이미 누가 돌아가자고 했나 등) |
| `intervention/say_template.py` | 개입 문장 틀 |
| `intervention/tts_typecast.py` | Typecast 목소리 (키는 보드 파일에만, 저장소에 없음) |
| `records/decision_rules.py` · `decision_cards.py` | 결정 · 할 일 후보 규칙(v2)과 카드 |
| `records/mid_summary.py` | 결정 구 찾기 (카드 · 중간 정리가 같이 씀) |
| `deploy/deploy_service.sh` | 맥 → 보드 배포 (.new로 보내 컴파일 확인 뒤 바꿈, 이전 판은 `.bak_<날짜_시각>`) |
| `deploy/connect_board.sh` · `find_board.sh` · `check_board.sh` | 보드 주소 찾기 · 연결 · 점검 |

## 모듈 찾는 법

- **저장소에서**: 입구 파일(`meet_server.py` · `board_live.py` · `facilitator.py`)이 옆 폴더(`input` · `detection` · `intervention` · `records` · `server`)를 `sys.path`에 넣는다. 어느 폴더에서 실행해도 서로 찾는다.
- **보드에서**: 보드는 예전 폴더 배치를 그대로 쓴다. `deploy_service.sh`가 저장소 배치를 보드 배치로 옮겨 올린다.

| 저장소 | 보드 |
|---|---|
| `server/meet_server.py` · `server/web/index.html` · `input/board_live.py` · `input/mic_led.py` · `intervention/facilitator.py` · `intervention/tts_typecast.py` | `~/meeting_ai/데모/` |
| `records/*.py` · `detection/agenda_cue.py` | `~/meeting_ai/파이프라인/` |
| `detection/qwen_board_run.py` · `qwen_system_v01.txt` · `intervention/smart_turn.py` · `speak_gate.py` · `say_template.py` | `~/meeting_ai/파이프라인/` (배포 스크립트가 올리지 않음 — 처음에 손으로 둔 것) |
| `detection/cls_board.py` · `cls_npu.py` | `~/meeting_ai/분류기/` (배포 스크립트가 올리지 않음) |
| `input/doa_logger.py` | `~/meeting_ai/` (배포 스크립트가 올리지 않음) |
| `input/cam_live.py` · `cam_mouth.py` · `yunet_npu.py` | `~/meeting_ai/E13/` — cv2가 든 그 폴더의 `.venv`로 돈다 (배포 스크립트가 올리지 않음) |

## 보드에만 있는 것 (저장소에 없음)

| 무엇 | 보드 경로 |
|---|---|
| Qwen2.5-1.5B LoRA v0.2 (q4_0 GGUF) | `~/qwen/lora/qwen2.5-1.5b-lora-v02-q4_0.gguf` |
| llama.cpp (`llama-server`, GPU 빌드) | `qwen_board_run.py`의 `LLAMA` |
| 분류기 (TFLite int8 · ONNX · 토크나이저) | `~/meeting_ai/분류기/` |
| SenseVoice-small int8 (받아쓰기) | `~/stt_eval/models/sherpa-onnx-sense-voice-…-2024-07-17/` |
| 카메라 모델 — YuNet int8 TFLite · 입 랜드마크(MediaPipe w8a8) | `~/meeting_ai/E13/yunet_288x2080_full_integer_quant.tflite` · `~/rubik-model-collision/models/vision/w8a8/mediapipe_face-tflite-w8a8/` |
| Smart Turn v3.2 | `~/meeting_ai/모델/smart-turn/smart-turn-v3.2-cpu.onnx` |
| VITS 한국어 TTS (Typecast가 안 될 때) | `~/rubik-model-collision/models/tts/vits-mimic3-ko_KO-kss_low/` |
| NPU 실행 코드 `tflite_qnn` | `~/rubik-model-collision/src/` |
| 파이썬 환경 | `~/meeting_ai/venv/` — numpy · onnxruntime · tokenizers · transformers · sherpa-onnx · pyusb |
| PIN · Typecast 키 | `~/meeting_ai/데모/서비스/settings.json` · `~/meeting_ai/.secrets/` |

## 맥에서 시험 (보드 없이)

저장된 세션 폴더(`utts.jsonl` · `diar.jsonl`)를 실제 시간처럼 흘리는 가짜 보드로 서버 · 화면 · 결정 카드를 시험한다. 모델은 쓰지 않는다.

```bash
python3 app/server/meet_server.py --fake <세션 폴더> --fake-speed 4 --host 127.0.0.1 --root <시험용 빈 폴더>
```

`--root` 아래 `서비스/settings.json`에 시험용 PIN이 새로 생긴다. 세션 기록은 회의 내용이라 저장소에 넣지 않는다.

## 배포

```bash
bash app/deploy/connect_board.sh      # 보드 주소를 찾아 app/deploy/.board_host에 적음 (git에 안 올라감)
bash app/deploy/deploy_service.sh     # 회의 중이면 올리지 않음
```
