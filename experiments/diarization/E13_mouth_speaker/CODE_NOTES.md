# 입 움직임 화자 판단 (화자 분리 2단계 시제품)

실험: E13 입 모양 화자(실험 기록 `실험/E13_입모양_화자/`는 올리지 않음). 형식 약속: [문서/14 §4](../../../docs/04_hardware/14_화자분리_동기녹화.md).
**맥에서 녹화 자료로 돌리는 오프라인 시제품이다.** 보드 실시간판은 아직 없다(E13 README §8 후보·조건).

```
녹화 영상(두 띠 360°) ──cam_mouth.py──▶ cam.jsonl (프레임마다 얼굴별 각도·입 움직임·머리 방향)
                                              │
signals.jsonl (20ms 소리 크기+칩 방향) ──compare_mic.py──▶ compare.json (1단계와 비교), spk.jsonl (융합 시제품), RTTM, 사례 그림
                     └ 1단계는 app/input/board_live.py의 Diarizer를 그대로 가져다 씀
```

## 설치 (2026-11-18, 맥)

프로젝트 안 가상환경 `experiments/diarization/E13_mouth_speaker/.venv` (338MB, 시스템·conda 파이썬은 건드리지 않음)

```bash
python3 -m venv experiments/diarization/E13_mouth_speaker/.venv
experiments/diarization/E13_mouth_speaker/.venv/bin/pip install mediapipe
```

설치된 것: mediapipe 1.2.3, opencv-contrib-python 5.1.0.95, numpy 2.5.5, matplotlib, absl-py, flatbuffers, sounddevice 등 mediapipe가 끌어온 것.

모델 (`models/`, 4MB, 공식 배포처)

| 파일 | 출처 | SHA-256 앞 12자리 |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` (0.23MB) | github.com/opencv/opencv_zoo `models/face_detection_yunet/` | `8f2383e4dd3c` |
| `face_landmarker.task` (3.6MB) | storage.googleapis.com/mediapipe-models `face_landmarker/float16/latest/` | `64184e229b26` |

## 실행 (trial01)

```bash
experiments/diarization/E13_mouth_speaker/.venv/bin/python app/input/cam_mouth.py --replay 데이터/녹화/trial01/replay --out 실험/E13_입모양_화자/결과/trial01
```

```bash
experiments/diarization/E13_mouth_speaker/.venv/bin/python experiments/diarization/E13_mouth_speaker/compare_mic.py --signals 데이터/녹화/trial01/replay/signals.jsonl --cam 실험/E13_입모양_화자/결과/trial01/cam.jsonl --seats "참석자 1:33.5:6.9,참석자 2:295.2:280.9" --video 데이터/녹화/trial01/replay --out 실험/E13_입모양_화자/결과/trial01
```

보드 속도 후보: `--det-every 8`(얼굴 검출을 8프레임에 한 번, 사이는 직전 상자), `--no-blend`(표정 값 끔), `--max-frames 400`. 점수 정의 후보 비교는 `score_variants.py`(같은 인자 + `--out variants.json`).

다른 영상은 `--mjpeg 파일 --times 시각파일`(줄마다 epoch ms). 원본 `av.mkv`는 보드에서 `ffmpeg -i av.mkv -map 0:v -c copy video.mjpeg`와 `ffprobe -select_streams v -show_entries packet=pts_time -of csv=p=0 av.mkv`로 프레임과 시각을 꺼내면 된다(시각은 초 단위라 ×1000).

## cam_mouth.py — 하는 일

1. 위 띠(0~180°)와 아래 띠(180~360°)를 옆으로 이어 360° 한 줄로 만들고, 끝에 앞쪽 29°를 덧붙인다 → 0°·180° 이음매에 걸친 얼굴도 온전히 한 번에 잡힌다.
2. YuNet으로 얼굴을 찾고, 각도가 8° 안으로 겹치면 크고 확실한 쪽만 남긴다(이음매에 앉은 사람이 양쪽에 잡히므로).
3. 얼굴 상자의 2배로 잘라 MediaPipe Face Landmarker → `open` = 입술 안쪽 위아래 거리 ÷ 입꼬리 안쪽 거리, `jaw` = jawOpen 표정 값, `yaw` = 머리 좌우.
4. 각도로 같은 사람을 이어 `id`(20° 안, 3초 안). `mouth` = **지난 0.6초 `open`의 표준편차 ÷ 0.1**(0~1). 웃기만 하면 입이 벌어져도(`open` 큼) 움직이지 않으니 `mouth`는 낮다.

`cam.jsonl` 한 줄 — 앞 6개는 문서/14 §4-3 약속, 뒤 3개는 덧붙인 필드

```json
{"t_ms": 1794404911965, "faces": [{"id": 1, "deg": 283.5, "mouth": 0.997, "yaw": -17.3, "box": [1013, 659, 181, 194], "strip": 1, "open": 0.27, "jaw": 0.006, "det": 0.929}]}
```

`box`는 원본 1920×1080 화면 좌표(이음매에 걸치면 그 띠 안으로 자름). `t_ms`는 프레임 시각 그대로이고, 영상 지연(약 50ms)은 합칠 때(`compare_mic.py --lag-ms`) 뺀다.

## compare_mic.py — 하는 일

- 1단계 `Diarizer`(board_live.py)를 신호에 그대로 돌리고, 영상 프레임 시각 − 50ms의 소리 칸과 맞춘다.
- 얼굴 ↔ 자리: 자리의 카메라 각도에서 25° 안의 가장 가까운 얼굴.
- 은 라벨(마이크가 확실한 칸)로 Q1 검출률, Q2 짝 비교·AUC, Q3 시간 어긋남, Q4 1단계와 카메라가 다른 순간을 낸다(E13 README §2).
- 융합 시제품 `spk.jsonl`: A(마이크 우선 — 1단계가 미등록 방향이면 카메라, 두 입이 다 움직이면 겹침), B(둘이 다르면 카메라) 두 규칙을 비교하고 A를 쓴다.
- `spk.jsonl`의 `conf`는 아직 정의하지 않아 `null`이고, 덧붙인 `src`는 근거(`mic+cam` / 카메라 프레임이 0.3초 넘게 없으면 `mic`). `compare.json`에는 규칙 C(카메라는 1단계 불명일 때만)도 같이 센다.
- iCloud가 입력을 비워 두면(`ls -lO`에 dataless) 읽다가 멈춘다. 입력을 스크래치에 복사해 `--signals 복사본 --board-live 복사본`으로 돌린다.
- `사례/`: 1단계와 카메라가 다른 순간마다 자리별 얼굴 조각을 시간순으로 붙인 그림(노란 테두리 = 그 순간). **소리 정보를 넣지 않아** 그림만 보고 판정할 수 있다. 수치는 `사례.json`.

## 보드 (RUBIK Pi 3, `~/meeting_ai/E13/`)

| 파일 | 하는 일 |
|---|---|
| `run_speed.sh` | `cam_mouth.py`를 작은 코어(`taskset -c 0-3`)에서 세 설정 400프레임 — 시간·메모리·온도 (11-18) |
| `npu_landmark.py` | 얼굴 상자는 맥 `cam.jsonl`을 그대로 두고 입 랜드마크만 팀 공용 AI Hub 468점 모델(w8a8 NPU / float CPU)로 → `cam.jsonl`. 팀 공용 `~/rubik-model-collision/src/tflite_qnn.py`를 가져다 실행만 한다 |
| `run_npu.sh` | 위를 w8a8 NPU·float NPU·float CPU로 trial01 전체 (11-19) |
| `rescore.py` | `cam.jsonl`의 `open`으로 `mouth`를 다시 계산. 랜드마크 점수(`lm_score`)가 기준 미만이면 입 안 보임으로 |
| `run_lm2.sh` | 기울기 맞춤(`--rotate`)과 478점 모델(`models/face_landmarks_detector_478.tflite`, CPU) 비교 (11-19) |
| `detector_compare.py`, `run_det.sh` | 360° 두 띠 화면에서 팀 공용 BlazeFace(화면 전체 / 타일) 검출률 — 자리별 비율과 오검출 (11-19) |
| `run_lm3.sh` | 478점 모델을 변환 없이 QNN GPU backend로 trial01 전체 (11-19) |
| `bench_backend.py` | 478점 모델 실행 1회의 시간과 CPU 시간 — `bench_backend.py gpu 300` / `cpu 300` |

보드 가상환경 `~/meeting_ai/E13/.venv`(467MB, 맥과 같은 판). 결과는 `실험/E13_입모양_화자/README.md` §5-6~5-10.

**`사례/` 그림에는 참가자 얼굴이 있으니 팀 밖으로 보내지 않는다.** (`cam.jsonl`·`spk.jsonl`은 숫자뿐이다)
