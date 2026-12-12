# model_collision — 모델 동시 실행 충돌 실험

- 언제: 2026-10-04 ~ 10-05, RUBIK Pi 3
- 질문: 회의 비서에 필요한 모델(Qwen, Whisper, KoELECTRA, 얼굴 검출 · 랜드마크, TTS, ODAS)을 보드 한 대에서 같이 돌리면 지연 · 메모리 · 발열 문제가 생기는가
- 방법: 모델마다 따로 프로세스로 띄우고 고정 입력으로 부하를 준다. 단독 → 동시 → 코어 고정 → 부하 → 장시간 순서. 정확도는 보지 않는다

## 결과

- 메모리 부족(OOM)은 없었다. Qwen은 29/29층이 GPU에서, 분류기 · 얼굴 모델은 NPU에서 돌았다(실행 로그로 확인)
- Qwen을 쉬지 않고 부르면 GPU가 95 °C에 닿아 속도 제한이 걸린다 → 후속 실험에서 "필요할 때만 부르기"로 확인
- 전체 숫자는 [`report/model_collision_report.md`](report/model_collision_report.md), 분석은 [`results/analysis.md`](results/analysis.md)

## 파일

| 위치 | 무엇 |
|---|---|
| `src/*_benchmark.py` | 모델별 측정 코드 |
| `src/tflite_qnn.py` | TFLite 모델을 NPU(QNN)로 돌리는 실행 코드 |
| `src/convert_koelectra.py` | 분류기를 TFLite int8로 바꾸는 코드 |
| `src/monitor_system.py`, `src/analyze_results.py` | 온도 · 메모리 · CPU 기록, 결과 분석 |
| `scripts/` | 실험을 차례로 돌리는 셸 스크립트 |
| `report/reproduction_guide.md` | 다시 돌리는 방법 |

## 이어진 것

- 장치 배치(Qwen은 GPU, 분류기 · 얼굴은 NPU, 받아쓰기는 CPU 큰 코어)의 근거가 됐다
- `app/detection/cls_npu.py`가 `src/tflite_qnn.py`를 불러 쓴다
- 측정했던 Whisper · KoELECTRA는 뒤에 SenseVoice · klue/roberta-base로 바뀌었다

## 저장소에 없는 것

입력 데이터 · 원본 출력 · 로그 · 녹음 · 모델은 `.gitignore` 원칙대로 넣지 않았다. 코드 안의 경로(`~/…`)는 보드에서 돌리던 위치 그대로다.
