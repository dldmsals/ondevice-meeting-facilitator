# model_collision_followup — 충돌 후속 실험

- 언제: 2026-10-05 ~ 10월 중순, RUBIK Pi 3
- 질문: 실제 상태 전환 구조(듣기 → 분류 → 판단 → 말하기)로 묶어도 보드 한 대로 운영할 수 있는가. 질문 14개로 나눠 답했다
- 방법: 통합 파이프라인 `src/pipeline.py`(프로세스 9개)를 `scripts/run_exp.py`로 실행. 4채널 소리는 합성 데이터

## 결과 (요약, 전체는 [`reports/followup_report.md`](reports/followup_report.md))

| 질문 | 답 |
|---|---|
| 코어를 어떻게 나누면 안정적인가 | 받아쓰기는 큰 코어(cpu4-7), 나머지는 작은 코어(cpu0-3). 반복 간 변동 23.6% → 1.8% |
| 지연은 어디서 생기나 | 프로세스 사이 전달은 p95 11 ms 이하. 지연은 모델 처리와 그 앞의 대기에서 생긴다 |
| Qwen이 5초 안에 판단하나 | 아니다(p95 5.41초). 매 발언마다 부르는 구조는 맞지 않는다 |
| 필요할 때만 Qwen을 부르면 발열이 줄어드나 | 그렇다. 120초 간격이면 GPU 사용 평균 4.4%, 속도 제한 없음 |
| 양자화한 얼굴 검출(w8a8)을 쓸 수 있나 | 아니다. F1 0.023, 프레임당 오검출 143.5개 |
| 30분 통합 실행 | 프로세스 9개 모두 정상 종료, 메모리 부족 0, 남은 메모리 최소 3.5 GB. 조건부 가능 |

`unlabeled/`은 정답 라벨 없이 한 실험 E1~E6이다. 결과는 [`results/unlabeled_experiments/`](results/unlabeled_experiments/).

## 파일

| 위치 | 무엇 |
|---|---|
| `src/pipeline.py` | 통합 파이프라인 |
| `src/whisper_worker*.cpp` | 모델을 올려 둔 채 조각을 받아 적는 Whisper 작업자 |
| `src/qwen_prompt_bench.py`, `src/whisper_ctx_sweep.py`, `src/detector_eval.py` | 요소별 측정 |
| `configs/odas_sprintf_fix.patch` | ODAS 출력 버그 수정 |
| `unlabeled/unlabeled_exp.py` | E1~E6 |

## 이어진 것

- "분류기가 늘 듣고 Qwen은 가끔만" 구조와 큰 · 작은 코어 나눠 쓰기의 근거가 됐다
- 이 파이프라인 코드 자체는 구성 요소가 바뀌어 서비스에 쓰이지 않는다

## 저장소에 없는 것

입력 데이터 · 원본 출력 · 로그 · 녹음 · 모델은 `.gitignore` 원칙대로 넣지 않았다. 코드 안의 경로(`~/…`)는 보드에서 돌리던 위치 그대로다.
