# input_format — Qwen 입력 형식 실험 (Q1~Q6)

- 언제: 2026-10-19 ~ 11-18, RUBIK Pi 3 GPU
- 질문: Qwen2.5-1.5B에 안건 · 대화를 어떤 형식으로 넣어야 이탈 종류(다른 안건 / 안건 밖 / 잡담 / 현재 안건)를 잘 가리는가. 최근 대화는 몇 턴이 좋은가. 지연은 얼마인가
- 데이터: dev 160, test 80, 연속 회의 4개. 설정은 dev로 고르고 test는 한 번만 돌렸다

## 결과

| 항목 | 결과 |
|---|---|
| 입력 형식 | 한국어 구획 + 안건 제목과 키워드 + 현재 안건 한 줄 + `화자: 문장`. 설명 · 예시 · JSON 입력은 더 나빴다 |
| 출력 | 짧은 JSON(약 12토큰). 개입 여부는 Qwen에게 맡기지 않고 코드가 정한다 |
| 최근 대화 | 토큰 120개 안(평균 5.1턴)이 가장 좋았다. 3턴 이하와 8턴 이상은 나빴다 |
| 지연 | prompt cache가 필수다. p50 11.0초 → 4.8초 |
| 학습 전 정확도 | test 0.375. 안건 전환 0/24, 안건 밖 3/20 |
| 연속 회의 재생(Q6) | 개입 0회. 학습 없이는 기능이 성립하지 않는다 |
| LoRA v1 (같은 test) | 0.375 → 0.688 |
| 3B LoRA | 0.713(1.5B와 차이 없음, p=0.86)인데 지연 p95 5.48초 → 9.46초. 1.5B를 유지한다 |

보고서: [`qwen_format_report.md`](qwen_format_report.md), [`qwen_final_report.md`](qwen_final_report.md), [`qwen3b_lora_result.md`](qwen3b_lora_result.md)

## 파일

| 위치 | 무엇 |
|---|---|
| `code/qwen_format_exp2.py` | 실험 실행(llama-server를 따로 띄워 조건별로 부름) |
| `code/q6_replay.py` | 연속 회의 재생 |
| `code/score2.py`, `code/score_q6.py` | 채점 |
| `code/run_*.sh` | 단계별 실행 |
| `results_v2/scores_q*/DECISION.md` | 단계마다 다음 조건을 고른 근거 |
| `received_package_E0-E9/` | 받은 실험 계획 묶음. [`prompt_package`](../prompt_package/)가 이 계획대로 돌린 것이다 |

## 이어진 것

- 결론 세 가지(개입은 코드가 정한다, prompt cache, 1.5B 유지)가 설계에 쓰였다
- `app/detection/qwen_board_run.py`가 `qwen_format_exp2.py`의 서버 띄우는 방식을 따른다
- 프롬프트와 출력 형식은 지금 서비스(v0.2)와 다르다

## 저장소에 없는 것

입력 데이터 · 원본 출력 · 로그 · 녹음 · 모델은 `.gitignore` 원칙대로 넣지 않았다. 코드 안의 경로(`~/…`)는 보드에서 돌리던 위치 그대로다.
