# lora_v1 — Qwen LoRA 첫 학습 (1.5B · 3B)

- 언제: 2026-10 말 ~ 11-18. 학습은 GPU 컴퓨터, 평가는 보드
- 질문: 학습하면 이탈 종류 판단이 쓸 만해지는가. 3B로 키우면 더 좋아지는가

## 결과

| 모델 | test 정확도 | 지연 p95 |
|---|---|---|
| 1.5B 학습 전 | 0.375 | 5.27초 |
| 1.5B LoRA v1 | 0.688 | 5.48초 |
| 3B 학습 전 | 0.487 | 9.39초 |
| 3B LoRA v1 | 0.713 | 9.46초 |

3B는 정확도가 같고(p=0.86) 약 1.7배 느려서 1.5B를 유지했다. 자세한 것은 [`train_1.5b/lora_v1_result.md`](train_1.5b/lora_v1_result.md), 보드 평가는 [`../input_format/qwen3b_lora_result.md`](../input_format/qwen3b_lora_result.md).

## 파일

| 위치 | 무엇 |
|---|---|
| `train_1.5b/build_lora_data.py` | 학습 데이터 만들기 |
| `train_1.5b/train_lora.py`, `merge_lora.py` | 학습, 병합 |
| `train_1.5b/run_lora_eval.sh` | 보드에서 dev → test → 연속 회의 순서로 평가 |
| `gpu_handoff_1.5b/`, `gpu_handoff_3b/` | GPU 컴퓨터로 넘긴 묶음(3B는 `--base` 옵션 추가) |

## 이어진 것

지금 서비스 모델은 새 데이터로 다시 학습한 v0.2다(`training/qwen_lora/`). 병합 → f16 GGUF → Q4_0 양자화 절차는 이 실험과 같다.

## 저장소에 없는 것

입력 데이터 · 원본 출력 · 로그 · 녹음 · 모델은 `.gitignore` 원칙대로 넣지 않았다. 코드 안의 경로(`~/…`)는 보드에서 돌리던 위치 그대로다.
