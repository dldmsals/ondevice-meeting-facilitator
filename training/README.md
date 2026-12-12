# training — 학습

| 폴더 | 무엇 |
|---|---|
| `classifier/` | klue/roberta-base 안건 관련 분류기 학습 · 평가 · ONNX/NPU 변환 |
| `qwen_lora/` | Qwen2.5-1.5B LoRA 학습 · 합치기 · GGUF 변환 · 확률 읽기 |
| `cluster/` | 연세 AI 데이터센터 Slurm 스크립트(`*.sbatch`) · 환경 설정 |

- 학습 데이터 · 체크포인트 · 결과 모델은 저장소에 없다(데이터센터에 있음).
