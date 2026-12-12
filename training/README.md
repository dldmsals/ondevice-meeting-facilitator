# training — 학습

서비스에 들어간 두 모델을 만든 코드다. 실험에서만 쓴 학습 코드(E43 결정 구 · E48 결정 판단 · Qwen v0.3 등)는 `experiments/`에 둔다.

| 폴더 | 무엇 | 만든 모델 |
|---|---|---|
| `classifier/` | klue/roberta-base 안건 관련 분류기 학습 · 평가 · ONNX/NPU 변환 | D-110 잡음 학습 W4 ep2 → 보드 NPU (TFLite int8) |
| `qwen_lora/` | Qwen2.5-1.5B LoRA 학습 데이터 · 학습 · 합치기 · 확률 읽기 · 평가 | D-107 LoRA v0.2 → 보드 GPU (q4_0 GGUF) |
| `cluster/` | 연세 AI 데이터센터 Slurm 스크립트(`*.sbatch`) · 환경 설정 | — |

- 학습 데이터 · 체크포인트 · 결과 모델은 저장소에 없다(데이터센터에 있음).
- 사람 정답으로 채점하는 코드(`score_*.py`)는 맥에서 돈다. 정답은 데이터센터 · 보드로 보내지 않는다.

## classifier/

| 파일 | 하는 일 |
|---|---|
| `build_e10b.py` | 「현재 안건 × 최근 W턴 → 관련/무관」 쌍 만들기 (학습 = 생성 회의 LLM 라벨, dev = 사람 라벨) |
| `build_e10b_folds.py` | 교차 예측용 5묶음 (그 회의를 보지 않은 분류기의 확률 → Qwen 호출 시점 만들 때 씀) |
| `train_ce.py` | 1차 cross-encoder 학습 (E10 1차) |
| `train_e10b.py` | 2차 cross-encoder 학습 — 서비스 분류기 |
| `predict_e10b.py` | 저장된 체크포인트로 관련 확률만 내기 (라벨 없음) |
| `score_e10b.py` | dev 예측을 사람 정답으로 채점 (맥) |
| `export_onnx.py` | 보드 CPU용 ONNX 내보내기 |
| `convert_tflite.py` | 보드 NPU(QNN HTP)용 TFLite int8 변환 (보드의 변환 환경에서 실행) |

## qwen_lora/

| 파일 | 하는 일 |
|---|---|
| `build_qwen_points.py` | 분류기를 매 턴 돌린 결과에서 Qwen 호출 시점 뽑기 (학습 · dev 입력) |
| `say_data.py` | `say` 정답 만들기와 학습 형식 묶기 |
| `train_lora_v01.py` | LoRA 학습 (v0.1 형식, v0.2 데이터) |
| `merge_lora_v01.py` | 어댑터를 base에 합쳐 fp16 HF 모델로 (GGUF 변환용) |
| `qwen_infer_hf.py` | 서버 GPU에서 입력(정답 없음)만 돌려 출력 쓰기 |
| `qwen_read_probs.py` | read 6갈래 확률 (확신 기준) |
| `score_qwen.py` | 보드로 보낼 입력 만들기 · 받아 온 출력 채점 (맥) |

시스템 프롬프트는 서비스와 같은 `app/detection/qwen_system_v01.txt`를 읽는다.

## cluster/

| 파일 | 하는 일 |
|---|---|
| `setup_server.md` | 데이터센터 환경 만들기 (conda `swmeet` · `qwenlora`, llama.cpp) |
| `environment.yml` · `setup_qwenlora.sh` | 환경 정의 · LoRA 준비 (다운로드는 로그인 노드에서) |
| `smoke.sbatch` · `smoke_e10b.sbatch` | 짧은 시험 학습 |
| `run_e10.sbatch` · `run_e10b.sbatch` · `run_e10b_folds.sbatch` · `run_e10b_noise.sbatch` | 분류기 학습 (1차 · 2차 · 교차 · 잡음 학습) |
| `run_noise_eval.sbatch` | 잡음 dev 평가 (분류기 · Qwen) |
| `run_lora_v01.sbatch` | Qwen LoRA 학습 → 합치기 → GGUF |
| `run_qwen_dev_hf.sbatch` · `run_read_probs.sbatch` · `run_v02_title.sbatch` | Qwen dev 출력 · 확률 읽기 |

**데이터센터 배치**: sbatch는 `/scratch/$USER/sw_meeting/`에서 돌고 파이썬 파일을 평평한 `code/`에서 찾는다. 올릴 때 `training/classifier/*.py` · `training/qwen_lora/*.py` · `data_pipeline/noise/stt_noise.py`(+ 필요하면 `data_pipeline/labeling/*.py`)를 `code/` 한 곳에 넣는다. 데이터는 `data/`, 결과는 `out/`. 계산은 Slurm으로만 한다(서버 규칙).
