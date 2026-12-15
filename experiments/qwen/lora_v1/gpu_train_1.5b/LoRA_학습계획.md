# Qwen2.5-1.5B LoRA 학습 계획 (v1)

- **작성일:** 2026-10-28
- **상태:** 데이터와 스크립트는 준비했고, 학습은 아직 하지 않았다.
- **학습 장소:** 사용자의 NVIDIA GPU 컴퓨터. 이 PC(Intel Iris Xe)와 보드에서는 학습할 수 없다.

## 1. 목적
프롬프트 방식이 모두 실패했으므로 Qwen에 4분류 판단을 직접 학습시킨다. 실패한 시도는 패키지 문구(E), 예시 8개, 질문 재구성이다.
- **기준(Q 최종안, 학습 전):** dev 0.419 / test 0.375. test 라벨별로 SHIFT 0/24, OFF 3/20, SOCIAL 18/20, CURRENT 9/16
- **목표:** 같은 프롬프트와 같은 지연(p95 약 5.4초)에서 test의 SHIFT·OFF 재현율을 올린다. 불필요 개입은 늘지 않아야 한다.

## 2. 데이터 (`qwen_lora/data/`, `build_lora_data.py`로 생성)

| 구분 | 내용 | 개수 | 라벨 |
|---|---|---|---|
| train | dev 판단 사례 M01~M05 134개 + dev 연속 회의 M01·M02 호출 34턴 | 168 | SHIFT 48 / OFF 43 / SOCIAL 51 / CURRENT 26 |
| val | dev 판단 사례 M06(학습하지 않은 분야) | 26 | 6 / 7 / 7 / 6 |
| test | **test 80(M07~M10) + 연속 회의 M07·M08. 학습과 선택에 절대 쓰지 않는다.** 학습이 끝난 뒤 보드에서 한 번만 평가한다 | – | – |

- **입력:** Q 최종안(FINAL_TOK120)으로 보드에 실제로 보낸 system·user 메시지를 그대로 썼다. 원본은 `q5_dev_cache.jsonl`, `q6_replay.jsonl`이다. 학습 입력과 실시간 입력이 글자 단위로 같다.
- **정답(assistant):** `{"type":"AGENDA_SHIFT","agenda_id":2}` 형태다. SHIFT가 아니면 agenda_id는 null이다.
- **연속 회의 턴의 라벨:** 그 프롬프트에 실제로 들어간 현재 안건을 기준으로 정했다. 다른 안건이면 SHIFT, 같으면 CURRENT다.
- **⚠ 합성 데이터의 표현 반복:**
  - dev SOCIAL 40개는 모두 "아까 길에서…" 아니면 "주말에 동네…"로 시작한다. test SOCIAL은 다른 문장으로 시작한다.
  - SHIFT의 "저는 이…", "그럼 이제…"는 dev와 test에 공통으로 나온다.
  - 모델이 판단 기준 대신 **문장 패턴을 외울 수 있다.** 그래서 test 결과는 낙관적일 수 있다. 특히 SHIFT는 test와 시작 표현이 겹친다. 평가 때 이 점을 구분해서 보고한다.

## 3. 학습 (`train_lora.py`)
- **환경:**
  ```
  pip install torch transformers>=4.44 peft>=0.12 accelerate
  ```
  CUDA GPU가 필요하다. VRAM은 bf16 GPU(RTX 30xx 이상)면 약 8GB, fp32 로드면 약 12GB 이상이 필요하다.
- **실행:**
  ```
  python train_lora.py --train data/train.jsonl --val data/val.jsonl --out out/lora_v1
  ```
- **기본 설정:**
  - base: `Qwen/Qwen2.5-1.5B-Instruct`(Hugging Face, 보드 GGUF의 원본)
  - LoRA: r 16, alpha 32, dropout 0.05, 7개 선형층(q, k, v, o, gate, up, down)
  - 학습: lr 2e-4(cosine, warmup 10%), batch 4 × grad_accum 2, epoch 4, seed 42
  - loss는 assistant 답 부분만 계산한다.
- **epoch 선택:**
  - epoch 0(학습 전)과 매 epoch 끝에 val 26개로 생성 정확도를 잰다. 가장 높은 epoch의 adapter만 저장하고, 동점이면 앞 epoch을 고른다.
  - 출력: `out/lora_v1/adapter/`, `train_log.json`, `val_predictions.json`
- **예상 시간:** 168개 × 4 epoch, 수 분~십여 분(GPU에 따라 다름)
- **점검:** epoch 0의 val 정확도는 보드 기준 결과와 비슷해야 한다(약 0.3~0.45). 크게 다르면 프롬프트 템플릿이 맞지 않는 것이다. 이 경우 학습 결과를 쓰지 말고 원인부터 찾는다.

## 4. 병합과 GGUF 변환 (보드와 같은 형식, Q4_0)
1. **병합:**
   ```
   python merge_lora.py --adapter out/lora_v1/adapter --out out/merged_v1
   ```
2. **llama.cpp 준비:** 보드와 같은 버전 **b6362**(commit `f6da8cb86`)을 쓴다.
   ```
   git clone https://github.com/ggml-org/llama.cpp
   cd llama.cpp
   git checkout f6da8cb86
   pip install -r requirements/requirements-convert_hf_to_gguf.txt
   ```
3. **GGUF 변환:**
   ```
   python convert_hf_to_gguf.py ../out/merged_v1 --outtype f16 --outfile ../out/lora_v1-f16.gguf
   ```
4. **양자화:**
   ```
   llama-quantize ../out/lora_v1-f16.gguf ../out/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf Q4_0
   ```
   - Windows는 GitHub 릴리스 `b6362`의 미리 빌드된 `llama-quantize.exe`를 쓰면 된다.
   - Linux는 `cmake -B build && cmake --build build --target llama-quantize -j`로 빌드한다.
5. **대조군(권장):** 학습하지 않은 base 모델도 같은 방법(3~4단계)으로 직접 Q4_0을 만든다(`qwen2.5-1.5b-instruct-selfquant-q4_0.gguf`). 공식 GGUF와 양자화 경로가 다를 수 있기 때문이다. 이 대조군이 있어야 정확도 변화가 학습 효과인지 양자화 차이인지 구분할 수 있다.

## 5. 보드 평가 (`run_lora_eval.sh`)
- **업로드:** 새 GGUF(약 1GB)를 보드 `~/qwen/lora/`에 올린다. **기존 `~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf`, llama-server, 설정은 건드리지 않는다.**
- **실행:** 보드에서 `qwen_format/code/`에 복사한 뒤 실행한다.
  ```
  run_lora_eval.sh ~/qwen/lora/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf lora_v1
  ```
  - 모델은 환경변수 `QWEN_MODEL`로만 바꾼다(`qwen_format_exp2.py` 기본값은 기존 모델).
  - 순서: dev(점검용) → **test 80(1회)** → 연속 회의 4개 재생
  - 대조군도 같은 방법으로 돌린다(tag `selfquant`).
- **채점(PC):**
  ```
  score2.py results_v2/raw/final_test_locked.jsonl,results_v2/raw/final_test_lora_v1.jsonl answer_key_LOCAL_ONLY/qwen_answer_key_test.csv results_v2/scores_lora_v1_test FINAL_TOK120
  ```
  - dev도 같은 방식으로 채점한다.
  - 재생은 `score_q6.py results_v2/raw/q6_lora_v1.jsonl data answer_key_LOCAL_ONLY/full_replay results_v2/scores_q6_lora_v1`로 채점한다.
  - 주의: 출력 파일 조건 이름이 `FINAL_TOK120`으로 기존과 같다. 비교 표를 만들 때 파일별로 구분하거나 조건 이름을 바꿔서 합친다.

## 6. 보고 지표
- **정확도:**
  - test: 전체 정확도, macro-F1, 라벨별 재현율·정밀도
  - test 연속 회의: OFF 구간 감지, 안건 추적, 불필요 개입
  - dev: M06만 학습하지 않은 데이터로 따로 본다. M01~M05는 학습 데이터라 참고만 한다.
- **안전:** 불필요 개입, SOCIAL→OFF, 안건 오갱신
- **지연:** p50 / p95. 같은 프롬프트와 출력 길이라서 지연은 변하지 않아야 한다.
- **암기 여부:** test에서 시작 표현이 dev와 겹치는 SHIFT 사례와 겹치지 않는 사례의 정확도를 나눠서 본다.

## 7. 판정
- test에서 기준(0.375) 대비 McNemar 유의 향상, SHIFT·OFF 재현율 상승, 불필요 개입 비증가 → **v1 채택 후보**. 이후 다음을 진행한다.
  - 새 학습 데이터로 확장: 다른 문장 패턴의 합성 데이터 수백 개 이상, 또는 NIKL 기반 데이터
  - 새 평가셋 마련: test를 여러 번 쓰면 의미가 줄어든다
- 향상이 없거나 val에서만 오르면 → 데이터 양과 다양성 부족으로 본다. 데이터 확장 후 v2를 학습한다.

## 8. 지킬 것
- 정답 파일은 학습 데이터 생성(PC/GPU 컴퓨터)과 채점에만 쓴다. **보드에는 올리지 않는다.**
- test 80과 M07·M08은 학습, epoch 선택, 하이퍼파라미터 조정에 쓰지 않는다.
- 기존 모델, 서버, 설정은 바꾸지 않는다. 새 모델은 별도 경로에 두고 `QWEN_MODEL`로만 지정한다.
- 1GB가 넘는 다운로드(base 모델 약 3GB)는 사용자의 GPU 컴퓨터에서 사용자가 실행한다.
