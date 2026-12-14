# GPU 컴퓨터의 Claude에게: Qwen2.5-1.5B LoRA 학습 작업 지시

이 폴더만으로 작업할 수 있게 준비했다. 할 일은 **학습 → 병합 → GGUF Q4_0 변환**까지다.
- 보드(RUBIK Pi) 평가는 다른 세션이 맡는다. 너는 보드에 접속하지 않는다.
- 결과 GGUF 파일과 로그를 사용자에게 넘기면 끝이다.

## 0. 배경 (한 단락)
- 회의 보조 시스템에서 KoELECTRA가 "이탈"을 감지하면, Qwen2.5-1.5B-Instruct(보드 GPU에서 GGUF Q4_0로 실행)가 대화 상태를 4가지 중 하나로 판단한다. 판단 결과는 `{"type":"AGENDA_SHIFT|OFF_AGENDA|SOCIAL|CURRENT","agenda_id":번호|null}` 형식이다.
- 프롬프트 개선으로는 정확도가 오르지 않아서 LoRA로 학습시키기로 했다. 학습 전 test 정확도는 0.375다. 특히 AGENDA_SHIFT는 0/24, OFF_AGENDA는 3/20으로 거의 맞히지 못한다.

## 1. 폴더 구성

| 파일 | 내용 |
|---|---|
| `data/train.jsonl` | 학습 168개(SHIFT 48 / OFF 43 / SOCIAL 51 / CURRENT 26). 한 줄 = `{"id","meeting_id","source","label","messages":[system,user,assistant]}` |
| `data/val.jsonl` | 검증 26개(train에 없는 회의 M06). epoch 선택용 |
| `data/data_summary.json` | 분할과 라벨 분포 |
| `train_lora.py` | LoRA 학습. assistant 답 부분만 loss를 계산하고, epoch마다 val 생성 정확도를 재서 가장 좋은 adapter를 저장한다 |
| `merge_lora.py` | adapter를 base 모델에 병합해서 fp16 HF 모델로 저장한다 |
| `LoRA_학습계획.md` | 전체 계획. 보드 평가와 판정 기준도 들어 있다 |

- `messages`의 system·user 문장은 보드에서 실제로 보낸 프롬프트를 글자 그대로 옮긴 것이다. **수정하지 마라.** 학습 입력과 실제 사용 입력이 같아야 한다.
- test 데이터와 정답 파일은 의도적으로 넣지 않았다. 평가를 깨끗하게 유지하기 위해서다.

## 2. 해야 할 일 (순서대로)

1. **환경 확인:** `nvidia-smi`로 GPU와 VRAM을 확인한다.
   ```
   pip install torch transformers>=4.44 peft>=0.12 accelerate
   ```
   - torch는 CUDA 버전이 맞는 것으로 설치한다.
   - base 모델 `Qwen/Qwen2.5-1.5B-Instruct`(약 3GB)는 첫 실행 때 Hugging Face에서 자동으로 받는다.
2. **스모크 테스트:** 이 스크립트들은 GPU가 없는 PC에서 작성했고, **실행 검증을 하지 않았다.** 먼저 짧게 돌려서 오류를 잡는다.
   ```
   python train_lora.py --epochs 1 --out out/smoke
   ```
   - 확인할 것 1: epoch 0(학습 전) val 정확도가 약 0.3~0.45인지. 보드 결과와 비슷해야 한다. 크게 다르면 chat template이나 토큰 처리를 의심한다.
   - 확인할 것 2: loss가 줄어드는지.
   - 오류를 고치는 것은 괜찮다. 다만 **데이터, 프롬프트 문장, 출력 형식은 바꾸지 않는다.**
3. **본 학습:**
   ```
   python train_lora.py --train data/train.jsonl --val data/val.jsonl --out out/lora_v1
   ```
   - 기본 설정: r 16, alpha 32, lr 2e-4, epoch 4, batch 4 × accum 2, seed 42
   - VRAM이 부족하면 `--bs 2 --grad_accum 4`로 줄인다.
   - **하이퍼파라미터 탐색은 하지 마라.** 데이터가 작아서 val 26개에 과적합된다. 기본 설정으로 한 번만 돌린다.
4. **병합:**
   ```
   python merge_lora.py --adapter out/lora_v1/adapter --out out/merged_v1
   ```
5. **GGUF 변환:** 보드의 llama.cpp와 **같은 버전**인 b6362(commit `f6da8cb86`)를 쓴다.
   ```
   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout f6da8cb86
   pip install -r requirements/requirements-convert_hf_to_gguf.txt
   python convert_hf_to_gguf.py ../out/merged_v1 --outtype f16 --outfile ../out/lora_v1-f16.gguf
   ```
6. **Q4_0 양자화:**
   ```
   llama-quantize ../out/lora_v1-f16.gguf ../out/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf Q4_0
   ```
   - Windows: GitHub 릴리스 `b6362`의 미리 빌드된 바이너리를 쓴다.
   - Linux: `cmake -B build && cmake --build build --target llama-quantize -j`로 빌드한다.
7. **대조군:** 학습하지 않은 base도 5~6단계와 같은 방법으로 변환한다. HF 원본 `Qwen/Qwen2.5-1.5B-Instruct`를 f16으로 변환한 뒤 Q4_0으로 양자화해서 `qwen2.5-1.5b-instruct-selfquant-q4_0.gguf`로 저장한다.
   - 정확도 변화가 학습 효과인지 양자화 경로 차이인지 구분하기 위해 필요하다.
8. **(선택) 빠른 확인:** 변환한 GGUF를 `llama-cli`나 `llama-server`로 val 몇 개에 넣어서 JSON이 정상으로 나오는지 본다.

## 3. 사용자에게 넘길 결과물
- `out/qwen2.5-1.5b-instruct-lora-v1-q4_0.gguf` (약 1GB)
- `out/qwen2.5-1.5b-instruct-selfquant-q4_0.gguf` (대조군, 약 1GB)
- `out/lora_v1/train_log.json`, `out/lora_v1/val_predictions.json`, `out/lora_v1/adapter/` (작음)
- 짧은 보고:
  - GPU 종류, 학습 시간, epoch별 loss와 val 정확도(라벨별), 선택된 epoch
  - 스크립트를 고쳤다면 무엇을 왜 고쳤는지
  - GGUF 파일 크기와 md5

## 4. 지킬 것
- 데이터, 프롬프트 문장, 출력 JSON 형식은 수정하지 않는다.
- val로 하이퍼파라미터를 여러 번 바꿔 고르지 않는다. 기본 설정으로 한 번 학습한다(스모크 테스트는 제외).
- 결과 해석은 조심한다.
  - val은 26개뿐이라 1개가 약 4%p다.
  - 합성 데이터라 표현이 반복적이다. 예를 들어 SOCIAL 학습 사례는 두 가지 시작 문장뿐이다. 그래서 val 정확도가 높아도 문장 패턴을 외운 것일 수 있다.
  - 최종 판정은 보드에서 test로 한다.
