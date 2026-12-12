# GPU 컴퓨터의 Claude에게: Qwen2.5-3B LoRA 학습 작업 지시

이 폴더만으로 작업할 수 있게 준비했다. 할 일은 **3B 다운로드 → 학습 → 병합 → GGUF Q4_0 변환(LoRA + 대조군)**까지다.
- 보드(RUBIK Pi) 평가는 다른 세션이 맡는다. 너는 보드에 접속하지 않는다.
- 결과 GGUF 파일과 로그를 사용자에게 넘기면 끝이다.
- **다운로드 승인:** 사용자가 Qwen2.5-3B-Instruct 원본(약 6GB) 다운로드를 승인했다(2026-11-18).

## 0. 배경
- 회의 보조 시스템에서 KoELECTRA가 "이탈"을 감지하면, Qwen이 대화 상태를 4가지 중 하나로 판단한다. Qwen은 보드 GPU에서 GGUF Q4_0로 실행한다.
  - 출력 형식: `{"type":"AGENDA_SHIFT|OFF_AGENDA|SOCIAL|CURRENT","agenda_id":번호|null}`
- 2026-10-27에 같은 패키지로 **Qwen2.5-1.5B**를 LoRA 학습했다. 이번에는 **3B를 같은 데이터, 같은 설정으로 학습**해서 정확도와 지연을 1.5B와 비교한다.
  - 1.5B 보드 test 정확도: 대조군 0.275 → LoRA 0.688
  - 1.5B LoRA 지연: p95 5.48초
- 비교가 목적이다. 그래서 **1.5B 때와 달라지는 것은 base 모델뿐이어야 한다.**

## 1. 1.5B 때 실제 실행 기록 (참고)

| 항목 | 값 |
|---|---|
| GPU | RTX 3090 24GB, bf16 |
| 스크립트 | 수정 없이 실행됨 (처음 스모크 실패 2번은 노드 CUDA 오류였고 코드 문제는 아니었다) |
| 학습 시간 | epoch당 약 47초 |
| val 정확도 | epoch 0: 0.462 → 0.769 → 0.885 → 0.923 → 0.962 (epoch 4 저장) |
| 학습 가능 파라미터 | 18,464,768 / 1,562,179,072 (1.18%) |
| 데이터 최대 길이 | 580 token |

## 2. 폴더 구성

| 파일 | 내용 |
|---|---|
| `data/train.jsonl` | 학습 168개(SHIFT 48 / OFF 43 / SOCIAL 51 / CURRENT 26). **1.5B 때와 같은 파일** (md5 `3499a25b2d5b…`) |
| `data/val.jsonl` | 검증 26개(train에 없는 회의 M06). epoch 선택용. 1.5B와 같은 파일 (md5 `e4780379a9df…`) |
| `data/data_summary.json` | 분할과 라벨 분포 |
| `train_lora.py` | 1.5B 스크립트와 같다. 바뀐 점은 두 가지뿐이다: `--base` 옵션 추가, 기본값을 `Qwen/Qwen2.5-3B-Instruct`로 변경 |
| `merge_lora.py` | 같은 방식이다. `--base` 옵션이 추가됐고, 기본값은 3B다 |

- `messages`의 system·user 문장은 보드에서 실제로 보낸 프롬프트를 글자 그대로 옮긴 것이다. **수정하지 마라.**
- test 데이터와 정답 파일은 의도적으로 넣지 않았다.

## 3. 해야 할 일 (순서대로)

1. **환경 확인:**
   - `nvidia-smi`로 GPU, VRAM, 남은 디스크를 확인한다.
   - 디스크는 약 25GB가 필요하다(원본 6GB, 병합본 6GB, f16 GGUF 2개 12GB, Q4_0 2개 4GB, 모두 추정).
   - 1.5B 때 환경을 그대로 쓰면 된다. 없으면 설치한다:
     ```
     pip install torch "transformers>=4.44" "peft>=0.12" accelerate
     ```
2. **3B 다운로드:** `Qwen/Qwen2.5-3B-Instruct`(약 6GB)를 받는다. 첫 실행 때 자동으로 받아도 된다. 노드에서 인터넷이 막혀 있으면 미리 받아 두고 `--base <로컬 경로>`로 지정한다.
   ```
   huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir out/base_3b_hf
   ```
3. **스모크 테스트:**
   ```
   python train_lora.py --epochs 1 --out out/smoke_3b
   ```
   - 확인할 것 1: 로그 첫 줄에 `BASE: Qwen/Qwen2.5-3B-Instruct`(또는 로컬 경로)가 나오는지
   - 확인할 것 2: 학습 가능 파라미터가 1.5B(1,846만)보다 큰지. LoRA r 16 기준 약 3천만으로 예상한다(추정)
   - 확인할 것 3: epoch 0의 val 출력이 대부분 JSON으로 파싱되는지. 3B의 학습 전 정확도는 정해진 기대값이 없다. 다만 거의 0이고 출력이 JSON이 아니면 chat template을 의심한다
   - 오류를 고치는 것은 괜찮다. 다만 **데이터, 프롬프트 문장, 출력 형식, 하이퍼파라미터는 바꾸지 않는다.**
4. **본 학습 (1.5B와 같은 기본 설정):**
   ```
   python train_lora.py --train data/train.jsonl --val data/val.jsonl --out out/lora_3b_v1
   ```
   - 기본 설정: r 16, alpha 32, lr 2e-4, epoch 4, batch 4 × accum 2, seed 42
   - VRAM이 부족할 때만 `--bs 2 --grad_accum 4`로 바꾼다. 실효 batch 8은 같게 유지된다. 바꿨다면 보고에 적는다.
   - **하이퍼파라미터 탐색은 하지 마라.** 1.5B와 조건이 달라지면 비교가 안 된다.
5. **병합:**
   ```
   python merge_lora.py --adapter out/lora_3b_v1/adapter --out out/merged_3b_v1
   ```
6. **GGUF 변환:** 보드와 **같은 llama.cpp 버전** b6362(commit `f6da8cb86`)를 쓴다. 1.5B 때 받아 둔 것이 있으면 재사용한다.
   ```
   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout f6da8cb86
   pip install -r requirements/requirements-convert_hf_to_gguf.txt
   python convert_hf_to_gguf.py ../out/merged_3b_v1 --outtype f16 --outfile ../out/lora_3b_v1-f16.gguf
   ```
7. **Q4_0 양자화:**
   ```
   llama-quantize ../out/lora_3b_v1-f16.gguf ../out/qwen2.5-3b-instruct-lora-v1-q4_0.gguf Q4_0
   ```
8. **대조군 (필수):** 학습하지 않은 3B 원본도 6~7단계와 같은 방법으로 변환한다.
   - 원본(`out/base_3b_hf` 또는 HF 캐시)을 f16으로 바꾼 뒤 Q4_0으로 양자화한다.
   - 저장 이름: `qwen2.5-3b-instruct-selfquant-q4_0.gguf`
   - 이 대조군이 있어야 정확도 변화가 학습 효과인지 양자화 경로 차이인지 구분할 수 있다.
9. **(선택) 빠른 확인:** 두 Q4_0 파일을 `llama-cli`나 `llama-server`로 val 몇 개에 넣어 JSON이 정상으로 나오는지 본다.

## 4. 사용자에게 넘길 결과물 (사용자 노트북으로 옮김)
- **넘길 것:**
  - `out/qwen2.5-3b-instruct-lora-v1-q4_0.gguf` (약 1.8~2GB, 추정)
  - `out/qwen2.5-3b-instruct-selfquant-q4_0.gguf` (대조군, 약 1.8~2GB)
  - `out/lora_3b_v1/train_log.json`, `out/lora_3b_v1/val_predictions.json`, `out/lora_3b_v1/adapter/` (작음)
  - 학습·병합 로그 파일
- **넘기지 말 것:** f16 GGUF 2개(각 약 6GB)와 병합 모델은 **GPU 컴퓨터에 남겨 둔다.** 사용자 노트북 용량을 아끼기 위해서다. 지우지는 마라(나중에 양자화 영향 비교에 쓸 수 있음).
- **짧은 보고:**
  - GPU 종류, 학습 시간, 최대 VRAM 사용량
  - epoch별 loss와 val 정확도(라벨별), 선택된 epoch
  - 학습 가능 파라미터 수
  - 스크립트를 고쳤다면 무엇을 왜 고쳤는지
  - Q4_0 파일 2개의 크기(바이트)와 md5

## 5. 지킬 것
- 데이터, 프롬프트 문장, 출력 JSON 형식, 하이퍼파라미터는 1.5B와 똑같이 둔다.
- val로 설정을 여러 번 바꿔 고르지 않는다. 기본 설정으로 한 번만 학습한다(스모크 테스트는 제외).
- 결과 해석은 조심한다.
  - val은 26개뿐이라 1개가 약 4%p다.
  - 합성 데이터라 표현이 반복적이다. 3B는 문장 패턴을 더 쉽게 외울 수 있다.
  - 최종 판정은 보드에서 test로 한다.
- 라이선스: Qwen2.5-3B는 1.5B(Apache 2.0)와 달리 Qwen Research License(비상업용)다. 학교 과제 범위에서만 쓴다.
