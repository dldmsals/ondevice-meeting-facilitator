# 연세 AI 데이터센터 — E10 학습 환경 만들기

서버 `<서버 주소>` / 계정 `<계정>`. **캠퍼스망 또는 VPN** 안에서만 접속된다.

규칙 요약: 자원은 Slurm으로만, `CUDA_VISIBLE_DEVICES` 직접 설정 금지,
큰 데이터·캐시는 `/home`(200G)이 아니라 NAS(`/scratch`)에, 다운로드는 로그인 서버에서.

---

## 1. 로그인 서버에서 — 자리 만들기

```bash
mkdir -p /scratch/$USER/sw_meeting/{logs,out}
mkdir -p /scratch/$USER/.cache/{huggingface,torch}
df -hT /scratch; du -sh /home/$USER
```

## 2. 내 노트북에서 — 코드와 데이터 올리기

```bash
rsync -avz --progress \
  "<맥 프로젝트 폴더>/코드/학습/" \
  <계정>@<서버 주소>:/scratch/<계정>/sw_meeting/코드/학습/

rsync -avz --progress \
  "<맥 프로젝트 폴더>/데이터/sdsc_turn/" \
  <계정>@<서버 주소>:/scratch/<계정>/sw_meeting/데이터/sdsc_turn/
```

데이터는 약 192MB(turn4~12 다섯 벌). `/home`이 아니라 `/scratch`로 보낸다.

## 3. 로그인 서버에서 — conda 환경 만들기

먼저 드라이버가 받아주는 CUDA를 확인한다. `environment.yml`의 `pytorch-cuda=12.1`이
드라이버보다 높으면 낮춰야 한다.

```bash
nvidia-smi | head -3          # 드라이버 / CUDA Version 확인
conda env list
```

```bash
cd /scratch/$USER/sw_meeting/코드/학습
conda env create -f environment.yml      # 다운로드이므로 로그인 서버에서
conda activate swmeet
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

환경을 `/home` 대신 NAS에 두려면:
```bash
conda env create -f environment.yml -p /scratch/$USER/envs/swmeet
conda activate /scratch/$USER/envs/swmeet
```
(이 경우 sbatch 스크립트의 `conda activate swmeet`도 같은 경로로 바꾼다.)

## 4. 모델 미리 내려받기 (로그인 서버에서)

계산 노드에서 받으면 규칙 위반이다. 캐시를 NAS에 두고 미리 받아 둔다.

```bash
export HF_HOME=/scratch/$USER/.cache/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
python - <<'PY'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
m='klue/roberta-base'
AutoTokenizer.from_pretrained(m)
AutoModelForSequenceClassification.from_pretrained(m, num_labels=2)
print('받음:', m)
PY
du -sh /scratch/$USER/.cache/huggingface
```

## 5. 짧은 확인 먼저 (규칙: 긴 작업 전 sanity check)

```bash
cd /scratch/$USER/sw_meeting
sbatch training/cluster/smoke.sbatch
squeue --me
tail -f logs/e10_smoke.*.out
```

`[에폭 1] {"macro_f1": ...}` 한 줄이 나오면 환경이 정상이다. 쌍 2,000개 / 1에폭이라 몇 분이면 끝난다.

## 6. 본 학습 — 다섯 설정 한 번에

```bash
cd /scratch/$USER/sw_meeting
sbatch training/cluster/run_e10.sbatch     # --array=0-4 → turn 4,6,8,10,12
squeue --me
```

결과는 `out/turn{N}/result.json`, 체크포인트는 `out/turn{N}/best/`.

```bash
for n in 4 6 8 10 12; do
  echo -n "turn$n  "; python -c "
import json;r=json.load(open('out/turn$n/result.json'));b=r['best']
print(f\"Macro F1 {b['macro_f1']:.3f}  acc {b['acc']:.3f}  (ep{b['epoch']})\")"
done
```

## 7. 주의

- NAS는 **atime 30일 미접근 파일이 자동 삭제**될 수 있다. 백업 서버는 **없다.**
  끝난 체크포인트는 따로 내려받아 둔다.
- 작업이 선점(preempt)될 수 있다. `squeue --me`로 상태를 확인한다.
- 로그인 서버에서 무거운 작업을 돌리면 관리자가 예고 없이 죽인다.

---

## Qwen LoRA 준비 (11-19, `setup_qwenlora.sh`)

- 환경 `qwenlora` = `swmeet` 복사 + `peft==0.17.1`(팀 공용 LoRA 코드와 같은 버전) + `accelerate` → torch 2.4.1 · transformers 4.44.2 · peft 0.17.1 · accelerate 1.15.0
- Qwen2.5-1.5B-Instruct는 로그인 노드에서 받았다. **`~/.bashrc`의 `HF_HOME=/scratch2/<계정>/.cache/huggingface`가 이겨서** `/scratch2/.../models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa79…`에 있다. sbatch는 이 경로를 `--base`로 직접 넘기고 `HF_HUB_OFFLINE=1`로 계산 노드에서 내려받지 않는다.
- llama.cpp `/scratch/<계정>/tools/llama.cpp` @ f6da8cb86(보드와 같은 b6362), `gguf-py`·sentencepiece·protobuf·cmake는 `qwenlora`에, `llama-quantize`만 CPU로 빌드.

**겪은 일**
- 로그인 노드에서 `nohup … &`로 띄운 준비 스크립트가 SSH가 끊기자 사라졌다(사용자 세션이 끝나면 프로세스를 정리하는 것으로 보임). 긴 준비는 접속을 유지한 채 돌리거나 Slurm 작업으로 낸다. Slurm 작업은 접속과 상관없이 돈다.
- 스크립트 맨 위 `set -u` 상태로 `conda activate`를 부르면 활성화 스크립트의 미정의 변수 때문에 셸이 조용히 끝난다 — sbatch처럼 `set +u` … `set -u`로 감싼다.
