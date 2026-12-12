#!/bin/bash
# E39 M2 — 짧은 점검: 모델 예시 소리 5개로 학습 몇 걸음 → 저장 → 체크포인트 오류율 스크립트까지 한 번에 도는지 (실험 결과 아님).
#SBATCH -J e39smoke
#SBATCH -p suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:25:00
#SBATCH -o /scratch/%u/e39/logs/smoke_%j.log
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh; conda activate /scratch/$USER/envs/e39
E=/scratch/$USER/e39; S=$E/smoke; rm -rf "$S"; mkdir -p $S/wav
cd $E/code/SenseVoice
python - <<'PY'
import glob, json, os, re, librosa, soundfile as sf
from funasr import AutoModel
E='/scratch/'+os.environ['USER']+'/e39'; S=E+'/smoke'
ws=[]
for p in sorted(glob.glob(E+'/models/SenseVoiceSmall/example/*.mp3')):
    x,_=librosa.load(p,sr=16000); w=f"{S}/wav/{os.path.basename(p)[:-4]}.wav"; sf.write(w,x,16000); ws.append((w,len(x)))
m=AutoModel(model=E+'/models/SenseVoiceSmall',device='cuda:0',disable_update=True)
rows=[]
for (w,n) in ws:
    lang=os.path.basename(w)[:-4]
    t=re.sub(r'<\|[^|]*\|>','',m.generate(input=w,language='auto',use_itn=True)[0]['text']).strip()
    rows.append({'key':lang,'source':w,'source_len':n//160,'target':t,'target_len':len(t),'text_language':f'<|{lang}|>',
                 'emo_target':'<|NEUTRAL|>','event_target':'<|Speech|>','with_or_wo_itn':'<|withitn|>'})
print('예시', len(rows), [r['source_len'] for r in rows])
with open(S+'/dev.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
with open(S+'/train.jsonl','w') as f:
    for k in range(40):
        for r in rows: f.write(json.dumps(dict(r,key=f"{r['key']}_{k}"),ensure_ascii=False)+'\n')
PY
OUT=$S/exp TRAIN=$S/train.jsonl DEV=$S/dev.jsonl VI=10 MAXEP=1 bash $E/code/e39_train.sbatch
ls -la $S/exp | head -30
python $E/code/e39_ckpt_cer.py --model-dir $E/models/SenseVoiceSmall --exp $S/exp --dev $S/dev.jsonl --out $S/dev_cer.json
echo SMOKE_DONE
