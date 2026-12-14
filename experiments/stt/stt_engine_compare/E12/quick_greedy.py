import json, math, os, re, subprocess, sys, time
H=os.path.expanduser('~'); WB=f'{H}/rubik-model-collision/models/whisper.cpp/build/bin/whisper-cli'
WD=f'{H}/rubik-model-collision/models/whisper_models'; D=f'{H}/stt_eval/E12'
TIM=re.compile(r'whisper_print_timings:\s+([a-z]+) time =\s+([\d.]+) ms')
model, mf, extra, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
out=open(f'{D}/quick_{tag}.jsonl','w',encoding='utf-8')
for ref in json.load(open(f'{D}/data/refs.json')):
    ac=min(1500, math.ceil((ref['dur']+1.0)*50))
    cmd=['taskset','-c','4-7',WB,'-m',f'{WD}/{mf}','-l','ko','-t','4','-nt','-ac',str(ac)]+extra+['-f',f"{D}/data/{ref['id']}.wav"]
    t0=time.time(); r=subprocess.run(cmd,capture_output=True,text=True,errors='replace',timeout=600,env={**os.environ,'LD_LIBRARY_PATH':os.path.dirname(WB)})
    out.write(json.dumps({'id':ref['id'],'dur':ref['dur'],'model':model,'ac':'acA','ac_val':ac,'opts':' '.join(extra),'wall_s':round(time.time()-t0,3),'rc':r.returncode,'tim_ms':{k:float(v) for k,v in TIM.findall(r.stderr)},'text':' '.join(l.strip() for l in r.stdout.splitlines() if l.strip())},ensure_ascii=False)+'\n'); out.flush()
print('끝',tag)
