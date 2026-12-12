#!/usr/bin/env python3
"""Run read-only inference evaluations against an ALREADY-RUNNING llama-server.
Uses only Python stdlib. Never starts, modifies, or removes Qwen model/runtime.
Run --help for options; default limit=12 to protect RUBIK Pi from excessive load.
"""
import argparse,csv,json,random,statistics,time,urllib.request,urllib.error
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
FIELDS=['case_id','scenario','domain','difficulty','mode','task','format','agenda_style','window','history_turns','time_style','response_style','gold_type','pred_type','gold_agenda_id','pred_agenda_id','type_correct','agenda_correct','gold_intervene','pred_intervene','intervene_correct','supported_gold','valid_json','schema_valid','input_tokens_total','cache_n','prompt_n','prompt_ms','predicted_n','predicted_ms','wall_ms','finish_reason','raw_output','error']
TYPES3=['AGENDA_SHIFT','OFF_AGENDA','SOCIAL']
TYPES4=TYPES3+['ON_AGENDA']


def select_window(case,window):
 if window!='adaptive':return int(window)
 recent=' '.join([x['text'] for x in case['history'][-3:]]+[case['current_turn']['text']])
 if any(x in recent for x in ('3번','4번','5번','다음 안건','넘어가','그 안건','안건 목록')):
  return 8
 cur=case['current_turn']['text']
 if len(cur)<26 or any(x in cur for x in ('그거','그건','그 부분','그쪽','그럼','아까','그렇게','저거','그것','그 일정','그 주제')):
  return 5
 return 3


def agenda_lines(case,style):
 rows=[]
 for a in case['agenda_list']:
  if style=='id_only':rows.append(str(a['id']))
  elif style=='title_desc':rows.append(f"{a['id']}|{a['title']}|{a['description']}")
  else:rows.append(f"{a['id']}|{a['title']}")
 return rows


def time_data(case,style):
 if style=='none':return None
 if style=='elapsed':return {'elapsed_sec':case['elapsed_sec']}
 if style=='boolean':return {'cooldown_ok':case['elapsed_sec'] is None or case['elapsed_sec']>=case['cooldown_sec']}
 if style=='raw':return {'now':case['now_iso'],'last_intervention_at':case['last_intervention_at']}
 raise ValueError(style)


def build_user(case,fmt,agenda_style,window,time_style):
 n=select_window(case,window)
 turns=case['history'][-n:]
 vals=time_data(case,time_style)
 ac=case['current_agenda_id']
 current=case['agenda_list'][ac-1]
 arows=agenda_lines(case,agenda_style)
 if fmt=='compact':
  lines=[f"CURRENT:{ac}|{current['title']}","AGENDAS:"+';'.join(arows),'RECENT:']
  lines.extend(f"{i-n}:{t['speaker']}|{t['text']}" for i,t in enumerate(turns))
  lines.append(f"NOW:{case['current_turn']['speaker']}|{case['current_turn']['text']}")
  if vals is not None: lines.append('TIME:'+','.join(f'{k}={"never" if v is None else str(v).lower() if isinstance(v,bool) else v}' for k,v in vals.items()))
  return '\n'.join(lines),n
 if fmt=='json':
  obj={'current':{'id':ac,'title':current['title']},
       'agendas':([{'id':r['id']} for r in case['agenda_list']] if agenda_style=='id_only' else
                  [{'id':r['id'],'title':r['title']} for r in case['agenda_list']] if agenda_style=='title_only' else case['agenda_list']),
       'history':turns,'now_turn':case['current_turn']}
  if vals is not None:obj.update(vals)
  return json.dumps(obj,ensure_ascii=False,separators=(',',':')),n
 if fmt=='verbose':
  lines=[f"[현재 안건] {ac}. {current['title']}","[회의 안건 목록]"]
  if agenda_style=='id_only':lines.extend(f"{r['id']}" for r in case['agenda_list'])
  else:lines.extend(f"{r['id']}. {r['title']}" + (f" — {r['description']}" if agenda_style=='title_desc' else '') for r in case['agenda_list'])
  lines.append('[최근 대화 — 과거 발언만]')
  lines.extend(f"{t['speaker']}: {t['text']}" for t in turns)
  lines.append(f"[현재 발언] {case['current_turn']['speaker']}: {case['current_turn']['text']}")
  if vals is not None:lines.append('[개입 정보] '+json.dumps(vals,ensure_ascii=False))
  return '\n'.join(lines),n
 raise ValueError(fmt)


def build_system(mode,task,time_style,cooldown_sec=180):
 types=TYPES4 if mode=='four' else TYPES3
 legend=(
  'AGENDA_SHIFT=현재 발언이 안건 목록의 현재 안건 이외 다른 안건을 실제로 논의하기 시작함; 단순한 언급·향후 제안·인용은 전환 아님. '
  'OFF_AGENDA=목록에 없는 업무·과제 주제로 실제 논의가 옮겨감. '
  'SOCIAL=인사·식사·날씨·농담 등 사교/관계 대화; 문장에 식사 단어가 있어도 현재 안건 논의라면 SOCIAL 아님. '
 )
 if mode=='four':legend+='ON_AGENDA=현재 안건을 계속 논의하거나 정보가 모호하여 전환/이탈 증거가 부족함. '
 else:legend+='KoELECTRA가 이탈(1)이라고 판정해 호출됐으므로 세 유형 중 하나만 선택하라. '
 core=("당신은 회의 진행 보조 분류기다. 아래 정보는 지금까지의 대화다. 미래 발언을 가정하지 말고 마지막 [현재 발언]을 중심으로 판단하라. "
       "단순 키워드 포함은 판단의 근거가 아니다. 실제 현재 논의 주제가 바뀌었는지 결정하라. "
       +legend+"AGENDA_SHIFT일 때만 유효한 다른 agenda_id 정수를, 아니면 null을 반환하라. "
       "불필요한 개입을 막아라. 출력은 설명 없이 한 줄 JSON만. ")
 if task=='semantic':core+='key는 type, agenda_id만 사용하라.'
 elif task=='combined':
  if time_style=='none': raise ValueError('combined mode needs time data')
  desc=('경과 초가 null(never)이면 이전 개입이 없다는 뜻이다. ' if time_style=='elapsed' else
        '마지막 개입 시각 null이면 이전 개입이 없다는 뜻이다. ' if time_style=='raw' else '')
  core+=(f'key는 type, agenda_id, intervene만 사용하라. {desc}'
         f'intervene=true는 OFF_AGENDA이고 직전 개입 이후 최소 {cooldown_sec}초가 지났을 때만 가능하다. '
         'OFF_AGENDA가 아니면 무조건 false다.')
 return core


def output_schema(mode,task):
 required=['type','agenda_id']+(['intervene'] if task=='combined' else [])
 props={'type':{'type':'string','enum':TYPES4 if mode=='four' else TYPES3},
        'agenda_id':{'type':['integer','null']}}
 if task=='combined': props['intervene']={'type':'boolean'}
 return {'type':'object','properties':props,'required':required,'additionalProperties':False}


def make_payload(case,fmt,agenda_style,window,time_style,mode,task,response_style,model):
 body,n=build_user(case,fmt,agenda_style,window,time_style)
 payload={'messages':[{'role':'system','content':build_system(mode,task,time_style,case['cooldown_sec'])},
                     {'role':'user','content':body}],
          'temperature':0,'stream':False,'max_tokens':64}
 if model:payload['model']=model
 if response_style=='json_object':payload['response_format']={'type':'json_object'}
 elif response_style=='json_schema':payload['response_format']={'type':'json_schema','schema':output_schema(mode,task)}
 return payload,n


def do_request(url,payload,timeout):
 data=json.dumps(payload,ensure_ascii=False).encode('utf-8')
 req=urllib.request.Request(url,data,headers={'Content-Type':'application/json'},method='POST')
 t=time.perf_counter()
 try:
  with urllib.request.urlopen(req,timeout=timeout) as res:
   text=res.read().decode('utf-8')
  return json.loads(text),(time.perf_counter()-t)*1000,None
 except urllib.error.HTTPError as e:return None,(time.perf_counter()-t)*1000,f'HTTP {e.code}: {e.read().decode("utf-8",errors="replace")[:500]}'
 except Exception as e:return None,(time.perf_counter()-t)*1000,repr(e)


def parse_prediction(response,mode,task):
 if not response:return {},False,False,'empty response'
 try:raw=response['choices'][0]['message']['content'] or ''
 except (KeyError,IndexError,TypeError):return {},False,False,'no choices/message/content'
 try:obj=json.loads(raw)
 except (ValueError,TypeError):return {'raw':raw},False,False,'invalid JSON'
 allowed=TYPES4 if mode=='four' else TYPES3
 types_ok= isinstance(obj,dict) and obj.get('type') in allowed
 agenda_ok=type(obj.get('agenda_id')) is int if obj.get('type')=='AGENDA_SHIFT' else obj.get('agenda_id') is None
 intervention_ok=task!='combined' or type(obj.get('intervene')) is bool
 return obj,True,types_ok and agenda_ok and intervention_ok,None if (types_ok and agenda_ok and intervention_ok) else 'invalid keys/value relationships'


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--endpoint',default='http://127.0.0.1:8080/v1/chat/completions')
 p.add_argument('--model',default='')
 p.add_argument('--dataset',type=Path,default=ROOT/'synthetic_cases.jsonl')
 p.add_argument('--limit',type=int,default=12,help='Number of cases, 0 means all (default 12)')
 p.add_argument('--formats',default='compact',help='Comma list: compact,json,verbose')
 p.add_argument('--windows',default='3',help='Comma list: 1,3,5,8,adaptive')
 p.add_argument('--agenda-styles',default='title_only',help='Comma list: id_only,title_only,title_desc')
 p.add_argument('--time-styles',default='none',help='Comma list: none,elapsed,raw,boolean')
 p.add_argument('--mode',choices=['three','four'],default='four')
 p.add_argument('--task',choices=['semantic','combined'],default='semantic')
 p.add_argument('--response-styles',default='json_object',help='Comma list: none,json_object,json_schema')
 p.add_argument('--repeats',type=int,default=1)
 p.add_argument('--seed',type=int,default=42)
 p.add_argument('--timeout',type=float,default=90)
 p.add_argument('--out',type=Path,default=ROOT/'results.csv')
 a=p.parse_args()
 cases=[json.loads(x) for x in a.dataset.read_text(encoding='utf-8').splitlines() if x.strip()]
 if a.limit>0:cases=cases[:a.limit]
 splits=lambda s:[x.strip() for x in s.split(',') if x.strip()]
 configs=[(fmt,win,as_,ts,rs) for fmt in splits(a.formats) for win in splits(a.windows)
          for as_ in splits(a.agenda_styles) for ts in splits(a.time_styles) for rs in splits(a.response_styles)]
 tasks=[(c,*params,rep) for c in cases for params in configs for rep in range(a.repeats)]
 random.Random(a.seed).shuffle(tasks)
 a.out.parent.mkdir(parents=True,exist_ok=True)
 with a.out.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
  for k,(c,fmt,win,ags,ts,rs,rep) in enumerate(tasks,1):
   try:
    pay,n=make_payload(c,fmt,ags,win,ts,a.mode,a.task,rs,a.model)
    raw,wall,err=do_request(a.endpoint,pay,a.timeout)
    obj,jok,sok,perr=parse_prediction(raw,a.mode,a.task)
    timing=(raw or {}).get('timings') or {}
    pred_type=obj.get('type')
    gold_type=c['gold']['type']
    gid=c['gold']['agenda_id']; pid=obj.get('agenda_id')
    pred_intervene=obj.get('intervene') if a.task=='combined' else None
    target_intervene=c['gold']['intervene_if_only_cooldown'] if a.task=='combined' else None
    record={'case_id':c['id'],'scenario':c['scenario'],'domain':c['domain'],'difficulty':c['difficulty'],
     'mode':a.mode,'task':a.task,'format':fmt,'agenda_style':ags,'window':win,'history_turns':n,
     'time_style':ts,'response_style':rs,'gold_type':gold_type,'pred_type':pred_type,
     'gold_agenda_id':gid,'pred_agenda_id':pid,
     'type_correct':pred_type==gold_type,'agenda_correct':pred_type==gold_type and (gid==pid),
     'gold_intervene':target_intervene,'pred_intervene':pred_intervene,
     'intervene_correct':(pred_intervene==target_intervene) if a.task=='combined' else '',
     'supported_gold':gold_type in (TYPES4 if a.mode=='four' else TYPES3),
     'valid_json':jok,'schema_valid':sok,
     'input_tokens_total': (timing.get('cache_n',0)+timing.get('prompt_n',0)) if timing else '',
     'cache_n':timing.get('cache_n',''),'prompt_n':timing.get('prompt_n',''),
     'prompt_ms':timing.get('prompt_ms',''),'predicted_n':timing.get('predicted_n',''),
     'predicted_ms':timing.get('predicted_ms',''),'wall_ms':round(wall,1),
     'finish_reason':((raw or {}).get('choices') or [{}])[0].get('finish_reason',''),
     'raw_output':json.dumps(obj,ensure_ascii=False) if obj else '',
     'error':err or perr or ''}
   except Exception as e:
    record={'case_id':c['id'],'error':repr(e)}
   w.writerow(record);f.flush()
   print(f"{k:>4}/{len(tasks)} {c['id']} {fmt}/{win} => {record.get('pred_type','ERR')}  {record.get('wall_ms','?')}ms [gold:{c['gold']['type']}]",flush=True)
 print('Saved:',a.out)

if __name__=='__main__': main()
