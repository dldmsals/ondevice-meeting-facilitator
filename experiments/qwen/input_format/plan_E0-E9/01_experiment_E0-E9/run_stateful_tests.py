#!/usr/bin/env python3
"""Optional stateful Qwen test. Maintains agenda id based on *actual model responses*."""
import argparse,csv,json,time
from pathlib import Path
from run_qwen_tests import build_user,build_system,do_request,parse_prediction
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--endpoint',default='http://127.0.0.1:8080/v1/chat/completions')
 p.add_argument('--input',type=Path,default=ROOT/'stateful_sequences.jsonl')
 p.add_argument('--out',type=Path,default=ROOT/'stateful_results.csv')
 p.add_argument('--model',default='')
 p.add_argument('--window',choices=['1','3','5','8','adaptive'],default='3')
 p.add_argument('--policy',choices=['closed_loop','teacher_forced'],default='closed_loop')
 a=p.parse_args()
 rows=[]
 for seq in map(json.loads,a.input.read_text(encoding='utf8').splitlines()):
  state=seq['initial_agenda_id'];hist=[]
  for i,event in enumerate(seq['events']):
   case={'current_agenda_id':state,'agenda_list':seq['agenda_list'],
         'history':hist,'current_turn':{'speaker':event['speaker'],'text':event['text']}}
   user,n=build_user(case,'compact','title_only',a.window,'none')
   payload={'messages':[{'role':'system','content':build_system('four','semantic','none')},
                        {'role':'user','content':user}],
            'temperature':0,'max_tokens':64,'stream':False,'response_format':{'type':'json_object'}}
   if a.model:payload['model']=a.model
   result,wall,err=do_request(a.endpoint,payload,90)
   obj,valid_json,valid_schema,perr=parse_prediction(result,'four','semantic')
   pred=obj.get('type');target=obj.get('agenda_id')
   state_before=state
   if a.policy=='teacher_forced':state=event['gold_current_id_after']
   elif pred=='AGENDA_SHIFT' and type(target) is int and target!=state and target in [x['id'] for x in seq['agenda_list']]:state=target
   rows.append({'sequence':seq['id'],'turn':i+1,'speaker':event['speaker'],'text':event['text'],
    'state_before':state_before,'gold_type':event['gold_type'],'pred_type':pred,
    'gold_agenda_id':event.get('gold_agenda_id'), 'pred_agenda_id':target,
    'gold_state_after':event['gold_current_id_after'],'pred_state_after':state,
    'type_correct':event['gold_type']==pred,'state_correct':state==event['gold_current_id_after'],
    'latency_ms':round(wall,1),'valid_json':valid_json,'valid_schema':valid_schema,'error':err or perr or ''})
   hist.append({'speaker':event['speaker'],'text':event['text']})
   print(seq['id'],i+1,'gold',event['gold_type'],'pred',pred,'state',state_before,'->',state)
 with a.out.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Saved',a.out)
if __name__=='__main__':main()
