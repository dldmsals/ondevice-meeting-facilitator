#!/usr/bin/env python3
"""Compare candidate deterministic intervention gates on labeled synthetic sequences."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEQS=[json.loads(x) for x in (ROOT/'gate_sequences.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]

def run(seq,policy):
 last_at=None if seq['prior_intervention_elapsed_sec_at_start'] is None else -seq['prior_intervention_elapsed_sec_at_start']
 streak=0; start=None; in_alerted_run=False; events=[]
 for i,t in enumerate(seq['turns']):
  time=t['t_sec']; typ=t['gold_type']
  if typ!='OFF_AGENDA':
   streak=0;start=None;in_alerted_run=False
   continue
  if streak==0:start=time
  streak+=1
  cooldown=last_at is None or time-last_at>=seq['cooldown_sec']
  ready=policy=='cooldown_only' or (policy=='two_turns' and streak>=2) or (policy=='two_turns_20s' and streak>=2 and time-start>=20)
  if cooldown and ready and not in_alerted_run:
   events.append({'index':i,'t_sec':time,'off_streak':streak})
   last_at=time;in_alerted_run=True
 return events

def main():
 rows=[]
 for s in SEQS:
  for policy in ('cooldown_only','two_turns','two_turns_20s'):
   events=run(s,policy)
   # Conservative proxy: alert on single-turn OFF run can be a nuisance; not ground truth.
   single_idx=[]
   for i,t in enumerate(s['turns']):
    if t['gold_type']=='OFF_AGENDA' and (i==0 or s['turns'][i-1]['gold_type']!='OFF_AGENDA') and (i==len(s['turns'])-1 or s['turns'][i+1]['gold_type']!='OFF_AGENDA'):
     single_idx.append(i)
   rows.append({'sequence':s['id'],'policy':policy,'alerts':len(events),
                'first_alert_sec':events[0]['t_sec'] if events else '',
                'single_turn_off_alerts':sum(e['index'] in single_idx for e in events),
                'alert_offsets_sec':'|'.join(str(e['t_sec']) for e in events)})
 path=ROOT/'gate_policy_results.csv'
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('Wrote',len(rows),'policy comparisons:',path)
 for k in ('cooldown_only','two_turns','two_turns_20s'):
  v=[r for r in rows if r['policy']==k]
  print(k,'alerts',sum(r['alerts'] for r in v),'single_turn_off_alerts',sum(r['single_turn_off_alerts'] for r in v))
if __name__=='__main__':main()
