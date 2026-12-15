#!/usr/bin/env python3
"""Aggregate Qwen experiment CSV (does not execute models)."""
import argparse,csv,collections,statistics,math
from pathlib import Path

CLASSES=['AGENDA_SHIFT','OFF_AGENDA','SOCIAL','ON_AGENDA']
def num(x):
 try:return float(x)
 except (ValueError,TypeError):return None

def pct(x,y):return round(100*x/y,1) if y else ''
def percentile(vals,p):
 vals=sorted(x for x in vals if x is not None)
 if not vals:return ''
 if len(vals)==1:return round(vals[0],1)
 t=(len(vals)-1)*p/100;lo=math.floor(t);hi=math.ceil(t)
 return round(vals[lo]+(vals[hi]-vals[lo])*(t-lo),1)

def calc(rows):
 rows=list(rows)
 supported=[r for r in rows if r['supported_gold'].lower()=='true']
 good=[r for r in rows if r['schema_valid'].lower()=='true']
 eligible={x['gold_type'] for x in supported}
 f1s=[];recalls={}
 for cls in CLASSES:
  if cls not in eligible: continue
  tp=sum(r['gold_type']==cls and r['pred_type']==cls for r in supported)
  fp=sum(r['gold_type']!=cls and r['pred_type']==cls for r in supported)
  fn=sum(r['gold_type']==cls and r['pred_type']!=cls for r in supported)
  f1=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0
  f1s.append(f1);recalls[cls]=pct(tp,tp+fn)
 err_on=[r for r in rows if r['gold_type']=='ON_AGENDA']
 shift=[r for r in rows if r['gold_type']=='AGENDA_SHIFT']
 itv=[r for r in rows if r['gold_intervene'] in ('True','False')]
 result={'n':len(rows),'supported_n':len(supported),
  'supported_acc_pct':pct(sum(x['gold_type']==x['pred_type'] for x in supported),len(supported)),
  'macro_f1_pct':round(100*statistics.mean(f1s),1) if f1s else '',
  'json_valid_pct':pct(sum(x['valid_json'].lower()=='true' for x in rows),len(rows)),
  'schema_valid_pct':pct(len(good),len(rows)),
  'agenda_id_exact_pct':pct(sum(x['agenda_correct'].lower()=='true' for x in shift),len(shift)),
  'on_to_off_pct':pct(sum(x['pred_type']=='OFF_AGENDA' for x in err_on),len(err_on)),
  'intervene_acc_pct':pct(sum(x['intervene_correct'].lower()=='true' for x in itv),len(itv)) if itv else '',
  'wall_p50_ms':percentile([num(x['wall_ms']) for x in rows],50),
  'wall_p95_ms':percentile([num(x['wall_ms']) for x in rows],95),
  'token_p50':percentile([num(x['input_tokens_total']) for x in rows],50),
  'out_token_p50':percentile([num(x['predicted_n']) for x in rows],50),
  'under_5s_pct':pct(sum(num(x['wall_ms']) is not None and num(x['wall_ms'])<=5000 for x in rows),len(rows)),
  'under_10s_pct':pct(sum(num(x['wall_ms']) is not None and num(x['wall_ms'])<=10000 for x in rows),len(rows)),
 }
 for cls in CLASSES:result[cls+'_recall_pct']=recalls.get(cls,'')
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('csv_file',type=Path)
 p.add_argument('--by',default='format,window',help='Group by CSV columns, comma separated')
 p.add_argument('--out',type=Path,default=None)
 args=p.parse_args()
 with args.csv_file.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 if not rows:raise SystemExit('empty file')
 keys=[k.strip() for k in args.by.split(',') if k.strip()]
 for k in keys:
  if k not in rows[0]:raise SystemExit('Unknown grouping field '+k)
 groups=collections.defaultdict(list)
 for row in rows:groups[tuple(row[k] for k in keys)].append(row)
 sums=[]
 for k,grp in sorted(groups.items()):
  sums.append({**dict(zip(keys,k)),**calc(grp)})
 dest=args.out or args.csv_file.with_name(args.csv_file.stem+'_summary.csv')
 with dest.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(sums[0]));w.writeheader();w.writerows(sums)
 print('Groups:',len(sums),'saved:',dest)
 for s in sums:
  print(' '.join(f'{k}={s[k]}' for k in keys),f"n={s['n']} acc={s['supported_acc_pct']}% macroF1={s['macro_f1_pct']}% p50={s['wall_p50_ms']}ms p95={s['wall_p95_ms']}ms on→off={s['on_to_off_pct']}%")
if __name__=='__main__':main()
