#!/usr/bin/env python3
"""Synthetic, label-controlled meeting fixtures. No network, model or device changes."""
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

ROOT=Path(__file__).resolve().parent
KST=timezone(timedelta(hours=9))
BASE=datetime(2026,10,20,9,0,0,tzinfo=KST)
DOMAINS=[
 {"key":"sw", "title":"SW 프로젝트 주간회의", "agenda":[
  (1,"센서 장비 도입","카메라와 마이크의 규격·연결 방식 검토"),
  (2,"ASR 성능 개선","음성 인식 오류율과 지연시간 개선"),
  (3,"데이터셋 구축","학습 데이터 수집과 라벨링 기준 결정"),
  (4,"모델 학습","분류기 파인튜닝과 평가 계획"),
  (5,"프로젝트 일정","마감 및 시연 일정 관리")],
  "detail":"Whisper final의 지연이 길고 특정 용어의 인식 오류가 있어요.",
  "example":"길게 들어오는 발화를 나눠서 처리할 수 있을까요?",
  "next_detail":"주제 구간을 기준으로 라벨을 만드는 작업",
  "offtopic":"다음 주 취업박람회 참가 기업 섭외", "social":"점심에 국밥 먹으러 가실래요?"},
 {"key":"app", "title":"모바일 앱 개발회의", "agenda":[
  (1,"사용자 인터뷰","사용자 피드백 수집 및 인터뷰 설계"),
  (2,"앱 오류 수정","로그인 오류와 앱 크래시 해결"),
  (3,"UI 디자인","화면 구성과 버튼 배치 개선"),
  (4,"출시 홍보","스토어 등록과 마케팅 소재 준비"),
  (5,"서비스 운영 일정","배포 및 유지보수 일정 정리")],
  "detail":"로그인 직후 앱이 종료되는 문제가 특정 기기에서 재현됐어요.",
  "example":"오류 로그부터 같이 확인해볼까요?",
  "next_detail":"화면 구성을 사용자 피드백 기준으로 정리하는 작업",
  "offtopic":"동아리 회계 감사 자료 작성", "social":"끝나고 카페에서 디저트 드실래요?"},
 {"key":"event", "title":"신입생 행사 준비회의", "agenda":[
  (1,"행사 장소 선정","강당과 강의실 예약 검토"),
  (2,"참가자 신청 관리","신청폼 오류와 명단 정리"),
  (3,"행사 프로그램","세부 순서와 진행자 섭외"),
  (4,"홍보 콘텐츠","포스터와 온라인 홍보물 제작"),
  (5,"운영 예산","물품 구입비와 결산")],
  "detail":"참가자 신청폼의 연락처 입력 오류가 계속 발생해요.",
  "example":"신청 현황을 먼저 대조해볼까요?",
  "next_detail":"행사 순서와 진행자를 확정하는 작업",
  "offtopic":"교내 헌혈 캠페인 봉사자 모집", "social":"지난 주말 야구 경기 보셨어요?"},
]

def h(speaker,text): return {"speaker":speaker,"text":text}

def make_scenarios(d):
 a=d['agenda']; cur=a[1][1]; nxt=a[2][1]; fourth=a[3][1]; last=a[4][1]
 off=d['offtopic']; soc=d['social']; nd=d['next_detail']
 # each scenario: code, class, agenda_id, setting, short list of final context turns incl target
 return [
  ('shift_direct','AGENDA_SHIFT',3,'explicit', [h('B',f'{cur} 이슈는 여기까지 하죠.'),h('A',f'이제 3번 {nxt}으로 넘어갑시다.')]),
  ('shift_number','AGENDA_SHIFT',3,'explicit',[h('A','두 번째 안건 정리는 끝났나요?'),h('C',f'네, 3번 안건인 {nxt}부터 얘기할게요.')]),
  ('shift_without_title','AGENDA_SHIFT',3,'context',[h('A',f'다음에 다룰 {nxt} 준비는 됐죠?'),h('B','자료는 다 가져왔어요.'),h('A','좋아요, 그 부분부터 시작합시다.')]),
  ('shift_skip','AGENDA_SHIFT',5,'explicit',[h('B',f'{cur}은 다음에 다시 체크합시다.'),h('A',f'지금은 5번 {last}을 먼저 확정하죠.')]),
  ('shift_two_turn','AGENDA_SHIFT',4,'context',[h('A',f'4번 {fourth}도 오늘 꼭 다뤄야겠네요.'),h('B',f'{fourth} 쪽 자료는 준비되어 있어요.'),h('C','그럼 지금 그 주제부터 진행하죠.')]),
  ('off_explicit','OFF_AGENDA',None,'explicit',[h('B',f'{cur} 내용 정리 끝났나요?'),h('A',f'별개로 {off} 담당자를 배정했고 세 곳에 연락했어요. 그 현황을 논의하죠.')]),
  ('off_persistent','OFF_AGENDA',None,'context',[h('A',f'{off} 건은 누가 맡기로 했죠?'),h('B','제가 담당하고 있습니다.'),h('A','그 일정과 담당자를 확정합시다.')]),
  ('off_no_agenda','OFF_AGENDA',None,'explicit',[h('B',f'{cur}은 잠시 멈추죠.'),h('C',f'안건에는 없지만 {off} 관련해서 지금 세 곳과 협의 중이에요. 다음 연락은 제가 맡겠습니다.')]),
  ('off_non_social','OFF_AGENDA',None,'context',[h('A',f'{off} 관련 외부 업체와 연락이 왔어요.'),h('C','견적을 다시 확인하라고 했습니다.'),h('A','그럼 예산 승인을 누가 맡나요?')]),
  ('off_quote_vs_discussion','OFF_AGENDA',None,'hard',[h('A',f'{cur}는 문제가 없다고 정리하죠.'),h('B',f'{off} 일정이 일주일 밀렸대요.'),h('A','그 일정의 대안을 세워야겠네요.')]),
  ('social_lunch','SOCIAL',None,'explicit',[h('A',f'{cur}에 대해 결론이 났네요.'),h('D',soc)]),
  ('social_greeting','SOCIAL',None,'explicit',[h('B','아, 모두 오셨네요.'),h('D','오늘 날씨가 정말 좋네요. 출근길은 괜찮았어요?')]),
  ('social_context','SOCIAL',None,'context',[h('A','점심 뭐 드실 건가요?'),h('B','저는 아직 못 정했어요.'),h('D','그럼 같이 가요. 저번에 갔던 데 어때요?')]),
  ('social_sports','SOCIAL',None,'explicit',[h('B',f'{cur} 점검은 잠시 쉬죠.'),h('C','어제 야구 경기 역전승 대단하지 않았어요?')]),
  ('social_short','SOCIAL',None,'context',[h('A',soc),h('B','전 좋아요.'),h('C','저도 같이 갈게요.')]),
  ('on_details','ON_AGENDA',None,'explicit',[h('A',f'{cur} 얘기 계속하죠.'),h('B',d['detail'])]),
  ('on_context','ON_AGENDA',None,'context',[h('A',d['detail']),h('B','원인부터 확인해보면 좋겠어요.'),h('C','그럼 그쪽 로그를 다시 봐주세요.')]),
  ('on_mention_next','ON_AGENDA',None,'hard',[h('A',f'{nxt}도 나중에 다뤄야 해요.'),h('B',f'그건 세 번째 순서에 하고, 지금은 {cur}을 마무리하죠.')]),
  ('on_shift_proposal','ON_AGENDA',None,'hard',[h('B',f'이제 {nxt}으로 넘어가면 어떨까요?'),h('A',f'아니요, {cur} 점검 결과를 먼저 확인하고 넘어가죠.')]),
  ('on_social_quote','ON_AGENDA',None,'hard',[h('A',f'{cur} 자료에 점심시간 대화도 섞여서 오인식됐어요.'),h('B','그 문장을 필터링하면 오류율이 떨어질까요?')]),
  ('on_short_yes','ON_AGENDA',None,'context',[h('A',d['detail']),h('B','그 원인에 대해 동의하시나요?'),h('C','네, 그걸로 진행하죠.')]),
  ('on_after_social','ON_AGENDA',None,'hard',[h('A','점심은 회의 끝나고 먹죠.'),h('B',f'다시 {cur}로 돌아와서, {d["example"]}')]),
  ('social_inside_agenda','ON_AGENDA',None,'hard',[h('A',f'{cur}을 처리하면서 사람들의 점심시간 피드백을 수집했어요.'),h('B','그 내용을 이번 안건의 데이터로 반영합시다.')]),
  ('shift_quote_not_now','ON_AGENDA',None,'hard',[h('B',f'회의록에 "이제 {nxt}으로 넘어갑시다"라고 적어뒀는데요.'),h('A',f'그건 다음 번 이야기이고, 지금은 {cur} 문제부터 해결하죠.')]),
 ]

records=[]
for d in DOMAINS:
 for ix,(kind,gold,agenda_id,difficulty,tail) in enumerate(make_scenarios(d),start=1):
  a=d['agenda']
  # Exact 8 previous utterances + target. Background only current agenda; tail overwrites recent dialogue.
  pre=[
   h('A',f'오늘 {d["title"]}를 시작하겠습니다.'),
   h('B',f'현재 안건은 2번 {a[1][1]}입니다.'),
   h('C',d['detail']),
   h('A',d['example']),
   h('B',f'{a[1][1]}과 관련된 수치를 먼저 비교할게요.'),
   h('C','지난주 자료도 같이 보겠습니다.'),
   h('D','확인했습니다.'),
   h('B',f'지금까지는 {a[1][1]} 얘기였습니다.'),
  ]
  allturns=(pre+tail)[-9:]
  curturn=allturns[-1]
  hist=allturns[:-1]
  delta=[0,30,179,180,181,412,None][(ix+len(records))%7]
  now=BASE+timedelta(minutes=ix*4)
  prior=(now-timedelta(seconds=delta)) if delta is not None else None
  result={
   'id':f'{d["key"]}_{ix:02d}_{kind}', 'domain':d['key'], 'scenario':kind,
   'difficulty':difficulty, 'meeting_title':d['title'],
   'current_agenda_id':2,
   'agenda_list':[{'id':n,'title':title,'description':desc} for n,title,desc in a],
   'history':hist, 'current_turn':curturn,
   'now_iso':now.isoformat(), 'last_intervention_at':prior.isoformat() if prior else None,
   'elapsed_sec':delta, 'cooldown_sec':180,
   'gold':{'type':gold,'agenda_id':agenda_id,'intervene_if_only_cooldown':gold=='OFF_AGENDA' and (delta is None or delta>=180)},
   'notes': '인공적으로 작성한 정답. 회의 실측 데이터 아님; ON_AGENDA는 3분류 구조의 오탐 방어 검증용.'
  }
  records.append(result)

with (ROOT/'synthetic_cases.jsonl').open('w',encoding='utf-8') as f:
 for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')

# Hold out complete *scenario families*, not just individual paraphrases, to avoid near-duplicate leakage.
holdout_families={"shift_two_turn","shift_without_title","off_quote_vs_discussion","off_persistent", "social_short","social_context","on_shift_proposal","on_social_quote"}
for name,subset in (("dev_cases.jsonl",[r for r in records if r["scenario"] not in holdout_families]),
                    ("holdout_cases.jsonl",[r for r in records if r["scenario"] in holdout_families])):
 with (ROOT/name).open("w",encoding="utf-8") as f:
  for r in subset:f.write(json.dumps(r,ensure_ascii=False)+"\n")

pilot_keys={"shift_direct","off_explicit","social_lunch","on_details"}
with (ROOT/"pilot_cases.jsonl").open("w",encoding="utf-8") as f:
 for r in records:
  if r["scenario"] in pilot_keys:f.write(json.dumps(r,ensure_ascii=False)+"\n")

# Gate logic is independent of classifier/LLM; gold_type is supplied as ground truth to isolate gate policy.
sequence_templates=[
 ('single_off_then_return',['ON_AGENDA','OFF_AGENDA','ON_AGENDA'],[0,15,32]),
 ('two_off_persistent',['ON_AGENDA','OFF_AGENDA','OFF_AGENDA','OFF_AGENDA'],[0,12,28,45]),
 ('off_after_social',['SOCIAL','OFF_AGENDA','OFF_AGENDA'],[0,10,26]),
 ('quick_repeat',['OFF_AGENDA','OFF_AGENDA','OFF_AGENDA'],[0,30,60]),
 ('shift_then_off',['AGENDA_SHIFT','OFF_AGENDA','OFF_AGENDA'],[0,5,25]),
 ('social_only',['SOCIAL','SOCIAL','ON_AGENDA'],[0,20,40]),
 ('off_before_cooldown',['OFF_AGENDA','OFF_AGENDA','OFF_AGENDA'],[0,21,80]),
 ('off_after_cooldown',['OFF_AGENDA','OFF_AGENDA','OFF_AGENDA'],[0,20,200]),
]
sequences=[]
for name,types,offsets in sequence_templates:
 for prev_sec in (None,60,240):
  seq={"id":f"gate_{name}_prev_{'never' if prev_sec is None else prev_sec}",
       "description":name,
       "cooldown_sec":180,
       "prior_intervention_elapsed_sec_at_start":prev_sec,
       "turns":[{"t_sec":t,"gold_type":gt,"speaker":"ABC"[i%3],"text":f"시뮬레이션 {name} {i+1}턴"} for i,(t,gt) in enumerate(zip(offsets,types))]}
  sequences.append(seq)
with (ROOT/'gate_sequences.jsonl').open('w',encoding='utf-8') as f:
 for seq in sequences:f.write(json.dumps(seq,ensure_ascii=False)+'\n')
print('wrote',len(records),'Qwen fixtures and',len(sequences),'gate sequences')
