# -*- coding: utf-8 -*-
"""NIKL 2,000건을 한 번 훑어 재료용 캐시를 만든다.
   한 줄 = 한 대화: 분야 · 관계 · 화자수 · 구간별(요약, 발언 표본)"""
import json, io, glob, os, re

OUT = '데이터/재료카드/corpus_cache.jsonl'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
MAX_SUM  = 420      # 구간 요약 길이 상한 (팀원 방식)
MAX_UTT  = 130      # 발언 하나 길이 상한
MIN_UTT  = 15       # 너무 짧은 발언은 버린다
KEEP     = 10       # 구간당 보관할 발언 수

n = 0
with io.open(OUT, 'w', encoding='utf-8') as out:
    for f in sorted(glob.glob('NIKL_SDSC_2023_v1.0/*.json')):
        d = json.load(io.open(f, encoding='utf-8'))
        doc = d['document'][0]; md = doc['metadata']
        topic = md.get('topic', '')
        field = topic.split('>')[0].strip() if '>' in topic else topic.strip()
        U = doc['utterance']; pos = {u['id']: i for i, u in enumerate(U)}
        ss2u = {int(s['sentence_set_id']): s['utterance_id']
                for s in doc['discourse']['sentence_set']}
        segs = []
        for t in doc['SC'].get('topic') or []:
            ts = t.get('topic_summary') or {}
            uids = []
            for g in t['utterance_group']:
                sid = g.get('sentence_set_id')
                if str(sid).isdigit(): uids += ss2u.get(int(sid), [])
            uids = sorted(set(uids), key=lambda x: pos.get(x, 0))
            # 같은 화자 연속 발화를 합쳐 '말 한 덩어리'로
            chunks = []
            for x in uids:
                if x not in pos: continue
                u = U[pos[x]]; txt = u['form'].strip()
                if not txt: continue
                if chunks and chunks[-1][0] == u['speaker_id']:
                    chunks[-1][1] += ' ' + txt
                else:
                    chunks.append([u['speaker_id'], txt])
            utts = [{'sp': s, 'text': t[:MAX_UTT]} for s, t in chunks if len(t) >= MIN_UTT]
            # 긴 것 위주로 KEEP개 (짧은 맞장구보다 내용이 있는 쪽)
            utts = sorted(utts, key=lambda x: -len(x['text']))[:KEEP]
            segs.append({'summary': (ts.get('conversation_summary') or '')[:MAX_SUM],
                         'utts': utts})
        out.write(json.dumps({
            'conv': d['id'], 'field': field, 'topic': topic,
            'relation': (md.get('setting') or {}).get('relation', ''),
            'n_speaker': len(md['speaker']), 'segments': segs}, ensure_ascii=False) + '\n')
        n += 1
print(f'캐시 {n:,}건 → {OUT}')
