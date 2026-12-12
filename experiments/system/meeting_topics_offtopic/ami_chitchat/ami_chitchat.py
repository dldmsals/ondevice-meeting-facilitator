# -*- coding: utf-8 -*-
"""AMI manual annotations: how long do chitchat (off-topic) segments last before the meeting goes back on topic?
usage: python ami_chitchat.py <ami_dir> [out.json]"""
import collections, glob, json, os, re, statistics as st, sys
import xml.etree.ElementTree as ET

D = sys.argv[1]
NS = '{http://nite.sourceforge.net/}'
ont = {}
for e in ET.parse(f'{D}/ontologies/default-topics.xml').iter('topicname'):
    ont[e.get(NS + 'id')] = e.get('name')

# roles per meeting / agent letter
role = {}
for m in ET.parse(f'{D}/corpusResources/meetings.xml').getroot():
    for s in m:
        role[(m.get('observation'), s.get('nxt_agent'))] = s.get('role')
mtype = {m.get('observation'): m.get('type') for m in ET.parse(f'{D}/corpusResources/meetings.xml').getroot()}

words_cache = {}
MISS = []


def words(meet, agent):
    k = (meet, agent)
    if k not in words_cache:
        p = f'{D}/words/{meet}.{agent}.words.xml'
        ws = []
        if os.path.exists(p):
            for w in ET.parse(p).getroot():
                if w.get(NS + 'id') is None:
                    continue
                st_ = w.get('starttime'); en_ = w.get('endtime') or st_
                txt = (w.text or '') if (w.tag == 'w' and w.get('punc') != 'true') else ''
                ws.append((w.get(NS + 'id'), float(st_) if st_ else None, float(en_) if en_ else None, txt))
        words_cache[k] = ({wid: i for i, (wid, *_) in enumerate(ws)}, ws)
    return words_cache[k]


HREF = re.compile(r'(\w+)\.(\w)\.words\.xml#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?')


def topic_words(t):
    """all words under a topic element (own children + nested topics), as (start, end, agent, text)."""
    out = []
    for ch in t.iter(NS + 'child'):
        m = HREF.search(ch.get('href', ''))
        if not m:
            continue
        meet, agent, a, b = m.groups(); b = b or a
        idx, ws = words(meet, agent)
        if a in idx and b in idx:
            out += [(s, e, agent, txt) for _, s, e, txt in ws[idx[a]:idx[b] + 1] if txt and s is not None]
        else:
            MISS.append((meet, agent, a, b))
    return sorted(out)


def label(t):
    p = t.find(NS + 'pointer')
    tid = re.search(r'id\(([^)]+)\)', p.get('href')).group(1) if p is not None else None
    return ont.get(tid, tid), (t.get('other_description') or '')


rows = []
for f in sorted(glob.glob(f'{D}/topics/*.topic.xml')):
    meet = os.path.basename(f).split('.')[0]
    root = ET.parse(f).getroot()
    tops = [t for t in root if t.tag == 'topic']           # top-level segments in time order
    segs = []
    for t in tops:
        ws = topic_words(t)
        if not ws:
            continue
        lab, desc = label(t)
        # nested chitchat inside a content topic counts too (sub-level)
        segs.append({'lab': lab, 'desc': desc, 'start': ws[0][0], 'end': ws[-1][1], 'ws': ws, 'level': 1})
        for sub in t.iter('topic'):
            if sub is t:
                continue
            sl, sd = label(sub)
            if sl == 'chitchat':
                sw = topic_words(sub)
                if sw:
                    segs.append({'lab': sl, 'desc': sd, 'start': sw[0][0], 'end': sw[-1][1], 'ws': sw, 'level': 2, 'parent': lab or desc})
    top_only = sorted([s for s in segs if s['level'] == 1], key=lambda s: s['start'])
    m_end = max(s['end'] for s in top_only) if top_only else 0
    for s in segs:
        if s['lab'] != 'chitchat':
            continue
        ws = s['ws']
        turns = 1 + sum(1 for x, y in zip(ws, ws[1:]) if x[2] != y[2])
        if s['level'] == 1:
            i = top_only.index(s)
            prev = top_only[i - 1] if i > 0 else None; nxt = top_only[i + 1] if i + 1 < len(top_only) else None
        else:
            prev = nxt = {'lab': 'content (parent)'}
            after = [w for t2 in top_only for w in t2['ws'] if w[0] >= s['end']]
            nxt = {'lab': s.get('parent'), 'ws': sorted(after)[:40]}
        pos = 'start' if prev is None else ('end' if nxt is None or (nxt and nxt.get('lab') == 'closing') else 'middle')
        nxt_ws = (nxt or {}).get('ws') or []
        returner = nxt_ws[0][2] if nxt_ws else None
        first_back = ' '.join(w[3] for w in nxt_ws[:12])
        rows.append({'meet': meet, 'type': mtype.get(meet), 'level': s['level'], 'pos': pos, 'dur': round(s['end'] - s['start'], 1),
                     'turns': turns, 'words': len(ws), 'prev': prev and (prev['lab'] or prev.get('desc')), 'next': nxt and (nxt.get('lab') or nxt.get('desc')),
                     'returner_role': role.get((meet, returner)), 'first_back': first_back, 'text': ' '.join(w[3] for w in ws[:25])})


def q(v):
    v = sorted(v)
    if not v:
        return '-'
    p = lambda x: v[min(len(v) - 1, int(round(x * (len(v) - 1))))]
    return f"n {len(v)}, mean {st.mean(v):.1f}, median {st.median(v):.1f}, p25 {p(.25):.1f}, p75 {p(.75):.1f}, p80 {p(.8):.1f}, p90 {p(.9):.1f}, max {v[-1]:.1f}"


print('missing word refs:', len(MISS))
print('all chitchat:', len(rows), dict(collections.Counter((r['pos'], r['level']) for r in rows)))
for name, sel in [('ALL', rows), ('MIDDLE (on-topic before & after)', [r for r in rows if r['pos'] == 'middle']),
                  ('MIDDLE scenario', [r for r in rows if r['pos'] == 'middle' and r['type'] == 'scenario']),
                  ('MIDDLE non-scenario', [r for r in rows if r['pos'] == 'middle' and r['type'] != 'scenario']),
                  ('START (before meeting)', [r for r in rows if r['pos'] == 'start']), ('END', [r for r in rows if r['pos'] == 'end'])]:
    print(f"\n[{name}]\n  seconds: {q([r['dur'] for r in sel])}\n  turns  : {q([r['turns'] for r in sel])}")
mid = [r for r in rows if r['pos'] == 'middle']
print('\nwho brought the meeting back (middle):', dict(collections.Counter(r['returner_role'] for r in mid)))
cue = re.compile(r"\b(anyway|okay|ok|right|so|alright|all right|back to|let's|moving on|next)\b", re.I)
print('first words after return start with a redirect cue:', sum(bool(cue.search(' '.join(r['first_back'].split()[:4]))) for r in mid), '/', len(mid))
for thr in (10, 15, 20, 30, 45, 60, 90, 120):
    print(f"  threshold {thr:>3}s: middle chitchat already over before it {sum(r['dur'] < thr for r in mid)}/{len(mid)} "
          f"({100 * sum(r['dur'] < thr for r in mid) / max(1, len(mid)):.0f}%)")
print('\nexamples (middle):')
for r in sorted(mid, key=lambda r: r['dur'])[::max(1, len(mid) // 12)]:
    print(f"  {r['meet']} {r['dur']:6.1f}s {r['turns']:3d}turns back:{r['returner_role']} | {r['text'][:90]} || back: {r['first_back'][:60]}")
if len(sys.argv) > 2:
    json.dump(rows, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
