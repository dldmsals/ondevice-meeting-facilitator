# -*- coding: utf-8 -*-
"""라벨링 묶음(데이터/라벨링_구간/)으로 웹 라벨링 페이지를 만든다 (팀이 같이 쓰는 Artifact).

  python3 data_pipeline/labeling/make_label_web.py      → data_pipeline/labeling/web/label.html (회의 글이 들어가 git에 안 올림)

회의 본문(제목·안건·턴)과 담당(_분담.md)만 페이지에 넣는다. dev/test 나눔은 넣지 않는다(라벨러가 몰라야 한다).
라벨은 페이지가 공유 저장소(db 컬렉션 `labels`, 회의마다 문서 하나)에 쓴다:
  labels/<회의ID> = {segments:[{start, label, memo}], done, n_turns, by(사용자 ID), updatedAt, schema:1}
보충 회의를 묶음에 더하면(make_segment_pack.py --extra) 이 스크립트를 다시 돌려 같은 Artifact에 다시 올린다.
"""
import io, os, re, json, glob, sys
sys.path.insert(0, os.path.dirname(__file__))
from collect_segments import read

PACK = '데이터/라벨링_구간'
HERE = os.path.dirname(__file__)
TPL = f'{HERE}/web/template.html'
OUT = f'{HERE}/web/label.html'


def owners():
    """_분담.md의 표에서 회의 → 담당."""
    t = io.open(f'{PACK}/_분담.md', encoding='utf-8').read()
    who, out = None, {}
    for line in t.split('\n'):
        h = re.match(r'^## (\S+)', line)
        if h:
            who = h[1]
        m = re.match(r'^\| (SDSC\w+) \|', line)
        if m and who:
            out[m[1]] = who
    return out


def main():
    own = owners()
    meetings = []
    for f in sorted(glob.glob(f'{PACK}/SDSC*.md')):
        info, _, _, _ = read(f)
        first = io.open(f, encoding='utf-8').readline()
        title = first.split(' — ', 1)[1].strip() if ' — ' in first else info['conv']
        agenda = [l for l in io.open(f, encoding='utf-8').read().split('\n## 회의', 1)[0].split('\n') if re.match(r'^\d+\. ', l)]
        meetings.append({'conv': info['conv'], 'title': title, 'agenda': agenda, 'turns': info['turns'],
                         'owner': own.get(info['conv'], '미정')})
    order = ['같이'] + sorted({m['owner'] for m in meetings} - {'같이', '미정'}) + ['미정']
    meetings.sort(key=lambda m: (order.index(m['owner']) if m['owner'] in order else 9, m['conv']))
    present = [o for o in order if any(m['owner'] == o for m in meetings)]
    data = json.dumps({'meetings': meetings, 'owners': present}, ensure_ascii=False, separators=(',', ':'))
    data = data.replace('</', '<\\/')                                # <script> 안에서 닫힘 태그가 되지 않게
    html = io.open(TPL, encoding='utf-8').read()
    assert html.count('/*__DATA__*/') == 1
    io.open(OUT, 'w', encoding='utf-8').write(html.replace('/*__DATA__*/', data))
    print(f'회의 {len(meetings)}건 · 턴 {sum(len(m["turns"]) for m in meetings)}개 · '
          f'{ {o: sum(m["owner"] == o for m in meetings) for o in present} } → {OUT} ({os.path.getsize(OUT) / 1024:.0f}KB)')


if __name__ == '__main__':
    main()
