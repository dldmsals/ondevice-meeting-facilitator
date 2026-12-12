# -*- coding: utf-8 -*-
"""웹 라벨링 페이지(Artifact)의 공유 저장소에서 내려받은 라벨을 묶음 파일의 `구간:` 밑에 옮겨 쓴다.

  1) Claude가 ArtifactData `list`(collection `labels`, out_dir 지정)로 문서를 JSON 파일로 내려받는다
     → <폴더>/labels/<회의ID>.json
  2) python3 data_pipeline/labeling/pull_web_labels.py <폴더>            바뀌는 회의만 보여 준다 (쓰지 않음)
     python3 data_pipeline/labeling/pull_web_labels.py <폴더> --write    데이터/라벨링_구간/<회의ID>.md에 쓴다
     --done-only                                              완료 표시된 회의만 쓴다
  3) python3 data_pipeline/labeling/collect_segments.py

웹이 원본이다 — 묶음 파일의 `구간:` 밑은 웹 내용으로 통째로 바뀐다. 완료(done) 여부는 묶음 파일에 없으므로 따로 알려 준다.
"""
import argparse, glob, io, json, os

PACK = '데이터/라벨링_구간'


def lines_of(segs):
    return [f"{s['start']} {s['label']}" + (f" # {s['memo']}" if s.get('memo') else '') for s in segs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', help='ArtifactData out_dir (그 안의 labels/*.json)')
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--done-only', action='store_true', help='완료(done) 표시된 회의만 쓴다 (하다 만 회의는 묶음에 넣지 않음)')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, 'labels', '*.json')))
    if not files:
        raise SystemExit(f'{a.src}/labels/*.json 이 없다')
    changed, same, missing, notdone = [], 0, [], []
    for f in files:
        doc = json.load(io.open(f, encoding='utf-8'))
        body = doc.get('data', doc)                         # ArtifactData가 {id, data, version}로 감쌀 수 있다
        conv = doc.get('id') or os.path.basename(f)[:-5]
        p = f'{PACK}/{conv}.md'
        if not os.path.exists(p):
            missing.append(conv); continue
        s = io.open(p, encoding='utf-8').read()
        head, tail = s.split('\n구간:', 1)
        old = [l.strip() for l in tail.split('\n') if l.strip() and not l.strip().startswith('#')]
        new = lines_of(body.get('segments', []))
        if not body.get('done'):
            notdone.append(conv)
            if a.done_only:
                continue
        if old == new:
            same += 1; continue
        changed.append((conv, len(old), len(new)))
        if a.write:
            io.open(p, 'w', encoding='utf-8').write(head + '\n구간:\n' + '\n'.join(new) + '\n')
    print(f'웹 문서 {len(files)}건 · 같음 {same} · 바뀜 {len(changed)}' + ('' if a.write else ' (아직 쓰지 않음, --write)'))
    for c, o, n in changed:
        print(f'   {c}: 구간 {o} → {n}')
    if notdone:
        print(f'완료 표시 안 된 회의 {len(notdone)}건: {", ".join(x[-4:] for x in notdone)}')
    if missing:
        print(f'묶음에 없는 회의 {len(missing)}건: {", ".join(missing)}')


if __name__ == '__main__':
    main()
