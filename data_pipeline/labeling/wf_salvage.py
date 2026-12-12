# -*- coding: utf-8 -*-
"""워크플로 라벨링 에이전트가 답을 파일로 쓰지 않고 보고 글로 돌려준 경우, journal.jsonl에서 꺼내 파일로 쓴다.

  python3 data_pipeline/labeling/wf_salvage.py <journal.jsonl> <출력 폴더> [--dev-out <dev 출력 폴더>]

started 줄의 label(회의 ID)과 result 줄을 key로 잇는다. 결과에 <구간>…</구간>이 있고 출력 파일이 없을 때만 쓴다.
"""
import io, json, os, re, sys

def main():
    jr, out = sys.argv[1], sys.argv[2]
    dev_out = sys.argv[sys.argv.index('--dev-out') + 1] if '--dev-out' in sys.argv else None
    dev = set()
    if dev_out:
        dev = {m['conv'] for m in json.load(io.open('데이터/라벨링_구간/_표본.json', encoding='utf-8'))['meetings'] if m['split'] == 'dev'}
    label, wrote, skipped = {}, [], []
    for l in io.open(jr, encoding='utf-8'):
        r = json.loads(l)
        if r.get('type') == 'started':
            label[r['key']] = r.get('label')
        elif r.get('type') == 'result':
            conv, v = label.get(r['key']), r.get('result')
            if not conv or not isinstance(v, str):
                continue
            m = re.search(r'<구간>.*?</구간>', v, re.S)
            if not m:
                continue
            d = dev_out if conv in dev else out
            p = f'{d}/{conv}.out.txt'
            if os.path.exists(p):
                skipped.append(conv); continue
            io.open(p, 'w', encoding='utf-8').write(m[0] + '\n')
            wrote.append(conv)
    print(f'보고 글에서 꺼내 쓴 것 {len(wrote)}건: {", ".join(c[-7:] for c in wrote)}' + (f' · 이미 파일 있음 {len(skipped)}건' if skipped else ''))

if __name__ == '__main__':
    main()
