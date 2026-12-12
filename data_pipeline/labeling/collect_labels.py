# -*- coding: utf-8 -*-
"""사람이 적은 라벨을 되돌려 읽어 4라벨로 바꾼다.

  python3 data_pipeline/labeling/collect_labels.py

사람이 적는 것은 "이 창이 무엇을 다루나"(안건번호/딴일/사교/이탈)이고,
학습에 쓰는 4라벨("안건 안/사교·관계/다른 안건/이탈")은 직전 창의 안건을
'현재 안건'으로 놓고 여기서 계산한다. 사람이 '현재 안건'을 미리 알 수 없기
때문에 이렇게 나눴다.
"""
import io, os, re, json, glob, collections

SRC = '데이터/라벨링'
OUT = f'{SRC}/_라벨.jsonl'
VALID = ('딴일', '사교', '이탈', '?')

def read(path):
    t = io.open(path, encoding='utf-8').read()
    conv = os.path.basename(path)[:-3]
    n_ag = len([l for l in t.split('\n') if re.match(r'^\d+\. ', l)])
    out = []
    # '### 창 NN' 블록마다 발화·라벨·메모를 긁는다
    for blk in t.split('### 창 ')[1:]:
        head = blk.split('\n', 1)[0]
        win  = int(head.split()[0])
        utts = [l.strip() for l in blk.split('\n') if re.match(r'^\s{4}[A-E]: ', l)]
        lab  = (re.search(r'^라벨:(.*)$', blk, re.M) or [None, ''])[1].strip()
        memo = (re.search(r'^메모:(.*)$', blk, re.M) or [None, ''])[1].strip()
        out.append({'conv': conv, 'win': win, 'n_agenda': n_ag,
                    'raw': lab, 'memo': memo, 'utts': utts})
    return out

def to4(rows):
    """직전의 '안건 번호' 라벨을 현재 안건으로 보고 4라벨을 만든다.

    cur_agenda는 **이 창을 보기 직전에** 시스템이 들고 있던 안건이다. 분류기 평가
    입력은 (cur_agenda, 창)이고 정답은 label이 '안건 안'이면 1, 아니면 0이다.
    창 안에서 1→2로 바뀌면 cur_agenda=1, label='다른 안건' → 분류기 정답 0.
    """
    cur = 1                                        # 실시간 시스템은 1번 안건을 들고 회의를 시작한다
    for r in rows:
        v = r['raw']
        r['cur_agenda'] = cur                          # 갱신하기 전에 기록한다
        if v.isdigit():
            n = int(v)
            r['label'] = '안건 안' if n == cur else '다른 안건'
            cur = n
        elif v == '딴일':  r['label'] = '다른 안건'
        elif v == '사교':  r['label'] = '사교·관계'
        elif v == '이탈':  r['label'] = '이탈'
        else:              r['label'] = None          # 미기입 또는 ?
        r['ce_gold'] = None if r['label'] is None or r['cur_agenda'] is None \
                       else int(r['label'] == '안건 안')
    return rows

def main():
    files = sorted(glob.glob(f'{SRC}/SDSC*.md'))
    if not files: raise SystemExit(f'{SRC}에 라벨링 파일이 없다')
    allrows, bad = [], []
    for f in files:
        rows = read(f)
        for r in rows:
            v = r['raw']
            if v and not (v.isdigit() or v in VALID):
                bad.append((r['conv'], r['win'], v))
            if v.isdigit() and not 1 <= int(v) <= r['n_agenda']:
                bad.append((r['conv'], r['win'], f'안건 {v} (이 회의는 {r["n_agenda"]}개)'))
        allrows += to4(rows)

    done = [r for r in allrows if r['raw']]
    amb  = [r for r in allrows if r['raw'] == '?']
    io.open(OUT, 'w', encoding='utf-8').writelines(
        json.dumps(r, ensure_ascii=False) + '\n' for r in allrows)

    print(f'창 {len(allrows)}개 중 기입 {len(done)}개 ({len(done)/len(allrows)*100:.0f}%)'
          f'  → {OUT}')
    if bad:
        print(f'\n[오기입 {len(bad)}건]')
        for c, w, v in bad[:20]: print(f'   {c} 창{w:02d}: 「{v}」')
    if not done: return
    c = collections.Counter(r['label'] for r in done if r['label'])
    print('\n4라벨 분포')
    for k, v in c.most_common(): print(f'   {k:8s} {v:4d}  {v/sum(c.values())*100:5.1f}%')
    print(f'   애매 {len(amb)}개 ({len(amb)/len(done)*100:.1f}%)'
          f"{'  ← 10% 넘음. 지침을 고쳐야 한다' if len(amb) > len(done)*0.1 else ''}")
    # 전환 지점 = 안건 번호가 바뀐 창
    sh = sum(1 for r in done if r['label'] == '다른 안건')
    print(f'\n전환(다른 안건) {sh}개 · 회의당 {sh/len(files):.1f}개')

if __name__ == '__main__':
    main()
