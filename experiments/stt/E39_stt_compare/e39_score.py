# -*- coding: utf-8 -*-
"""E39 채점 — rec3 대본 정답(맥 전용)과 받아쓰기 결과의 글자 오류율 (12-06).

정답 46줄을 이어 붙인 글 G, 받아쓰기 발언을 시간 순으로 이어 붙인 글 H (둘 다 띄어쓰기·문장부호 뺌).
H의 앞뒤(회의 전후 잡담)는 공짜로 건너뛰는 정렬(semi-global)로 회의 부분만 맞댄다 → 오류 = 바뀜+빠짐+끼어듦, ÷ |G|.
11-24에 손으로 잰 10.1%(1,072자, 바뀜 60 · 빠짐 35 · 끼어듦 13)와 같은 방식인지 저장된 받아쓰기로 먼저 맞춘다.

글자는 화면에도 파일에도 안 쓴다(숫자만). 받아쓰기 원자료는 맥 전용 ~/받아쓰기_E39/.

  python3 experiments/stt/E39_stt_compare/e39_score.py <hyp.jsonl> [<hyp2.jsonl> ...]      (jsonl 줄마다 {"start_ms", "text"} 또는 {"i", "text"})
"""
import json, os, re, sys

GOLD = os.path.expanduser('~/Downloads/회의테스트_3인_정답.json')
STRIP = re.compile(r'[^가-힣A-Za-z0-9]')


def norm(t):
    return STRIP.sub('', t or '')


def gold_text():
    return ''.join(norm(x['text']) for x in json.load(open(GOLD, encoding='utf-8'))['lines'])


def hyp_text(path):
    L = [json.loads(l) for l in open(path, encoding='utf-8', errors='surrogateescape') if l.strip()]
    L.sort(key=lambda u: u.get('start_ms', u.get('i', 0)))
    return ''.join(norm(u.get('text')) for u in L)


def align(G, H):
    """G 전체를 H의 한 구간과 맞댄다(H 앞뒤는 공짜). → (바뀜, 빠짐, 끼어듦)."""
    n, m = len(G), len(H)
    INF = 10 ** 9
    # d[j] = (비용, 바뀜, 빠짐, 끼어듦) — G[:i]를 H[..j]에서 끝나는 구간과 맞댄 최소
    prev = [(0, 0, 0, 0)] * (m + 1)                      # i=0: H 어디서 시작해도 공짜
    for i in range(1, n + 1):
        cur = [(INF, 0, 0, 0)] * (m + 1)
        cur[0] = (prev[0][0] + 1, prev[0][1], prev[0][2] + 1, prev[0][3])
        g = G[i - 1]
        for j in range(1, m + 1):
            p = prev[j - 1]
            best = (p[0] + (g != H[j - 1]), p[1] + (g != H[j - 1]), p[2], p[3])
            q = prev[j]                                   # G 글자 빠짐
            if q[0] + 1 < best[0]:
                best = (q[0] + 1, q[1], q[2] + 1, q[3])
            r = cur[j - 1]                                # H 글자 끼어듦
            if r[0] + 1 < best[0]:
                best = (r[0] + 1, r[1], r[2], r[3] + 1)
            cur[j] = best
        prev = cur
    return min(prev)[1:]


def score(path, G=None):
    G = G or gold_text()
    s, d, i = align(G, hyp_text(path))
    return {'n': len(G), 'sub': s, 'del': d, 'ins': i, 'cer': round((s + d + i) / len(G), 4)}


if __name__ == '__main__':
    G = gold_text()
    print(f'정답 {len(G)}자')
    for p in sys.argv[1:]:
        r = score(p, G)
        print(f"{os.path.basename(p)}: 글자 오류율 {r['cer']:.1%} (바뀜 {r['sub']} · 빠짐 {r['del']} · 끼어듦 {r['ins']})")
