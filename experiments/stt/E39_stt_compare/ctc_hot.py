# -*- coding: utf-8 -*-
"""E39 M4 — M1(글자 언어 모델 빔 탐색) + 안건 낱말 힌트 (12-07, 사용자 "①이랑 ② 둘 다 진행해").

회의 전에 입력한 안건 제목·키워드·참석자 이름에서 낱말을 뽑아(hot_words), 빔 탐색 중 그 낱말의 글자가 순서대로 나오면
한 글자마다 γ를 더한다. 낱말이 중간에 끊기면 더했던 만큼 도로 뺀다(문맥 그래프 방식 — 다 나온 낱말만 점수가 남음).
띄어쓰기는 무시하고 이어 본다. 끝나지 않은 부분 점수는 마지막에 고를 때 뺀다. γ = 0이면 M1(ctc_lm.Decoder)과 똑같다.

  words = hot_words(['부스 메뉴와 가격 정하기', '당일 역할 분담', '홍보 방법'])   → ['부스', '메뉴', '가격', '당일', '역할', '분담', '홍보']
  HotDecoder(sv, lm, words, gamma=1.0, alpha=0.2, beta=0.5, beam=8).decode(logprobs) → 글
"""
import re
import numpy as np

import ctc_lm
from ctc_lm import NEG

GENERIC = ('정하기', '정하는', '방법', '결정', '논의', '관련', '문제', '계획', '여부', '기준')   # app/detection/agenda_cue.GENERIC과 같게
JOSA = ('이랑', '으로', '와', '과', '랑', '을', '를', '은', '는', '도', '에', '로')               # '의·이·가'는 안 뗌(회의·떡볶이)
SPLIT = re.compile(r'[\s/·,()\[\]:;—–\-]+')


def hot_words(texts):
    out = []
    for t in texts:
        for w in SPLIT.split(t or ''):
            w = re.sub(r'[^가-힣]', '', w)
            for s in JOSA:
                if w.endswith(s) and len(w) - len(s) >= 2:
                    w = w[:-len(s)]
                    break
            if len(w) >= 2 and w not in GENERIC and w not in out:
                out.append(w)
    return out


class Trie:
    def __init__(self, words):
        self.ch, self.end = [{}], [False]
        for w in words:
            n = 0
            for c in w:
                nx = self.ch[n].get(c)
                if nx is None:
                    nx = len(self.ch)
                    self.ch.append({}); self.end.append(False); self.ch[n][c] = nx
                n = nx
            self.end[n] = True


class HotDecoder(ctc_lm.Decoder):
    def __init__(self, sv, lm, words, gamma=1.0, **kw):
        super().__init__(sv, lm, **kw)
        self.trie, self.gamma = Trie(words), gamma

    def _enter(self, nx, acc, add):
        """글자 하나 맞음 → γ 더함. 낱말 끝이면 점수 확정(acc 0), 더 긴 낱말이 없으면 처음으로."""
        add += self.gamma
        acc += self.gamma
        if self.trie.end[nx]:
            acc = 0.0
            if not self.trie.ch[nx]:
                nx = 0
        return nx, acc, add

    def _hot(self, node, acc, s):
        """(지금 자리, 아직 확정 안 된 점수, 기호) → (새 자리, 새 미확정 점수, 더할 점수)."""
        if self.gamma == 0:
            return 0, 0.0, 0.0
        if s == '_':
            return node, acc, 0.0                                   # 띄어쓰기는 무시
        if s is None:
            return 0, 0.0, -acc                                     # 숫자·영문 등: 끊김
        nx = self.trie.ch[node].get(s)
        if nx is not None:
            return self._enter(nx, acc, 0.0)
        add = -acc                                                  # 끊김 → 더했던 것 도로 뺌
        nx = self.trie.ch[0].get(s) if node != 0 else None          # 이 글자부터 새 낱말?
        if nx is not None:
            return self._enter(nx, 0.0, add)
        return 0, 0.0, add

    def _step(self, ctx, hn, ha, tok):
        add = 0.0
        for s in self.sym[tok]:
            if s is None:
                add += self.beta
                hn, ha, h = self._hot(hn, ha, None)
                add += h
                continue
            if s == '_' and (not ctx or ctx.endswith('_') or ctx.endswith('^')):
                continue
            add += self.alpha * self.lm.logp(ctx, s) + self.beta
            ctx = (ctx + s)[-(self.lm.order - 1):]
            hn, ha, h = self._hot(hn, ha, s)
            add += h
        return add, ctx, hn, ha

    def decode(self, lp):
        """ctc_lm.Decoder.decode와 같고, 줄 상태에 (힌트 자리, 미확정 점수)를 더 들고 간다."""
        if len(lp) == 0:
            return ''
        start = '^' * (self.lm.order - 1)
        beams = {(): [0.0, NEG, 0.0, start, 0, 0.0]}
        for t in range(len(lp)):
            row = lp[t]
            if row[0] > self.blank_skip:
                for v in beams.values():
                    v[0] = np.logaddexp(v[0], v[1]) + row[0]
                    v[1] = NEG
                continue
            cand = np.argpartition(-row, self.topk)[:self.topk]
            cand = [int(c) for c in cand if c != 0 and row[c] > self.prune]
            nb = {}
            for k, (pb, pnb, lms, ctx, hn, ha) in beams.items():
                tot = np.logaddexp(pb, pnb)
                v = nb.get(k)
                if v is None:
                    v = nb[k] = [NEG, NEG, lms, ctx, hn, ha]
                v[0] = np.logaddexp(v[0], tot + row[0])
                last = k[-1] if k else None
                for c in cand:
                    pc = row[c]
                    if c == last:
                        v[1] = np.logaddexp(v[1], pnb + pc)
                        src_p = pb + pc
                    else:
                        src_p = tot + pc
                    if src_p <= NEG / 2:
                        continue
                    k2 = k + (c,)
                    w = nb.get(k2)
                    if w is None:
                        add, ctx2, hn2, ha2 = self._step(ctx, hn, ha, c)
                        w = nb[k2] = [NEG, NEG, lms + add, ctx2, hn2, ha2]
                    w[1] = np.logaddexp(w[1], src_p)
            beams = dict(sorted(nb.items(), key=lambda kv: -(np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2]))[:self.beam])
        best = max(beams.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2] - kv[1][5])[0]
        return self.sv.ids_to_text(list(best))
