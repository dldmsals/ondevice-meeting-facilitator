# -*- coding: utf-8 -*-
"""E39 M1 — 한국어 글자 언어 모델 + CTC 빔 탐색 (12-06).

SenseVoice는 순간마다 조각 25,055개에 확률을 매긴다. 지금은 1등만 이어 붙인다(그래서 "도별퀴즈" 같은 없는 낱말이 나온다).
여기서는 후보 줄을 beam개 들고 가며 점수 = CTC 소리 점수 + α·(언어 모델 log 확률) + β·(글자 수)로 고른다.
언어 모델은 한국어 글로만 만든 글자(음절)+띄어쓰기 n-gram(build_char_lm.py). 안건 낱말 가산점은 없다(사용자).

  NGram.load(path) → .logp(ctx, ch)            (ctx = 앞 글자들 문자열, 띄어쓰기는 '_', 시작은 '^')
  Decoder(sv, lm, alpha, beta, beam).decode(logprobs) → 글
"""
import math, pickle, re
import numpy as np

HANGUL = re.compile(r'[가-힣]')
NEG = -1e30


class NGram:
    def __init__(self, d):
        self.order, self.prob, self.bow, self.unk = d['order'], d['prob'], d['bow'], d['unk']
        self.cache = {}

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return cls(pickle.load(f))

    def logp(self, ctx, ch):
        """자연로그 P(ch | ctx). ARPA 방식 되물림: 있으면 그 값, 없으면 bow(ctx) + P(ch | ctx[1:])."""
        ctx = ctx[-(self.order - 1):]
        key = (ctx, ch)
        v = self.cache.get(key)
        if v is not None:
            return v
        b = 0.0
        h = ctx
        while True:
            p = self.prob.get(h + ch)
            if p is not None:
                v = b + p
                break
            if not h:
                v = b + self.unk
                break
            b += self.bow.get(h, 0.0)
            h = h[1:]
        if len(self.cache) > 500000:
            self.cache.clear()
        self.cache[key] = v
        return v


def piece_symbols(piece):
    """조각 → 언어 모델 기호들. '▁' = 띄어쓰기 '_', 한글 = 그 글자, 나머지(숫자·영문·문장부호) = None(점수 0으로)."""
    out = []
    for c in piece:
        if c == '▁':
            out.append('_')
        elif HANGUL.match(c):
            out.append(c)
        else:
            out.append(None)
    return out


class Decoder:
    def __init__(self, sv, lm, alpha=0.5, beta=1.0, beam=8, topk=10, prune=-8.0, blank_skip=-0.0005):
        self.sv, self.lm = sv, lm
        self.alpha, self.beta, self.beam, self.topk, self.prune, self.blank_skip = alpha, beta, beam, topk, prune, blank_skip
        self.sym = [piece_symbols(p) if not sv.special[i] else [] for i, p in enumerate(sv.vocab)]
        self.nonlm = np.array([any(s is None for s in self.sym[i]) for i in range(len(sv.vocab))])

    def _lm_step(self, ctx, tok):
        """조각 하나를 붙일 때 → (더할 점수, 새 문맥)."""
        add = 0.0
        for s in self.sym[tok]:
            if s is None:
                add += self.beta                         # 숫자·영문·문장부호: 언어 모델 점수 0, 글자 보너스만
                continue
            if s == '_' and (not ctx or ctx.endswith('_') or ctx.endswith('^')):
                continue                                  # 맨 앞·겹친 띄어쓰기는 건너뜀
            add += self.alpha * self.lm.logp(ctx, s) + self.beta
            ctx = (ctx + s)[-(self.lm.order - 1):]
        return add, ctx

    def decode(self, lp):
        """lp: [T, V] log 확률(sv.logits 결과). → 글."""
        if len(lp) == 0:
            return ''
        start = '^' * (self.lm.order - 1)
        # 줄: 조각 번호 튜플 → [pb, pnb, lm 점수, 문맥]
        beams = {(): [0.0, NEG, 0.0, start]}
        for t in range(len(lp)):
            row = lp[t]
            if row[0] > self.blank_skip:                 # 거의 확실한 빈칸 프레임: 빈칸만
                for v in beams.values():
                    v[0] = np.logaddexp(v[0], v[1]) + row[0]
                    v[1] = NEG
                continue
            cand = np.argpartition(-row, self.topk)[:self.topk]
            cand = [int(c) for c in cand if c != 0 and row[c] > self.prune]
            nb = {}

            def get(k, src):
                v = nb.get(k)
                if v is None:
                    v = nb[k] = [NEG, NEG, src[2], src[3]]
                return v

            for k, (pb, pnb, lms, ctx) in beams.items():
                tot = np.logaddexp(pb, pnb)
                v = get(k, (0, 0, lms, ctx))
                v[0] = np.logaddexp(v[0], tot + row[0])            # 빈칸
                last = k[-1] if k else None
                for c in cand:
                    pc = row[c]
                    if c == last:
                        v[1] = np.logaddexp(v[1], pnb + pc)        # 같은 조각 이어짐(합침)
                        src_p = pb + pc                            # 빈칸 뒤 같은 조각 = 새 조각
                    else:
                        src_p = tot + pc
                    if src_p <= NEG / 2:
                        continue
                    k2 = k + (c,)
                    w = nb.get(k2)
                    if w is None:
                        add, ctx2 = self._lm_step(ctx, c)
                        w = nb[k2] = [NEG, NEG, lms + add, ctx2]
                    w[1] = np.logaddexp(w[1], src_p)
            beams = dict(sorted(nb.items(), key=lambda kv: -(np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2]))[:self.beam])
        best = max(beams.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]) + kv[1][2])[0]
        return self.sv.ids_to_text(list(best))
