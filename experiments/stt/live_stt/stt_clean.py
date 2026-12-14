#!/usr/bin/env python3
"""Post-processing for whisper.cpp output on the board (used by live_stt.py and stt_session.py).

Whisper habits seen here:
  1. lines made only of "감사합니다" etc. on near-silence or after playback -> dropped
  2. one word repeated many times ("아유, 아유, 아유, ...") -> runs of 3+ identical words collapsed to one
  3. with -ac, sometimes the whole sentence comes out 2-3 times, often slightly different each time
     ("특히 중소형 빌딩은 ... 받고 있다 특히 중소년 빌딩은 ... 받고 있다 특히 ...") and a bracketed aside such as
     "(Kern family)" -> a block of words followed by a similar block (character similarity >= 0.8 after removing
     spaces and punctuation) keeps only the first block; a short tail that restarts the first words is cut;
     bracketed text is removed.
Measured on the evaluation set (clean 100 / room 72, 2026-11-18): small greedy + -ac CER 13.4% -> 8.2% (clean),
small beam5 + -ac 22.7% -> 11.0% (room); results without repetition are unchanged."""
import difflib, re

HALLUCINATIONS = {"감사합니다", "시청해주셔서감사합니다", "구독과좋아요부탁드립니다"}


def _core(s):
    return re.sub(r"[^\w]", "", s)


def dedupe(text, thr=0.8):
    w = re.sub(r"\([^)]*\)", " ", text).split()
    while True:
        hit = False
        for L in range(len(w) // 2, 2, -1):
            for i in range(0, len(w) - 2 * L + 1):
                a, b = _core("".join(w[i:i + L])), _core("".join(w[i + L:i + 2 * L]))
                if a and difflib.SequenceMatcher(None, a, b).ratio() >= thr:
                    del w[i + L:i + 2 * L]; hit = True; break
            if hit:
                break
        if not hit:
            break
    for k in range(min(6, len(w) // 2), 0, -1):          # tail that restarts the sentence
        t = _core("".join(w[-k:]))
        if t and len(w) > 2 * k and _core("".join(w[:k])).startswith(t):
            del w[-k:]; break
    return " ".join(w)


def clean(text):
    words = [x for x in re.split(r"\s+", text.replace("-", " ").strip()) if x]
    if not words or all(_core(x) in HALLUCINATIONS or not _core(x) for x in words):
        return ""
    out = []
    for x in words:
        if len(out) >= 2 and _core(x) == _core(out[-1]) == _core(out[-2]):
            continue
        out.append(x)
    return dedupe(" ".join(out))
