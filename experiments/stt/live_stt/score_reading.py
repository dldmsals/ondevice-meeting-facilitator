#!/usr/bin/env python3
"""Score a live_stt transcript of the reading script (STT_읽기_스크립트.txt) on the PC.
The recogniser cuts utterances differently from the script sentences, so the whole read part is aligned to the whole
script at character level (edit-distance backtrace) and the errors are then attributed to script sentences.
Normalisation as in stt_eval/run_stt.py: digits -> Sino-Korean reading, keep only Hangul and Latin letters.
For scoring, numbers in the script are written as digits (as Whisper writes them), so "십일월"/"11월" both count as right.

usage: python score_reading.py <transcript.txt> [--drop "phrase" ...]"""
import argparse, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stt_eval"))
from run_stt import norm  # noqa: E402

SCRIPT = [  # same order as STT_읽기_스크립트.txt, numbers as digits for scoring
    "지금부터 오늘 회의를 시작하겠습니다.",
    "첫 번째 안건은 다음 달 행사 장소를 정하는 것입니다.",
    "지난주에 받은 견적서 세 개를 먼저 비교해 보겠습니다.",
    "그럼 이 안건은 여기서 정리하고 다음으로 넘어가죠.",
    "혹시 다른 의견 있으신 분 계신가요?",
    "발표는 11월 25일 오후 3시로 잡았습니다.",
    "예산은 총 250만 원이고, 그중 장소 대여에 80만 원이 들어갑니다.",
    "참가 신청은 42명이 했고 그중 15명이 학생입니다.",
    "보드에서 큐웬 모델을 GPU로 돌리면 응답이 5초 정도 걸립니다.",
    "마이크 어레이에서 들어온 소리를 위스퍼로 받아 적습니다.",
    "다음 주까지 로라 학습 결과를 슬라이드로 정리해 주세요.",
    "네, 맞아요.",
    "아 그래요? 저는 처음 들었어요.",
    "잠깐만요, 그 부분 다시 한번 말씀해 주시겠어요?",
    "근데 오늘 점심 뭐 드셨어요? 학교 앞에 새로 생긴 국밥집 괜찮던데요.",
    "아 맞다, 다음 주 월요일에 동아리 회비 정산 마감이에요.",
    "어제 비가 엄청 와서 버스가 20분이나 늦게 왔어요.",
    "회의 중에 대화가 안건에서 벗어나면 시스템이 이를 감지해서 적절한 시점에 부드럽게 원래 안건으로 돌아오도록 알려 주는 것이 이번 프로젝트의 목표입니다.",
    "다만 너무 자주 끼어들면 오히려 회의 흐름을 방해할 수 있어서 마지막 개입 이후 최소 2분은 기다리도록 설정했습니다.",
    "오늘 회의는 여기까지 하고 결정된 내용은 제가 정리해서 단톡방에 올리겠습니다.",
]


def align(ref, hyp):
    """Levenshtein with backtrace; returns per-reference-character cost and insertions attributed to the next char."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    cost = [0] * (n + 1)  # cost[i] = errors charged to ref char i (index n collects trailing insertions)
    hyp_of = [""] * n
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            cost[i - 1] += ref[i - 1] != hyp[j - 1]; hyp_of[i - 1] = hyp[j - 1] + hyp_of[i - 1]; i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            cost[i - 1] += 1; i -= 1                       # deletion
        else:
            cost[min(i, n - 1) if i < n else n] += 1       # insertion, charged to the following ref char
            if i < n:
                hyp_of[i] = hyp[j - 1] + hyp_of[i]
            j -= 1
    return cost, hyp_of, d[n][m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript"); ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--start", default="지금부터"); ap.add_argument("--end", default="올리겠습니다")
    a = ap.parse_args()
    lines = [re.sub(r"^\[[\d:]+\]\s*", "", l).strip() for l in open(a.transcript, encoding="utf-8") if l.strip()]
    text = " ".join(lines)
    s, e = text.find(a.start), text.rfind(a.end)
    read = text[s:e + len(a.end)] if s >= 0 and e >= 0 else text
    for p in a.drop:
        read = read.replace(p, " ")
    refs = [norm(x) for x in SCRIPT]
    ref, hyp = "".join(refs), norm(read)
    cost, hyp_of, total = align(ref, hyp)
    print(f"read part: {len(hyp)} chars recognised vs {len(ref)} chars in script | CER {total / len(ref):.3f} ({total} edits)\n")
    k = 0
    for idx, (orig, r) in enumerate(zip(SCRIPT, refs), 1):
        c = sum(cost[k:k + len(r)]) + (cost[len(ref)] if idx == len(SCRIPT) else 0)
        got = "".join(hyp_of[k:k + len(r)])
        print(f"{idx:2d}. CER {c / len(r):5.2f}  {orig}\n    -> {got or '(빠짐)'}")
        k += len(r)


if __name__ == "__main__":
    main()
