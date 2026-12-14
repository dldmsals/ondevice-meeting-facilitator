#!/usr/bin/env python3
"""Mid-meeting recap test, step 1 (PC): build the Qwen requests for the "decision memo" from a session transcript.

Live design being tested: every --win seconds of meeting time, the utterances that started in that window are sent to
Qwen with the agenda list; Qwen returns the decisions made in them, each with its agenda number (0 = not an agenda
item) and the utterance numbers it came from. The memo is the union over windows; a recap is read from the memo.
No answer key goes into the requests: Qwen is not told which agenda is current or which lines are off-topic.

Conditions:
  F  filtered: only utterances that look like a decision (rule cues below) + the utterance before an acceptance cue
  W  whole window
Each window also carries the last 2 utterances of the previous window as context (marked, not to be extracted from).

usage: python prep_recap.py <session> <stt.jsonl> <out.jsonl> [--start "04:53:36"] [--win 30]
Seat names are mapped to people with --names "자리 303도=A,자리 334도=B,자리 109도=C" (what people register live)."""
import argparse, datetime, json, re

TOPIC = "학과 축제 부스 준비"
AGENDAS = ["부스 메뉴와 가격 정하기", "당일 역할 분담", "홍보 방법"]
SYSTEM = (
    "너는 회의 기록 도우미다. [대화]에서 회의에서 '정해진 것'만 뽑는다.\n"
    "- 정해진 것: 사람들이 받아들인 결정, 그리고 누가 무엇을 언제까지 하기로 한 일.\n"
    "- 뽑지 않는 것: 제안만 하고 받아들여지지 않은 것, 질문, 잡담, 안건 목록과 상관없는 얘기(다른 수업, 과제 등).\n"
    "- [앞 대화]는 이해를 돕는 참고용이다. 거기서는 뽑지 않는다.\n"
    "- 대화에 없는 내용은 절대 쓰지 마라. 문장은 짧게, 대화에 나온 말을 그대로 써라.\n"
    "- agenda에는 그 결정이 속한 안건 번호를 쓴다. 어느 안건에도 속하지 않으면 0.\n"
    '출력은 JSON 한 줄: {"decisions":[{"agenda":번호,"text":"짧은 문장","from":[발화번호]}]}. 없으면 {"decisions":[]}')
# v2 (after v1 copied the agenda titles back as "decisions"): no agenda list, one worked example from another
# meeting (not from the test data); agenda is not asked, the recap uses "decided since the last recap".
SYSTEM2 = (
    "회의 대화에서 '정해진 것'만 뽑아라.\n"
    "- 정해진 것: 다른 사람이 받아들였거나, '~로 하죠', '~할게요'처럼 하기로 한 것.\n"
    "- 빼는 것: 질문, 제안만 하고 끝난 것, 잡담, 회의와 상관없는 수업·과제 얘기.\n"
    "- [앞 대화]에서는 뽑지 않는다. 대화에 나온 단어로 짧게 쓴다. 대화에 없는 내용은 쓰지 않는다.\n"
    '출력은 JSON 한 줄: {"decisions":[{"text":"짧은 문장","from":[발화번호]}]}. 없으면 {"decisions":[]}\n\n'
    "예시 (다른 회의)\n[대화]\n[1] A: 회식은 금요일 어때요?\n[2] B: 좋아요, 금요일로 하죠.\n[3] C: 장소는 제가 예약할게요.\n"
    "[4] B: 근데 어제 영화 봤어요?\n"
    '출력: {"decisions":[{"text":"회식은 금요일","from":[1,2]},{"text":"장소 예약은 C","from":[3]}]}')
DECIDE = re.compile(r"하죠|하자|할게요|할께요|하겠습니다|걸로|정리|확정|로 하고|로 해요|맡|부탁|올릴게요|사 올게요|챙길게요|잡고")
ACCEPT = re.compile(r"좋아요|좋네요|좋습니다|그렇네요|그래요|그럼")
NUMBER = re.compile(r"천|만 ?원|원에|원 정도|시부터|시까지|시 반|요일|장 정도|명이|두 팀|오전|오후")


def hms(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).strftime("%H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("stt"); ap.add_argument("out")
    ap.add_argument("--start", default="04:53:36"); ap.add_argument("--win", type=int, default=30)
    ap.add_argument("--names", default="자리 303도=A,자리 334도=B,자리 109도=C")
    ap.add_argument("--variant", default="v1", choices=["v1", "v2"])
    a = ap.parse_args()
    names = dict(x.split("=") for x in a.names.split(","))
    utts = [json.loads(l) for l in open(f"{a.session}/{a.stt}", encoding="utf-8") if l.strip()]
    utts = [u for u in utts if hms(u["start_ms"]) >= a.start]
    for i, u in enumerate(utts, 1):
        u["id"] = i; u["who"] = names.get(u["name"], "?")
    t0 = utts[0]["start_ms"]; nwin = (utts[-1]["start_ms"] - t0) // (a.win * 1000) + 1
    head = f"[회의 주제] {TOPIC}\n[안건 목록]\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(AGENDAS, 1))
    line = lambda u: f"[{u['id']}] {u['who']}: {u['text']}"
    with open(a.out, "w", encoding="utf-8") as fo:
        for cond in "FW":
            for w in range(nwin):
                lo, hi = t0 + w * a.win * 1000, t0 + (w + 1) * a.win * 1000
                cur = [u for u in utts if lo <= u["start_ms"] < hi]
                prev = [u for u in utts if u["start_ms"] < lo][-2:]
                if cond == "F":
                    keep = set()
                    for k, u in enumerate(cur):
                        if DECIDE.search(u["text"]) or NUMBER.search(u["text"]):
                            keep.add(u["id"])
                        if ACCEPT.search(u["text"]):
                            keep.add(u["id"])
                            if k > 0:
                                keep.add(cur[k - 1]["id"])
                    cur = [u for u in cur if u["id"] in keep]
                if not cur:
                    continue
                user = ("" if a.variant == "v2" else head + "\n\n") + "[앞 대화]\n" + \
                    ("\n".join(line(u) for u in prev) or "(없음)") + "\n\n[대화]\n" + "\n".join(line(u) for u in cur)
                sysm = SYSTEM2 if a.variant == "v2" else SYSTEM
                fo.write(json.dumps({"cond": cond + ("2" if a.variant == "v2" else ""), "win": w, "t_end_ms": cur[-1]["end_ms"],
                                     "ids": [u["id"] for u in cur],
                                     "messages": [{"role": "system", "content": sysm}, {"role": "user", "content": user}]},
                                    ensure_ascii=False) + "\n")
    json.dump([{k: u[k] for k in ("id", "who", "start_ms", "end_ms", "text")} for u in utts],
              open(a.out.replace(".jsonl", "_utts.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(utts)} utterances from {a.start}, {nwin} windows of {a.win}s -> {a.out}")


if __name__ == "__main__":
    main()
