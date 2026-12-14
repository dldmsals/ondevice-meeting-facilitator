#!/usr/bin/env python3
"""Mid-meeting recap test, step 3 (PC): score the decision memo (run_recap.py output) against
회의테스트_3인_결론정답.json (PC only).

- Memo item = one decision Qwen returned (agenda, text, from). Items whose "from" utterances do not contain most of the
  item's words are flagged "unverified" (the planned guard against made-up conclusions); scores are given with and
  without them.
- A recap point (after a script line) sees the items of windows that had closed and been processed by then
  (window close + Qwen wall time <= time of that line's end). "eventually" = all windows.
- Gold decision is found if one item has all its keyword groups and the right agenda (0a: any agenda).
usage: python score_recap.py <session> <stt.jsonl> <req_utts.json> <out.jsonl> [--win 30]"""
import argparse, collections, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_session import align_pairs  # noqa: E402
from score_reading import norm  # noqa: E402

AG = {1: "부스 메뉴와 가격", 2: "당일 역할 분담", 3: "홍보 방법"}


def line_end_times(session, stt, key):
    utts = [json.loads(l) for l in open(f"{session}/{stt}", encoding="utf-8") if l.strip()]
    hyp, tms = "", []
    for u in utts:
        t = norm(u["text"]); hyp += t
        tms += [u["start_ms"] + (u["end_ms"] - u["start_ms"]) * (i + 0.5) / max(1, len(t)) for i in range(len(t))]
    l1, ln = norm(key[0]["text"]), norm(key[-1]["text"])
    s = next((max(0, hyp.find(l1[o:o + 6]) - o) for o in range(len(l1) - 5) if hyp.find(l1[o:o + 6]) >= 0), 0)
    e = next((hyp.rfind(ln[o - 6:o]) + (len(ln) - o) + 6 for o in range(len(ln), 5, -1) if hyp.rfind(ln[o - 6:o]) >= 0), len(hyp))
    hyp, tms = hyp[s:e], tms[s:e]
    refs = [norm(x["text"]) for x in key]
    _, match, _ = align_pairs("".join(refs), hyp)
    ends, k, last = {}, 0, tms[0]
    for idx, r in enumerate(refs):
        js = [match[i] for i in range(k, k + len(r)) if match[i] is not None]
        last = tms[max(js)] if js else last
        ends[idx + 1] = last; k += len(r)
    return ends


def has(text, groups):
    t = text.replace(" ", "")
    return all(any(x.replace(" ", "") in t for x in g) for g in groups)


def verified(item, utt):
    src = "".join(utt[i]["text"] for i in item.get("from", []) if i in utt).replace(" ", "")
    if not src:
        return False
    toks = [w for w in re.findall(r"[가-힣A-Za-z0-9]+", item.get("text", "")) if len(w) >= 2]
    return bool(toks) and sum(w[:2] in src for w in toks) / len(toks) >= 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("stt"); ap.add_argument("utts"); ap.add_argument("out")
    ap.add_argument("--win", type=int, default=30)
    a = ap.parse_args()
    gold = json.load(open(f"{HERE}/회의테스트_3인_결론정답.json", encoding="utf-8"))
    key = json.load(open(f"{HERE}/회의테스트_3인_정답.json", encoding="utf-8"))["lines"]
    ends = line_end_times(a.session, a.stt, key)
    utt = {u["id"]: u for u in json.load(open(a.utts, encoding="utf-8"))}
    t0 = min(u["start_ms"] for u in utt.values())
    rows = []
    for path in a.out.split(","):
        rows += [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rtimes = [ends[rp["after_line"]] + 1500 for rp in gold["recap_points"]]

    def by_section(items, label):
        """Recap = what was decided since the last recap (agenda ignored): items ready in (t_prev, t_now] vs gold
        lines in (prev_line, line]."""
        print(f"  [구간 기준: 지난 정리 뒤 새로 정해진 것, 안건 무시] {label}")
        tot_h = tot_f = tot_w = 0; prev_t, prev_l = float("-inf"), 0
        for rp, t in zip(gold["recap_points"], rtimes):
            pool = [d for d in items if prev_t < d["ready"] <= t]
            want = [x for x in gold["decisions"] if prev_l < x["line"] <= rp["after_line"]]
            hard = [x for x in want if not x.get("soft")]
            hit = lambda x: any(has(d["text"], x["kw"]) for d in pool)
            late = [x["id"] for x in want if not hit(x) and any(has(d["text"], x["kw"]) and d["ready"] > t for d in items)]
            wrong = [d["text"][:30] for d in pool if not any(has(d["text"], x["kw"]) for x in gold["decisions"])]
            tot_h += len(hard); tot_f += sum(hit(x) for x in hard); tot_w += len(wrong)
            print(f"   {rp['name']:24s}: 정답 {sum(hit(x) for x in hard)}/{len(hard)} (+선택 {sum(hit(x) for x in want if x.get('soft'))})"
                  f", 늦게 나옴 {late or '-'}, 정답 아닌 항목 {len(wrong)} {wrong[:3]}")
            prev_t, prev_l = t, rp["after_line"]
        print(f"   합계: 정답 {tot_f}/{tot_h}, 정답 아닌 항목 {tot_w}")

    # rule-only baseline (no Qwen): every utterance with a decision cue, read as it is, ready when it ends
    sys.path.insert(0, HERE)
    from prep_recap import DECIDE  # noqa: E402
    rule = [{"agenda": None, "text": u["text"], "from": [u["id"]], "ready": u["end_ms"], "ok": True}
            for u in utt.values() if DECIDE.search(u["text"])]
    print(f"\n===== 조건 R (규칙만, Qwen 없음): 결정 신호가 있는 발화 {len(rule)}개를 그대로 씀")
    by_section(rule, "R")
    for cond in sorted({r["cond"] for r in rows}):
        rs = [r for r in rows if r["cond"] == cond]
        items, bad_json = [], 0
        for r in rs:
            try:
                ds = json.loads(r["content"]).get("decisions", [])
            except ValueError:
                bad_json += 1; ds = []
            ready = t0 + (r["win"] + 1) * a.win * 1000 + r["wall_s"] * 1000
            for d in ds if isinstance(ds, list) else []:
                if not isinstance(d, dict):
                    continue
                d = {"agenda": d.get("agenda"), "text": str(d.get("text", "")),
                     "from": [x for x in d.get("from", []) if isinstance(x, int)] if isinstance(d.get("from"), list) else [],
                     "win": r["win"], "ready": ready}
                d["ok"] = verified(d, utt)
                items.append(d)
        walls = sorted(r["wall_s"] for r in rs)
        print(f"\n===== 조건 {cond}: 요청 {len(rs)}개, JSON 실패 {bad_json}, 뽑은 항목 {len(items)} (근거 확인 통과 {sum(d['ok'] for d in items)})")
        print(f"  Qwen 1회 시간: 중앙 {walls[len(walls) // 2]:.1f}s, 최대 {walls[-1]:.1f}s | 입력 토큰 평균 "
              f"{sum(r['prompt_n'] or 0 for r in rs) / len(rs):.0f}, 출력 토큰 평균 {sum(r['predicted_n'] or 0 for r in rs) / len(rs):.0f}")
        print("  뽑은 항목 (창, 안건, 근거확인, 맞은 정답 / 하면 안 되는 것):")
        for d in items:
            g = [x["id"] for x in gold["decisions"] if has(d["text"], x["kw"]) and (x["agenda"] in (0, d["agenda"]))]
            gw = [x["id"] for x in gold["decisions"] if has(d["text"], x["kw"]) and x["id"] not in g]
            m = [x["text"][:12] for x in gold["must_not"] if has(d["text"], x["kw"])]
            d["gold"] = g
            tag = ",".join(g) if g else ("안건틀림:" + ",".join(gw) if gw else ("금지:" + "/".join(m) if m else "-"))
            print(f"   w{d['win']} 안건{d['agenda']} {'O' if d['ok'] else 'X'} [{tag}] {d['text']}  from{d['from']}")
        by_section(items, "전부")
        by_section([d for d in items if d["ok"]], "근거 확인 통과만")
        if all(d["agenda"] is None for d in items):
            continue
        for only_ok in (False, True):
            print(f"  [안건 기준, {'근거 확인 통과만' if only_ok else '전부'}]")
            for rp in gold["recap_points"]:
                t = ends[rp["after_line"]] + 1500
                for when, cut in (("그때", t), ("결국", float("inf"))):
                    pool = [d for d in items if d["ready"] <= cut and (d["ok"] or not only_ok)
                            and (rp["agenda"] == 0 or d["agenda"] == rp["agenda"])]
                    want = [x for x in gold["decisions"] if x["line"] <= rp["after_line"] and (rp["agenda"] == 0 or x["agenda"] == rp["agenda"])]
                    hard = [x for x in want if not x.get("soft")]
                    found = {x["id"] for x in want if any(x["id"] in d["gold"] for d in pool)}
                    wrong = [d for d in pool if not d["gold"]]
                    print(f"   {rp['name']:24s} {when}: 정답 {len([x for x in hard if x['id'] in found])}/{len(hard)}"
                          f" (+선택 {len([x for x in want if x.get('soft') and x['id'] in found])})"
                          f", 정답 아닌 항목 {len(wrong)}, 항목 {len(pool)}")
        # recap sentence as it would be spoken at R1..R4 (verified items, available then)
        print("  중간 정리 멘트 (근거 확인 통과, 그때 기준):")
        covered = set()
        for rp in gold["recap_points"][:4]:
            t = ends[rp["after_line"]] + 1500; ag = rp["agenda"]; covered.add(ag)
            seen, txt = set(), []
            for d in items:
                if d["ok"] and d["ready"] <= t and d["agenda"] == ag and d["text"] not in seen:
                    seen.add(d["text"]); txt.append(d["text"])
            rest = [AG[k] for k in AG if k not in covered]
            s = (f"지금까지 {AG[ag]}에 대해 이야기해서 " + ", ".join(txt) + "(으)로 정리됐어요.") if txt else \
                f"{AG[ag]} 얘기를 하고 있는데 아직 정해진 건 없어요."
            print(f"   {rp['name'][:2]}: {s}" + (f" 남은 안건은 {', '.join(rest)}이에요." if rest else ""))


if __name__ == "__main__":
    main()
