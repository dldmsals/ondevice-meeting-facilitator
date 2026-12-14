#!/usr/bin/env python3
"""P1 question-reformulation runner (board side, BLIND: no answer keys here).

Same server / window (TOK120) / user prompt as the Q final config (FINAL_TOK120); only the question and output change.
The model never sees the 4 labels: it answers "업무/친목" and "which agenda number (0 = none)", and code maps:
  친목 -> SOCIAL; 업무 & id == current -> CURRENT; 업무 & id in list -> SHIFT(id); 업무 & 0/invalid -> OFF.
  R1_single : one call, {"kind":..,"agenda_id":N}
  R2_twostep: call 1 {"kind":..}; only if 업무, call 2 {"agenda_id":N}. Both calls share the system + context prefix
              (the question is appended at the end of the user message) so call 2 reuses the KV cache.
Records use the qwen_format_exp2 schema so score2.py scores them unchanged.
usage: p1_reform.py --data dev --conds R1_single,R2_twostep --tag p1_dev [--limit k] [--resume 1]"""
import argparse, importlib.util, json, os, time

HOME = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("exp2", f"{HOME}/rubik-model-collision-followup/qwen_format/code/qwen_format_exp2.py")
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)

BASE_CFG = dict(X.DEFAULT, O="O2", L=4, E=1, A=2, B=1, C=1, T=1, F=1, W=["TOK", 120], secs=None)  # = FINAL_TOK120

KIND_DEF = ("업무 대화는 회의 안건, 다른 업무, 과제, 행정, 비용, 구매, 일정처럼 일을 논의하거나 결정하는 대화다. "
            "친목 대화는 식사, 날씨, 취미, 농담, 안부, 축하처럼 관계를 위한 대화다. 업무 단어가 나와도 목적이 감사나 친목이면 친목이다.")
AID_DEF = "안건 번호는 마지막 발언들이 실제로 논의하는 주제가 안건 목록의 몇 번 안건인지다. 목록의 어느 안건에도 해당하지 않으면 0이다."

SYS_R1 = ("너는 회의 진행 보조 AI다. 회의 안건 목록과 최근 대화가 주어진다. 최근 대화의 마지막 발언들을 읽고 두 가지를 답하라.\n"
          f"1) kind: 업무 또는 친목. {KIND_DEF}\n"
          f"2) agenda_id: {AID_DEF}\n"
          'JSON 한 줄로만 답하라: {"kind":"업무" 또는 "친목","agenda_id":번호}')
SYS_R2 = ("너는 회의 진행 보조 AI다. 회의 안건 목록과 최근 대화가 주어지고, 맨 끝에 [질문]이 하나 있다. "
          "최근 대화의 마지막 발언들을 기준으로 그 질문에만 답하라.\n"
          f"{KIND_DEF}\n{AID_DEF}\n"
          "JSON 한 줄로만 답하라.")
Q_KIND = '[질문] 마지막 발언들은 업무 대화인가, 친목 대화인가? {"kind":"업무" 또는 "친목"}'
Q_AID = '[질문] 마지막 발언들이 논의하는 주제는 안건 목록의 몇 번 안건인가? 목록에 없으면 0. {"agenda_id":번호}'

G_R1 = 'root ::= "{\\"kind\\":\\"" ("업무" | "친목") "\\",\\"agenda_id\\":" [0-9] "}"'
G_KIND = 'root ::= "{\\"kind\\":\\"" ("업무" | "친목") "\\"}"'
G_AID = 'root ::= "{\\"agenda_id\\":" [0-9] "}"'


def to_label(kind, aid, s):
    ids = {a["agenda_id"] for a in s["agenda_list"]}; cur = s["current_agenda_id"]
    if kind == "친목":
        return "SOCIAL", None
    if aid == cur:
        return "CURRENT", None
    if aid in ids:
        return "SHIFT", aid
    return "OFF", None


def merge(rs):
    """combine timings of 1-2 calls into one record (latency = sum, as the system waits for both)"""
    out = dict(rs[0])
    if len(rs) == 2:
        b = rs[1]
        out["total_ms"] = round(rs[0]["total_ms"] + b["total_ms"], 1)
        for k in ("prompt_n", "predicted_n", "prompt_ms"):
            out[k] = (rs[0].get(k) or 0) + (b.get(k) or 0)
        out["raw_output"] = rs[0]["raw_output"] + " | " + b["raw_output"]
        out["error"] = rs[0]["error"] or b["error"]
        out["call2_ms"] = b["total_ms"]; out["call2_prompt_n"] = b.get("prompt_n")
        for k in ("gpu_temp_max_c",):
            out[k] = max(rs[0].get(k) or 0, b.get(k) or 0)
    out["n_calls"] = len(rs)
    return out


def run_one(s, cond, out_path):
    c = BASE_CFG; secs = s["seconds_since_last_intervention"]
    turns = X.select_turns(s, c); ctx = X.user_prompt(s, c, secs, turns)
    kind = aid = None; ok = True; perr = None; msgs_all = []
    try:
        if cond == "R1_single":
            msgs = [{"role": "system", "content": SYS_R1}, {"role": "user", "content": ctx}]
            r = X.chat(msgs, 24, G_R1, True); msgs_all.append(msgs); rs = [r]
            j = json.loads(r["raw_output"]); kind, aid = j["kind"], int(j["agenda_id"])
        else:
            m1 = [{"role": "system", "content": SYS_R2}, {"role": "user", "content": ctx + "\n" + Q_KIND}]
            r1 = X.chat(m1, 16, G_KIND, True); msgs_all.append(m1); rs = [r1]
            kind = json.loads(r1["raw_output"])["kind"]
            if kind == "업무":
                m2 = [{"role": "system", "content": SYS_R2}, {"role": "user", "content": ctx + "\n" + Q_AID}]
                r2 = X.chat(m2, 16, G_AID, True); msgs_all.append(m2); rs.append(r2)
                aid = int(json.loads(r2["raw_output"])["agenda_id"])
    except Exception as e:
        ok = False; perr = repr(e)[:160]
    r = merge(rs)
    lab, said = to_label(kind, aid, s) if ok else (None, None)
    code_int = bool(lab == "OFF" and secs >= X.COOLDOWN_S) if ok else None
    rec = {"sample_id": s["sample_id"], "meeting_id": s["meeting_id"], "condition": cond, "prompt_version": "p1-reform-2026-10-27",
           "config": dict(c, Q=cond), "seconds_used": secs, "cache_prompt": True, "n_turns_sent": len(turns),
           "first_turn_sent": turns[0]["turn_id"], "messages": msgs_all, "pred_kind": kind, "pred_aid_raw": aid,
           "pred_label": lab, "pred_agenda_id": said, "intervene_model": None, "intervene_code_gate": code_int,
           "intervene_final": code_int, "parse_ok": ok, "parse_error": perr, **r}
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dev"); ap.add_argument("--conds", default="R1_single,R2_twostep")
    ap.add_argument("--tag", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--resume", type=int, default=1)
    a = ap.parse_args()
    samples = [json.loads(l) for l in open(f"{X.BASE}/data/qwen_input_{a.data}.jsonl", encoding="utf-8") if l.strip()]
    samples.sort(key=lambda s: (s["meeting_id"], s["sample_id"]))
    if a.limit:
        samples = samples[:a.limit]
    out_dir = f"{X.BASE}/results_v2"; os.makedirs(f"{out_dir}/raw", exist_ok=True)
    out_path = f"{out_dir}/raw/{a.tag}.jsonl"; done = set()
    if a.resume and os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l); done.add((r["sample_id"], r["condition"]))
            except Exception:
                pass
    srv = X.Server(f"{out_dir}/server_{a.tag}.log"); srv.start()
    print(json.dumps({"tag": a.tag, "load_s": srv.load_s, "backend": srv.backend, "n": len(samples), "resumed": len(done)}, ensure_ascii=False), flush=True)
    try:
        for cond in a.conds.split(","):  # condition-major: one system prompt at a time keeps the prefix cache warm
            for i, s in enumerate(samples, 1):
                if (s["sample_id"], cond) not in done:
                    run_one(s, cond, out_path)
                if i % 40 == 0:
                    print(time.strftime("%T"), cond, i, "/", len(samples), flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
