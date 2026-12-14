#!/usr/bin/env python3
"""Q6: replay full meetings turn by turn (closed loop). Board side, blind: reads only meeting_full_*.json (no keys).
At each turn with classifier_output==1, Qwen gets the chosen-format prompt built from turns up to now (no future turns),
the SYSTEM's current agenda (updated by Qwen's own AGENDA_SHIFT outputs) and the elapsed time since the replay's own last
intervention. Gate = code (OFF and elapsed >= 120 s). Scoring against *_key.csv happens on the PC (score_q6.py).
Usage: q6_replay.py --conds conds.json --meetings M01,M02,M07,M08 --tag x"""
import argparse, importlib.util, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("exp2", f"{HERE}/qwen_format_exp2.py")
X = importlib.util.module_from_spec(spec); sys.argv_backup = sys.argv; spec.loader.exec_module(X)

ap = argparse.ArgumentParser(); ap.add_argument("--conds", required=True); ap.add_argument("--meetings", default="M01,M02,M07,M08")
ap.add_argument("--tag", default="q6"); a = ap.parse_args()
conds = json.load(open(a.conds))
out_dir = f"{X.BASE}/results_v2"; os.makedirs(f"{out_dir}/raw", exist_ok=True); out = f"{out_dir}/raw/{a.tag}.jsonl"
srv = X.Server(f"{out_dir}/server_{a.tag}.log"); srv.start()
print(json.dumps({"load_s": srv.load_s, "backend": srv.backend}), flush=True)
try:
    for name, c in conds.items():
        for mid in a.meetings.split(","):
            m = json.load(open(f"{X.BASE}/data/meeting_full_{mid}.json", encoding="utf-8"))
            cur = m["initial_agenda_id"]; last_int = None
            for i, t in enumerate(m["turns"]):
                rec = {"meeting_id": mid, "condition": name, "turn_id": t["turn_id"], "end_sec": t["end_sec"], "classifier_output": t["classifier_output"],
                       "agenda_before": cur, "called": False, "intervened": False}
                if t["classifier_output"] == 1:
                    now = t["end_sec"]
                    elapsed = int(now - last_int) if last_int is not None else int(now)  # no intervention yet: time since meeting start
                    s = {"sample_id": f"{mid}_t{t['turn_id']}", "meeting_id": mid, "agenda_list": m["agenda_list"], "current_agenda_id": cur,
                         "trigger_time_sec": now, "seconds_since_last_intervention": elapsed, "turns": m["turns"][:i + 1]}
                    turns = X.select_turns(s, c)
                    msgs = [{"role": "system", "content": X.system_prompt(c)}, {"role": "user", "content": X.user_prompt(s, c, elapsed, turns)}]
                    r = X.chat(msgs, X.MAXTOK[c["O"]], X.grammar(c), True)
                    lab, aid, _, ok, perr = X.parse(c, r["raw_output"]) if not r["error"] else (None, None, None, False, "request error")
                    rec.update({"called": True, "elapsed_used": elapsed, "n_turns_sent": len(turns), "pred_label": lab, "pred_agenda_id": aid,
                                "parse_ok": ok, "messages": msgs, **r})
                    valid_ids = {x["agenda_id"] for x in m["agenda_list"]}
                    if ok and lab == "SHIFT" and aid in valid_ids and aid != cur:
                        cur = aid
                    elif ok and lab == "OFF" and elapsed >= X.COOLDOWN_S:
                        rec["intervened"] = True; last_int = now
                rec["agenda_after"] = cur
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(time.strftime("%T"), "done", name, mid, flush=True)
finally:
    srv.stop()
