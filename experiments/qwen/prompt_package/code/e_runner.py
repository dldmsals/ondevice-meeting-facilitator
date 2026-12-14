#!/usr/bin/env python3
"""E-series runner for the 240-case blind dataset (board side, BLIND: no answer keys here).

Prompts/payloads/parsing are imported UNCHANGED from the package runner (pkg/run_qwen_tests.py: build_user, build_system,
make_payload, do_request, parse_prediction). Only data loading is adapted:
  turns[:-1] -> history, turns[-1] -> current_turn, agenda_list[].agenda_id -> id,
  seconds_since_last_intervention -> elapsed_sec, cooldown_sec = unified value (default 120),
  now_iso / last_intervention_at (time style 'raw') derived from trigger_time_sec and elapsed_sec.
N windows = number of PAST turns (current turn always added separately), as in the package.
No gold field is ever placed in a case. Scoring happens on the PC (e_score.py).

Modes:
  cases  : --data dev|test --configs cfg.json [--ids ids.txt] [--repeats k] --tag x
  replay : --meetings M01,M02 --configs cfg.json --tag x   (closed loop over meeting_full_*.json; Qwen called when
           classifier_output==1, current agenda updated from Qwen AGENDA_SHIFT; history = all past turns)
llama-server: the existing binary/model, started here on port 8096 with the same args as before (-ngl 99 -c 4096)."""
import argparse, importlib.util, json, os, random, sys, time
from datetime import datetime, timedelta

HOME = os.path.expanduser("~"); E = f"{HOME}/rubik-model-collision-followup/qwen_eseries"
sys.path.insert(0, f"{E}/pkg")
import run_qwen_tests as R  # noqa: E402  (package runner, unmodified)

spec = importlib.util.spec_from_file_location("exp2", f"{HOME}/rubik-model-collision-followup/qwen_format/code/qwen_format_exp2.py")
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)  # Server + Sampler only
DATA = f"{HOME}/rubik-model-collision-followup/qwen_format/data"
ENDPOINT = f"http://127.0.0.1:{X.PORT}/v1/chat/completions"
BASE_TIME = datetime(2026, 10, 20, 14, 0, 0)


def adapt(s, cooldown, turns=None):
    T = turns if turns is not None else s["turns"]
    now = BASE_TIME + timedelta(seconds=float(s["trigger_time_sec"]))
    el = s["seconds_since_last_intervention"]
    return {"id": s["sample_id"],
            "agenda_list": [{"id": a["agenda_id"], "title": a["title"], "description": a.get("description", "")} for a in s["agenda_list"]],
            "current_agenda_id": s["current_agenda_id"],
            "history": [{"speaker": t["speaker"], "text": t["text"]} for t in T[:-1]],
            "current_turn": {"speaker": T[-1]["speaker"], "text": T[-1]["text"]},
            "elapsed_sec": el, "cooldown_sec": cooldown,
            "now_iso": now.isoformat(timespec="seconds"),
            "last_intervention_at": None if el is None else (now - timedelta(seconds=el)).isoformat(timespec="seconds")}


def call(case, cfg):
    pay, n = R.make_payload(case, cfg["format"], cfg["agenda_style"], cfg["window"], cfg["time_style"], cfg["mode"], cfg["task"],
                            cfg["response_style"], "")
    t0 = time.monotonic()
    raw, wall, err = R.do_request(ENDPOINT, pay, 120)
    t1 = time.monotonic()
    try:
        obj, jok, sok, perr = R.parse_prediction(raw, cfg["mode"], cfg["task"])
    except Exception as ex:  # package parser raises on non-object JSON (e.g. "null"); count as invalid (E7 exception recovery)
        obj, jok, sok, perr = None, False, False, f"parser_exception: {type(ex).__name__}: {ex}"
    tm = (raw or {}).get("timings") or {}
    content = None
    try:
        content = raw["choices"][0]["message"]["content"]
    except Exception:
        pass
    rec = {"config": cfg["name"], "params": cfg, "history_turns": n, "payload": pay, "raw_content": content, "obj": obj,
           "pred_type": obj.get("type") if isinstance(obj, dict) else None,
           "pred_agenda_id": obj.get("agenda_id") if isinstance(obj, dict) else None,
           "pred_intervene": obj.get("intervene") if isinstance(obj, dict) and cfg["task"] == "combined" else None,
           "valid_json": jok, "schema_valid": sok, "error": err or perr,
           "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "prompt_ms": tm.get("prompt_ms"),
           "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"), "wall_ms": round(wall, 1),
           "finish_reason": ((raw or {}).get("choices") or [{}])[0].get("finish_reason")}
    rec.update(X.SAMPLER.window(t0, t1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cases", "replay"]); ap.add_argument("--data", default="dev"); ap.add_argument("--configs", required=True)
    ap.add_argument("--ids", default=None); ap.add_argument("--repeats", type=int, default=1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--meetings", default="M01,M02"); ap.add_argument("--cooldown", type=int, default=120); ap.add_argument("--tag", required=True)
    ap.add_argument("--elapsed-values", default=None, help="E6 boundary: comma list, e.g. 0,119,120,121,never")
    a = ap.parse_args()
    cfgs = json.load(open(a.configs)); os.makedirs(f"{E}/results/raw", exist_ok=True)
    out = f"{E}/results/raw/{a.tag}.jsonl"
    done = set()
    if os.path.exists(out):  # resume: keep valid lines, skip done keys
        good = []
        for l in open(out, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l); good.append(l if l.endswith("\n") else l + "\n"); done.add(r["key"])
            except Exception:
                pass
        os.replace(out, out + f".bak_{time.strftime('%Y%m%d_%H%M%S')}"); open(out, "w", encoding="utf-8").writelines(good)
    srv = X.Server(f"{E}/results/server_{a.tag}.log"); srv.start()
    print(json.dumps({"tag": a.tag, "load_s": srv.load_s, "backend": srv.backend, "resumed": len(done)}, ensure_ascii=False), flush=True)
    try:
        if a.mode == "cases":
            S = [json.loads(l) for l in open(f"{DATA}/qwen_input_{a.data}.jsonl", encoding="utf-8") if l.strip()]
            if a.ids:
                keep = [x.strip() for x in open(a.ids) if x.strip()]; S = [s for s in S if s["sample_id"] in keep]
            if a.elapsed_values:  # E6 boundary check: same case re-asked with each elapsed value ("never" -> None)
                vals = [None if v == "never" else int(v) for v in a.elapsed_values.split(",")]
                S = [dict(s, sample_id=f"{s['sample_id']}@{'never' if v is None else v}", seconds_since_last_intervention=v)
                     for s in S for v in vals]
            tasks = [(s, c, rep) for s in S for c in cfgs for rep in range(a.repeats)]
            random.Random(a.seed).shuffle(tasks)  # package rule: mixed order, paired cases
            for k, (s, c, rep) in enumerate(tasks, 1):
                key = f"{s['sample_id']}|{c['name']}|{rep}"
                if key in done:
                    continue
                rec = {"key": key, "sample_id": s["sample_id"], "meeting_id": s["meeting_id"], "rep": rep, "order": k,
                       "elapsed_sec": s["seconds_since_last_intervention"], "cooldown_sec": a.cooldown,
                       **call(adapt(s, a.cooldown), c)}
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if k % 50 == 0:
                    print(time.strftime("%T"), k, "/", len(tasks), flush=True)
        else:
            for c in cfgs:
                for mid in a.meetings.split(","):
                    m = json.load(open(f"{DATA}/meeting_full_{mid}.json", encoding="utf-8"))
                    cur = m["initial_agenda_id"]; last = None; ids = {x["agenda_id"] for x in m["agenda_list"]}
                    for i, t in enumerate(m["turns"]):
                        key = f"{mid}|{t['turn_id']}|{c['name']}"
                        rec = {"key": key, "meeting_id": mid, "turn_id": t["turn_id"], "end_sec": t["end_sec"], "classifier_output": t["classifier_output"],
                               "config": c["name"], "agenda_before": cur, "called": False}
                        if t["classifier_output"] == 1:
                            el = None if last is None else int(t["end_sec"] - last)
                            s = {"sample_id": key, "agenda_list": m["agenda_list"], "current_agenda_id": cur, "trigger_time_sec": t["end_sec"],
                                 "seconds_since_last_intervention": el}
                            r = call(adapt(s, a.cooldown, m["turns"][:i + 1]), c); rec.update(r); rec["called"] = True
                            if r["pred_type"] == "AGENDA_SHIFT" and type(r["pred_agenda_id"]) is int and r["pred_agenda_id"] in ids and r["pred_agenda_id"] != cur:
                                cur = r["pred_agenda_id"]
                            # interventions are NOT decided here: the gate policies (G1/G2/G3) are applied on the PC to this
                            # predicted type sequence. For the closed loop, elapsed is kept from a G1(cooldown-only) shadow gate.
                            if r["pred_type"] == "OFF_AGENDA" and (last is None or t["end_sec"] - last >= a.cooldown):
                                last = t["end_sec"]
                        rec["agenda_after"] = cur
                        with open(out, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(time.strftime("%T"), "done", c["name"], mid, flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
