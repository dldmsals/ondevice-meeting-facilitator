#!/usr/bin/env python3
"""Unlabeled topic-understanding / streaming / performance experiments with the EXISTING Qwen setup
(llama.cpp llama-server, ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf, -ngl 99 -c 4096, OpenCL GPU).
No accuracy / F1 is computed: there are no ground-truth labels. Raw prompts and outputs are stored.

Usage: unlabeled_exp.py <e1|e2|e3|e4|e5|e6cold|e6len|e6conc> [options]
Outputs: ~/rubik-model-collision-followup/results/unlabeled_experiments/{E*.csv, raw/*.jsonl, server logs}"""
import argparse, csv, glob, http.client, json, os, signal, statistics, subprocess, sys, threading, time

HOME = os.path.expanduser("~")
BASE = f"{HOME}/rubik-model-collision-followup"
OUT = f"{BASE}/results/unlabeled_experiments"
RAW = f"{OUT}/raw"
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA = f"{HOME}/dev/llm/llama.cpp/build/bin/llama-server"
MODEL = f"{HOME}/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"
PORT = 8095
mono = time.monotonic
os.makedirs(RAW, exist_ok=True)

SCRIPT = json.load(open(f"{HERE}/meeting_script.json", encoding="utf-8"))
TURNS = {t["id"]: t for t in SCRIPT["turns"]}
AGENDA = SCRIPT["agenda"]


def turn_text(t):
    return f"{t['spk']}: " + " ".join(t["sentences"])


def turns_block(ids):
    return "\n".join(turn_text(TURNS[i]) for i in ids)


# ------------------------------------------------------------------------------------------- monitoring
class Sampler(threading.Thread):
    """0.25 s samples: MemAvailable, llama-server RSS/PSS, GPU busy %, total CPU %."""

    def __init__(self):
        super().__init__(daemon=True)
        self.pid = None; self.samples = []; self.stop = False; self._cpu0 = self._cpu()

    @staticmethod
    def _cpu():
        v = list(map(int, open("/proc/stat").readline().split()[1:]))
        return sum(v), v[3] + v[4]

    def run(self):
        while not self.stop:
            t = mono()
            try:
                ma = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) // 1024
            except Exception:
                ma = None
            rss = pss = None
            if self.pid:
                try:
                    for l in open(f"/proc/{self.pid}/smaps_rollup"):
                        if l.startswith("Rss:"):
                            rss = int(l.split()[1]) // 1024
                        elif l.startswith("Pss:"):
                            pss = int(l.split()[1]) // 1024
                except OSError:
                    pass
            try:
                gb = int(open("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage").read().split()[0])
            except Exception:
                gb = None
            c1 = self._cpu(); dt, di = c1[0] - self._cpu0[0], c1[1] - self._cpu0[1]; self._cpu0 = c1
            cpu = round(100 * (1 - di / dt), 1) if dt else None
            self.samples.append((t, ma, rss, pss, gb, cpu))
            time.sleep(0.25)

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1] or self.samples[-1:]
        f = lambda i, fn: fn([x[i] for x in s if x[i] is not None]) if any(x[i] is not None for x in s) else None
        return {"mem_available_min_mb": f(1, min), "llama_rss_max_mb": f(2, max), "llama_pss_max_mb": f(3, max),
                "gpu_busy_avg": f(4, lambda v: round(sum(v) / len(v), 1)), "cpu_total_avg": f(5, lambda v: round(sum(v) / len(v), 1))}


SAMPLER = Sampler(); SAMPLER.start()


# ------------------------------------------------------------------------------------------- server
class Server:
    def __init__(self, tag):
        self.tag = tag; self.p = None

    def start(self):
        log = open(f"{OUT}/server_{self.tag}.log", "a")
        t0 = mono()
        self.p = subprocess.Popen([LLAMA, "-m", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-c", "4096"],
                                  stdout=log, stderr=subprocess.STDOUT)
        SAMPLER.pid = self.p.pid
        while True:
            try:
                c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1); c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            if self.p.poll() is not None:
                raise RuntimeError("llama-server exited during load")
            time.sleep(0.05)
        self.load_s = mono() - t0
        txt = open(f"{OUT}/server_{self.tag}.log", errors="replace").read()
        self.backend = [l.strip() for l in txt.splitlines() if "using device" in l or "offloaded" in l][-2:]
        return self.load_s

    def stop(self):
        if self.p:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
        SAMPLER.pid = None


def tokenize(text):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
    c.request("POST", "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    return len(json.loads(c.getresponse().read())["tokens"])


def chat(messages, max_tokens=80, temperature=0.0, seed=None, schema=None, grammar=None, ignore_eos=False, cache_prompt=False):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True, "cache_prompt": cache_prompt}
    if seed is not None:
        body["seed"] = seed
    if schema:
        body["response_format"] = {"type": "json_object", "schema": schema}
    if grammar:
        body["grammar"] = grammar
    if ignore_eos:
        body["ignore_eos"] = True
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    t0 = mono(); ttft = None; text = ""; tm = None; err = None
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            err = f"HTTP {r.status}: {r.read()[:300].decode(errors='replace')}"
        else:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                tm = j.get("timings") or tm
                for ch in j.get("choices", []):
                    cc = (ch.get("delta") or {}).get("content")
                    if cc:
                        ttft = ttft if ttft is not None else mono() - t0
                        text += cc
    except Exception as e:
        err = repr(e)[:300]
    t1 = mono()
    res = {"ttft_ms": round(ttft * 1000, 1) if ttft else None, "total_ms": round((t1 - t0) * 1000, 1), "text": text, "error": err,
           "prompt_n": tm and tm.get("prompt_n"), "prompt_ms": tm and round(tm.get("prompt_ms", 0), 1),
           "predicted_n": tm and tm.get("predicted_n"), "tps": tm and round(tm.get("predicted_per_second", 0), 2),
           "request": body}
    res.update(SAMPLER.window(t0, t1))
    try:
        res["json"] = json.loads(text)
    except ValueError:
        res["json"] = None
    return res


def save_raw(exp, rec):
    with open(f"{RAW}/{exp}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(name, rows, fields):
    with open(f"{OUT}/{name}", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q / 100; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


# ------------------------------------------------------------------------------------------- prompts
SYS_EXTRACT = ("너는 회의 분석 도우미다. 주어진 회의 대화의 주제를 세 단계로 추출한다. "
               "대주제: 회의 전체를 아우르는 범주. 중간주제: 이 대화 구간에서 논의하는 영역. 소주제: 구간에서 다루는 구체적인 안건. "
               "각 항목은 짧은 명사구로 쓰고 JSON으로만 답하라.")
# Compact GBNF grammars (no whitespace between JSON tokens) used instead of JSON-schema mode, which let the
# model spend output tokens on indentation/newlines (smoke test: 62 tokens, 16.4 s for one extraction).
G3 = ('root ::= "{\\"대주제\\":\\"" s "\\",\\"중간주제\\":\\"" s "\\",\\"소주제\\":\\"" s "\\"}"\n'
      's ::= [^"\\\\\\n]+')
G_STREAM = ('root ::= "{\\"현재주제\\":\\"" s "\\",\\"변화\\":\\"" ("유지" | "변경") "\\"}"\n'
            's ::= [^"\\\\\\n]+')
SCHEMA3 = {"type": "object", "properties": {"대주제": {"type": "string"}, "중간주제": {"type": "string"}, "소주제": {"type": "string"}},
           "required": ["대주제", "중간주제", "소주제"], "additionalProperties": False}
# NOTE: the compact grammars G3/G_STREAM above were tried and rejected: with Korean literal keys the model produced
# degenerate values (", "). JSON-schema mode (whitespace allowed) is used for all experiments.
SYS_FOCUS = ("너는 회의 분석 도우미다. 회의 안건과 대화를 보고, [현재 발언]이 다루는 주제를 세 단계로 추출한다. "
             "대주제: 회의 전체 범주. 중간주제: 현재 발언이 속한 논의 영역. 소주제: 현재 발언이 다루는 구체적인 안건. "
             "각 항목은 짧은 명사구로 쓰고 JSON으로만 답하라.")
SYS_STREAM = ("너는 실시간 회의 주제 추적기다. 발언이 하나씩 들어온다. 최근 대화와 직전 판단 주제를 보고 "
              "지금 이 순간 회의의 현재 주제를 짧은 명사구로 쓰고, 직전 판단 주제와 비교해 주제가 바뀌었으면 '변경', 아니면 '유지'라고 답하라. "
              "JSON으로만 답하라.")
SCHEMA_STREAM = {"type": "object", "properties": {"현재주제": {"type": "string"}, "변화": {"type": "string", "enum": ["유지", "변경"]}},
                 "required": ["현재주제", "변화"], "additionalProperties": False}


def focus_messages(context_ids, current_text):
    u = f"[회의 안건]\n{AGENDA}\n\n"
    if context_ids:
        u += f"[이전 대화]\n{turns_block(context_ids)}\n\n"
    u += f"[현재 발언]\n{current_text}\n\n[현재 발언]의 주제를 세 단계로 추출하라."
    return [{"role": "system", "content": SYS_FOCUS}, {"role": "user", "content": u}]


def j3(r):
    j = r.get("json") or {}
    return j.get("대주제"), j.get("중간주제"), j.get("소주제")


# ------------------------------------------------------------------------------------------- experiments
E1_SEGMENTS = [("SEG1_장비", range(1, 9)), ("SEG2_ASR", range(9, 17)), ("SEG3_잡담", range(17, 20)), ("SEG4_데이터셋", range(24, 31)),
               ("SEG5_데이터셋일정", range(31, 39)), ("SEG6_모델", range(42, 48)), ("FULL_전체회의", range(1, 52))]


def e1(reps):
    rows = []
    for sid, rng in E1_SEGMENTS:
        msgs = [{"role": "system", "content": SYS_EXTRACT}, {"role": "user", "content": f"[회의 대화]\n{turns_block(list(rng))}\n\n위 대화의 주제를 추출하라."}]
        for k in range(reps):
            r = chat(msgs, max_tokens=80, temperature=0.0, seed=42, schema=SCHEMA3)
            save_raw("E1", {"segment": sid, "turns": [rng.start, rng.stop - 1], "rep": k, **r})
            a, b, c = j3(r)
            rows.append({"segment": sid, "turns": f"{rng.start}-{rng.stop - 1}", "rep": k, "prompt_tokens": r["prompt_n"], "output_tokens": r["predicted_n"],
                         "대주제": a, "중간주제": b, "소주제": c, "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "json_ok": r["json"] is not None,
                         "llama_rss_max_mb": r["llama_rss_max_mb"], "error": r["error"]})
            print(sid, k, r["prompt_n"], r["total_ms"], r["text"], flush=True)
    write_csv("E1_topic_granularity.csv", rows, list(rows[0]))


E2_TARGETS = [6, 13, 30, 10]          # 6/13/30: ambiguous without context; 10: self-contained (control)


def e2(reps):
    rows = []
    for tid in E2_TARGETS:
        base = None
        for cond, n in (("C0", 0), ("C3", 3), ("C5", 5), ("C10", 10)):
            ctx = [i for i in range(max(1, tid - n), tid)]
            msgs = focus_messages(ctx, turn_text(TURNS[tid]))
            outs = []
            for k in range(reps):
                r = chat(msgs, max_tokens=80, temperature=0.0, seed=42, schema=SCHEMA3)
                save_raw("E2", {"target_turn": tid, "condition": cond, "context_turns": ctx, "rep": k, **r})
                outs.append(r)
                print(tid, cond, k, r["prompt_n"], r["total_ms"], r["text"], flush=True)
            r0 = outs[0]; a, b, c = j3(r0)
            if cond == "C0":
                base = (a, b, c)
            rows.append({"target_turn": tid, "current_utterance": turn_text(TURNS[tid]), "condition": cond, "context_turns": len(ctx), "reps": reps,
                         "prompt_tokens": r0["prompt_n"], "대주제": a, "중간주제": b, "소주제": c,
                         "same_as_C0_소주제": (c == base[2]) if base else None, "same_as_C0_all": ((a, b, c) == base) if base else None,
                         "ttft_ms_mean": round(statistics.mean(o["ttft_ms"] for o in outs if o["ttft_ms"]), 1),
                         "total_ms_mean": round(statistics.mean(o["total_ms"] for o in outs), 1),
                         "total_ms_p95": pct([o["total_ms"] for o in outs], 95),
                         "llama_rss_max_mb": max(o["llama_rss_max_mb"] or 0 for o in outs), "mem_available_min_mb": min(o["mem_available_min_mb"] or 1e9 for o in outs),
                         "outputs_identical_across_reps": len({o["text"] for o in outs}) == 1})
    write_csv("E2_context_length.csv", rows, list(rows[0]))


E4_POINTS = [10, 21, 29, 44]


def e4(reps):
    rows = []
    for tid in E4_POINTS:
        t = TURNS[tid]
        units = {"U1_문장": ([], f"{t['spk']}: {t['sentences'][-1]}"),
                 "U2_발화턴": ([], turn_text(t)),
                 "U3_3턴묶음": ([tid - 2, tid - 1], turn_text(t))}
        prev = None
        for unit, (ctx, cur) in units.items():
            msgs = focus_messages(ctx, cur)
            outs = []
            for k in range(reps):
                r = chat(msgs, max_tokens=80, temperature=0.0, seed=42, schema=SCHEMA3)
                save_raw("E4", {"eval_turn": tid, "unit": unit, "rep": k, **r}); outs.append(r)
                print(tid, unit, k, r["prompt_n"], r["total_ms"], r["text"], flush=True)
            r0 = outs[0]; a, b, c = j3(r0)
            rows.append({"eval_turn": tid, "unit": unit, "input_text": (turns_block(ctx) + "\n" if ctx else "") + cur, "prompt_tokens": r0["prompt_n"],
                         "대주제": a, "중간주제": b, "소주제": c, "diff_vs_previous_unit": None if prev is None else (c != prev[2]),
                         "total_ms_mean": round(statistics.mean(o["total_ms"] for o in outs), 1), "total_ms_p95": pct([o["total_ms"] for o in outs], 95),
                         "ttft_ms_mean": round(statistics.mean(o["ttft_ms"] for o in outs if o["ttft_ms"]), 1), "reps": reps})
            prev = (a, b, c)
    write_csv("E4_input_unit.csv", rows, list(rows[0]))


def e3(window):
    rows = []; prev_topic = "(없음)"; ids = sorted(TURNS)
    for i in ids:
        ctx = [j for j in ids if i - window < j <= i]
        u = (f"[회의 안건]\n{AGENDA}\n\n[직전 판단 주제]\n{prev_topic}\n\n[최근 대화]\n{turns_block(ctx[:-1]) or '(없음)'}\n\n"
             f"[방금 들어온 발언]\n{turn_text(TURNS[i])}\n\n현재 주제와 변화 여부를 답하라.")
        msgs = [{"role": "system", "content": SYS_STREAM}, {"role": "user", "content": u}]
        r = chat(msgs, max_tokens=48, temperature=0.0, seed=42, schema=SCHEMA_STREAM)
        j = r["json"] or {}
        topic = j.get("현재주제"); flag = j.get("변화")
        save_raw("E3_window", {"turn": i, "window": window, **r})
        rows.append({"mode": f"window{window}", "turn": i, "section_by_script_author": TURNS[i]["section"], "utterance": turn_text(TURNS[i]),
                     "model_current_topic": topic, "model_change_flag": flag, "text_changed_vs_prev_output": topic != prev_topic,
                     "prompt_tokens": r["prompt_n"], "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "llama_rss_max_mb": r["llama_rss_max_mb"],
                     "mem_available_min_mb": r["mem_available_min_mb"], "error": r["error"]})
        print(i, r["prompt_n"], r["total_ms"], r["text"], flush=True)
        prev_topic = topic or prev_topic
    # cumulative history (no window) at checkpoints: latency growth with full history
    for i in range(5, 52, 5):
        u = f"[회의 안건]\n{AGENDA}\n\n[지금까지의 전체 대화]\n{turns_block(range(1, i + 1))}\n\n현재 주제와 변화 여부를 답하라."
        msgs = [{"role": "system", "content": SYS_STREAM}, {"role": "user", "content": u}]
        r = chat(msgs, max_tokens=48, temperature=0.0, seed=42, schema=SCHEMA_STREAM)
        save_raw("E3_cumulative", {"turn": i, **r}); j = r["json"] or {}
        rows.append({"mode": "cumulative", "turn": i, "section_by_script_author": TURNS[i]["section"], "utterance": turn_text(TURNS[i]),
                     "model_current_topic": j.get("현재주제"), "model_change_flag": j.get("변화"), "prompt_tokens": r["prompt_n"],
                     "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "llama_rss_max_mb": r["llama_rss_max_mb"], "mem_available_min_mb": r["mem_available_min_mb"],
                     "error": r["error"]})
        print("cum", i, r["prompt_n"], r["total_ms"], r["text"], flush=True)
    # context window limit: history repeated beyond the 4096-token server context
    big = turns_block(range(1, 52))
    for mult in (2, 3):
        u = f"[회의 안건]\n{AGENDA}\n\n[지금까지의 전체 대화]\n" + "\n".join([big] * mult) + "\n\n현재 주제와 변화 여부를 답하라."
        r = chat([{"role": "system", "content": SYS_STREAM}, {"role": "user", "content": u}], max_tokens=48, temperature=0.0, seed=42, schema=SCHEMA_STREAM)
        save_raw("E3_overflow", {"history_copies": mult, "content_tokens": tokenize(u), **r})
        rows.append({"mode": f"overflow_x{mult}", "turn": 51, "prompt_tokens": r["prompt_n"], "content_tokens_measured": tokenize(u),
                     "model_current_topic": (r["json"] or {}).get("현재주제"), "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "error": r["error"]})
        print("overflow", mult, r["prompt_n"], r["total_ms"], r["error"], r["text"][:80], flush=True)
    fields = []
    for r_ in rows:
        for k in r_:
            if k not in fields:
                fields.append(k)
    write_csv("E3_streaming.csv", rows, fields)


def e5(reps):
    tests = [("T1_SEG2_ASR", [{"role": "system", "content": SYS_EXTRACT}, {"role": "user", "content": f"[회의 대화]\n{turns_block(range(9, 17))}\n\n위 대화의 주제를 추출하라."}]),
             ("T2_SEG5_데이터셋일정", [{"role": "system", "content": SYS_EXTRACT}, {"role": "user", "content": f"[회의 대화]\n{turns_block(range(31, 39))}\n\n위 대화의 주제를 추출하라."}]),
             ("T3_turn6_C3", focus_messages([3, 4, 5], turn_text(TURNS[6])))]
    settings = [("deterministic_temp0_seed42", 0.0, lambda k: 42), ("prior_repeat_temp0.7_seed=rep", 0.7, lambda k: k)]
    rows = []
    for tid, msgs in tests:
        for sname, temp, seedf in settings:
            outs = []
            for k in range(reps):
                r = chat(msgs, max_tokens=80, temperature=temp, seed=seedf(k), schema=SCHEMA3)
                save_raw("E5", {"test": tid, "setting": sname, "rep": k, "seed": seedf(k), **r}); outs.append(r)
                print(tid, sname, k, r["total_ms"], r["text"], flush=True)
            texts = [o["text"] for o in outs]
            mode = max(set(texts), key=texts.count)
            subs = [j3(o)[2] for o in outs]
            rows.append({"test": tid, "setting": sname, "temperature": temp, "reps": reps, "distinct_outputs": len(set(texts)),
                         "identical_to_mode_pct": round(100 * texts.count(mode) / len(texts), 1),
                         "distinct_소주제": len(set(subs)), "소주제_variants": " | ".join(sorted(set(s or "" for s in subs))),
                         "mode_output": mode, "total_ms_mean": round(statistics.mean(o["total_ms"] for o in outs), 1),
                         "total_ms_p95": pct([o["total_ms"] for o in outs], 95)})
    write_csv("E5_output_stability.csv", rows, list(rows[0]))


def perf_messages(target):
    """Build a chat request whose prompt is close to `target` tokens (measured afterwards via prompt_n)."""
    text = "\n".join(turn_text(TURNS[i]) for i in sorted(TURNS))
    text = (text + "\n") * 3
    lo, hi = 0, len(text)
    sys_ = "너는 회의 분석 도우미다. 대화를 요약하라."
    overhead = 30
    while lo < hi:                                   # binary search on character length
        mid = (lo + hi + 1) // 2
        if tokenize(text[:mid]) + overhead <= target:
            lo = mid
        else:
            hi = mid - 1
    return [{"role": "system", "content": sys_}, {"role": "user", "content": text[:lo]}]


def e6len(reps):
    rows = []
    for target in (128, 256, 512, 1024):
        msgs = perf_messages(target)
        outs = []
        for k in range(reps + 1):
            r = chat(msgs, max_tokens=32, temperature=0.0, seed=42, ignore_eos=True)
            save_raw("E6_len", {"target_tokens": target, "rep": k, "warmup": k == 0, **r})
            if k:
                outs.append(r)
            print(target, k, r["prompt_n"], r["predicted_n"], r["ttft_ms"], r["total_ms"], flush=True)
        rows.append({"target_tokens": target, "prompt_tokens_measured": outs[0]["prompt_n"], "output_tokens": outs[0]["predicted_n"], "reps": reps,
                     "ttft_p50_ms": pct([o["ttft_ms"] for o in outs], 50), "ttft_p95_ms": pct([o["ttft_ms"] for o in outs], 95),
                     "total_p50_ms": pct([o["total_ms"] for o in outs], 50), "total_p95_ms": pct([o["total_ms"] for o in outs], 95),
                     "prompt_ms_p50": pct([o["prompt_ms"] for o in outs], 50), "gen_tps_p50": pct([o["tps"] for o in outs], 50),
                     "llama_rss_max_mb": max(o["llama_rss_max_mb"] or 0 for o in outs), "llama_pss_max_mb": max(o["llama_pss_max_mb"] or 0 for o in outs),
                     "gpu_busy_avg": pct([o["gpu_busy_avg"] for o in outs], 50)})
    write_csv("E6_2_qwen_context_length.csv", rows, list(rows[0]))


def e6cold(cycles, warm):
    rows = []
    msgs = [{"role": "system", "content": SYS_EXTRACT}, {"role": "user", "content": f"[회의 대화]\n{turns_block(range(9, 17))}\n\n위 대화의 주제를 추출하라."}]
    for cyc in range(cycles):
        s = Server(f"e6cold_{cyc}"); load = s.start()
        for k in range(warm + 1):
            r = chat(msgs, max_tokens=32, temperature=0.0, seed=42, ignore_eos=True)
            save_raw("E6_cold", {"cycle": cyc, "request_index": k, "load_s": load, **r})
            rows.append({"cycle": cyc, "request_index": k, "kind": "cold_first" if k == 0 else "warm", "server_load_s": round(load, 2),
                         "prompt_tokens": r["prompt_n"], "output_tokens": r["predicted_n"], "ttft_ms": r["ttft_ms"], "prompt_ms": r["prompt_ms"],
                         "total_ms": r["total_ms"], "llama_rss_max_mb": r["llama_rss_max_mb"], "backend": " / ".join(s.backend)})
            print(cyc, k, load, r["ttft_ms"], r["total_ms"], flush=True)
        s.stop(); time.sleep(5)
    write_csv("E6_1_qwen_cold_warm.csv", rows, list(rows[0]))


def e6conc(cond, reps):
    """Qwen latency under background load; the background processes are started by the shell runner."""
    P = json.load(open(f"{BASE}/data/qwen_prompts_followup.json", encoding="utf-8"))
    msgs = [{"role": "system", "content": P["system"]}, {"role": "user", "content": P["user"]["short"]}]
    rows = []
    for k in range(reps + 1):
        r = chat(msgs, max_tokens=24, temperature=0.0, seed=42, grammar=P["grammar"])
        save_raw("E6_conc", {"condition": cond, "rep": k, "warmup": k == 0, **r})
        if k:
            rows.append(r)
        print(cond, k, r["ttft_ms"], r["total_ms"], r["text"], flush=True)
        time.sleep(1)
    out = {"condition": cond, "reps": reps, "prompt_tokens": rows[0]["prompt_n"], "output_tokens_p50": pct([o["predicted_n"] for o in rows], 50),
           "ttft_p50_ms": pct([o["ttft_ms"] for o in rows], 50), "total_p50_ms": pct([o["total_ms"] for o in rows], 50),
           "total_p95_ms": pct([o["total_ms"] for o in rows], 95), "cpu_total_avg_pct": pct([o["cpu_total_avg"] for o in rows], 50),
           "gpu_busy_avg_pct": pct([o["gpu_busy_avg"] for o in rows], 50), "mem_available_min_mb": min(o["mem_available_min_mb"] or 1e9 for o in rows),
           "llama_pss_max_mb": max(o["llama_pss_max_mb"] or 0 for o in rows)}
    path = f"{OUT}/E6_4_concurrency_rows.jsonl"
    with open(path, "a") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(json.dumps(out, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--cycles", type=int, default=3); ap.add_argument("--warm", type=int, default=5); ap.add_argument("--cond", default="D1")
    ap.add_argument("--no-server", action="store_true")
    a = ap.parse_args()
    if a.exp == "e6cold":
        return e6cold(a.cycles, a.warm)
    srv = None
    if not a.no_server:
        srv = Server(a.exp); srv.start()
        json.dump({"exp": a.exp, "argv": sys.argv, "load_s": srv.load_s, "backend": srv.backend, "model": MODEL, "server_args": "-ngl 99 -c 4096",
                   "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(f"{OUT}/run_{a.exp}{'_' + a.cond if a.exp == 'e6conc' else ''}.json", "w"), ensure_ascii=False, indent=1)
    try:
        {"e1": lambda: e1(a.reps), "e2": lambda: e2(a.reps), "e3": lambda: e3(a.window), "e4": lambda: e4(a.reps),
         "e5": lambda: e5(a.reps), "e6len": lambda: e6len(a.reps), "e6conc": lambda: e6conc(a.cond, a.reps)}[a.exp]()
    finally:
        if srv:
            srv.stop()
        SAMPLER.stop = True


if __name__ == "__main__":
    main()
