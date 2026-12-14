#!/usr/bin/env python3
"""Qwen drift-type judgment: input/output format + context-window experiment on the v2 blind data (dev 160 / test 80).

BLIND PROTOCOL: reads only the blind input files (no labels). Answer keys never reach the board; scoring is done on the PC
(score2.py) after inference. Prompt texts are identical to v1 (qwen_format_exp.py, fixed before any scoring).

Stages (run one at a time; later stages take the dev-selected settings via --base):
  q1   : output format x label set x gate location            (base input: E1/A1/B1/C1/T1/N6)
  q2   : input representation, one factor at a time from --base
  q3   : fixed N and dynamic windows (token budget, classifier run + k under S0/S1/S2, time 60/120 s)
  q5   : latency: cache off / cache on / cache on + Whisper/KoELECTRA load (runner script starts the load)
  final: the chosen config(s) given via --conds on the test set
Usage: qwen_format_exp2.py <stage> --data dev|test [--base '{json}'] [--conds file.json] [--cache 0|1] [--tag x]
Existing setup, unchanged: llama-server, qwen2.5-1.5b-instruct-q4_0.gguf, -ngl 99 -c 4096."""
import argparse, hashlib, http.client, json, os, random, re, subprocess, threading, time

HOME = os.path.expanduser("~")
BASE = f"{HOME}/rubik-model-collision-followup/qwen_format"
LLAMA = f"{HOME}/dev/llm/llama.cpp/build/bin/llama-server"
MODEL = os.environ.get("QWEN_MODEL", f"{HOME}/qwen/qwen2.5-1.5b-instruct-q4_0.gguf")  # override only for LoRA eval; default = existing model
PORT = 8096
COOLDOWN_S = 120
PROMPT_VERSION = "v1-2026-10-20"  # prompt texts unchanged from v1
mono = time.monotonic


def _read(p):
    try:
        return int(open(p).read().split()[0])
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.pid = None; self.samples = []

    def run(self):
        while True:
            t = mono()
            try:
                ma = int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) // 1024
            except Exception:
                ma = None
            rss = None
            if self.pid:
                try:
                    rss = [int(l.split()[1]) // 1024 for l in open(f"/proc/{self.pid}/smaps_rollup") if l.startswith("Rss:")][0]
                except Exception:
                    pass
            clk = _read("/sys/class/kgsl/kgsl-3d0/gpuclk"); tmp = _read("/sys/class/thermal/thermal_zone25/temp")
            self.samples.append((t, ma, rss, _read("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage"), clk and clk // 1_000_000,
                                 tmp and tmp / 1000))
            if len(self.samples) > 200000:
                self.samples = self.samples[-100000:]
            time.sleep(0.25)

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1] or self.samples[-1:]
        f = lambda i, fn: fn([x[i] for x in s if x[i] is not None]) if any(x[i] is not None for x in s) else None
        avg = lambda v: round(sum(v) / len(v), 1)
        return {"mem_available_min_mb": f(1, min), "llama_rss_max_mb": f(2, max), "gpu_busy_avg": f(3, avg),
                "gpu_clk_mhz_avg": f(4, avg), "gpu_temp_max_c": f(5, max)}


SAMPLER = Sampler(); SAMPLER.start()


class Server:
    def __init__(self, log):
        self.log = log; self.p = None

    def start(self):
        t0 = mono()
        self.p = subprocess.Popen([LLAMA, "-m", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-c", "4096"],
                                  stdout=open(self.log, "a"), stderr=subprocess.STDOUT)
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
        self.load_s = round(mono() - t0, 2)
        txt = open(self.log, errors="replace").read()
        self.backend = [l.strip() for l in txt.splitlines() if "using device" in l or "offloaded" in l][-2:]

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


def chat(messages, max_tokens, grammar, cache_prompt):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "stream": True,
            "cache_prompt": cache_prompt, "grammar": grammar}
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
                if "error" in j:
                    err = json.dumps(j["error"], ensure_ascii=False)[:300]
                tm = j.get("timings") or tm
                for ch in j.get("choices", []):
                    cc = (ch.get("delta") or {}).get("content")
                    if cc:
                        ttft = ttft if ttft is not None else mono() - t0
                        text += cc
    except Exception as e:
        err = repr(e)[:300]
    t1 = mono()
    res = {"ttft_ms": round(ttft * 1000, 1) if ttft else None, "total_ms": round((t1 - t0) * 1000, 1), "raw_output": text,
           "error": err, "prompt_n": tm and tm.get("prompt_n"), "prompt_ms": tm and round(tm.get("prompt_ms", 0), 1),
           "predicted_n": tm and tm.get("predicted_n"), "cache_n": tm and tm.get("cache_n")}
    res.update(SAMPLER.window(t0, t1))
    return res


# ------------------------------------------------------------------------------------------- prompt pieces (v1, unchanged)
INTRO = ("너는 회의 진행 보조 AI다. 이탈 분류기가 \"최근 대화가 현재 안건에서 벗어났다\"고 판단해서 너를 호출했다. "
         "최근 대화의 마지막 발언까지 읽고, 지금 대화가 어떤 상태인지 하나만 골라라.")
DEF = {"AGENDA_SHIFT": "AGENDA_SHIFT: 대화가 회의 안건 목록에 있는 다른 안건으로 넘어갔다. 정상 진행이다.",
       "OFF_AGENDA": "OFF_AGENDA: 대화가 목록에 없는 업무나 주제로 벗어났다.",
       "SOCIAL": "SOCIAL: 인사, 농담, 식사, 날씨, 취미, 축하처럼 친목과 관계를 위한 대화다.",
       "CURRENT": "CURRENT: 대화가 실제로는 여전히 현재 안건을 논의하고 있다. 분류기가 잘못 판단한 경우다."}
RULE = "판단 근거는 최근 대화 중 마지막 발언들에 둔다. 확실하지 않으면 OFF_AGENDA가 아닌 다른 것을 고른다. 불필요한 개입을 줄이기 위해서다."
GATE = f"intervene은 type이 OFF_AGENDA이고 직전 개입 후 경과가 {COOLDOWN_S}초 이상일 때만 true, 그 외에는 false다."
CODES = {"AGENDA_SHIFT": "AGENDA_SHIFT는 S와 넘어간 안건 번호(예: S3)", "OFF_AGENDA": "OFF_AGENDA는 O", "SOCIAL": "SOCIAL은 C",
         "CURRENT": "CURRENT는 N"}
FEWSHOT = ("예시 (형식 참고용, 실제 회의와 무관)\n"
           "안건: 1. 장소 예약 2. 회비 3. 교통편 / 현재 안건: 1\n"
           "- 대화: 펜션은 두 군데 알아봤어요. / 버스는 몇 시에 출발해요? / 학교 앞에서 9시 출발 전세버스를 알아볼게요. → S3\n"
           "- 대화: 숙소 사진 괜찮네요. / 그런데 다음 주 중간고사 범위 나왔어요? / 3장까지래요, 과제도 금요일까지고요. → O\n"
           "- 대화: 예약금은 내일 보낼게요. / 어제 드라마 마지막 회 보셨어요? / 완전 반전이었죠. → C\n"
           "- 대화: 펜션에 바비큐 시설 있대요. / 주차는 몇 대 가능해요? / 세 대까지 된대요. → N")
MAXTOK = {"O1": 40, "O2": 32, "O3": 4, "O4": 80}


def system_prompt(c):
    if c.get("SYS"):  # full system prompt from code/prompts/<SYS>.txt (user prompt, grammar, window unchanged)
        return open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", c["SYS"] + ".txt"), encoding="utf-8").read().strip()
    labels = ["AGENDA_SHIFT", "OFF_AGENDA", "SOCIAL"] + (["CURRENT"] if c["L"] == 4 else [])
    codes = ", ".join(CODES[l] for l in labels) + "."
    parts = [INTRO, "\n".join("- " + DEF[l] for l in labels), RULE]
    tlist = " | ".join(f'"{l}"' for l in labels)
    if c["O"] == "O1":
        parts += [GATE, f'JSON 한 줄로만 답하라: {{"type":{tlist},"agenda_id":번호 또는 null,"intervene":true 또는 false}}. '
                        "agenda_id는 AGENDA_SHIFT일 때 넘어간 안건 번호, 그 외에는 null."]
    elif c["O"] == "O2":
        parts += [f'JSON 한 줄로만 답하라: {{"type":{tlist},"agenda_id":번호 또는 null}}. '
                  "agenda_id는 AGENDA_SHIFT일 때 넘어간 안건 번호, 그 외에는 null."]
    elif c["O"] == "O3":
        parts += ["코드 하나로만 답하라. " + codes]
    else:
        parts += ['먼저 "근거: "로 시작하는 짧은 한 문장을 쓰고, " → " 뒤에 코드 하나를 써라. 코드: ' + codes +
                  " 예: 근거: 주말 여행 이야기 → C"]
    if c["F"] == 2:
        parts.append(FEWSHOT)
    return "\n".join(parts)


def grammar(c):
    labels = ['"AGENDA_SHIFT"', '"OFF_AGENDA"', '"SOCIAL"'] + (['"CURRENT"'] if c["L"] == 4 else [])
    codes = '"S" [1-9] | "O" | "C"' + (' | "N"' if c["L"] == 4 else "")
    if c["O"] == "O1":
        return ('root ::= "{\\"type\\":\\"" ty "\\",\\"agenda_id\\":" aid ",\\"intervene\\":" ("true" | "false") "}"\n'
                f'ty ::= {" | ".join(labels)}\naid ::= [1-9] | "null"')
    if c["O"] == "O2":
        return f'root ::= "{{\\"type\\":\\"" ty "\\",\\"agenda_id\\":" aid "}}"\nty ::= {" | ".join(labels)}\naid ::= [1-9] | "null"'
    if c["O"] == "O3":
        return f"root ::= {codes}"
    return f'root ::= "근거: " r " → " code\nr ::= [^\\n→]+\ncode ::= {codes}'


# ------------------------------------------------------------------------------------------- context window selection
def turns_of(s):
    return s.get("turns") or s.get("recent_turns")


def sim_classifier(s, sim):
    """S0: given (ideal) outputs. S1: run start delayed by one turn. S2: S1 + 15% random flips before the last turn (seeded)."""
    co = [t.get("classifier_output", 1 if i == len(turns_of(s)) - 1 else 0) for i, t in enumerate(turns_of(s))]
    n = len(co)
    if sim in ("S1", "S2"):
        co = [0] + co[:-1]; co[-1] = 1
    if sim == "S2":
        rng = random.Random(int(hashlib.md5(s["sample_id"].encode()).hexdigest(), 16))
        co = [(1 - v) if (i < n - 1 and rng.random() < 0.15) else v for i, v in enumerate(co)]
    return co


def select_turns(s, c):
    T = turns_of(s); w = c["W"]; kind = w[0]
    if kind == "N":
        return T[-w[1]:]
    if kind == "ALL":
        return T
    if kind == "TIME":
        trig = s.get("trigger_time_sec", T[-1].get("end_sec"))
        sel = [t for t in T if t["end_sec"] >= trig - w[1]]
        return sel or T[-1:]
    if kind == "RUN":
        k, sim = w[1], w[2]; co = sim_classifier(s, sim); i = len(co) - 1
        while i > 0 and co[i - 1] == 1:
            i -= 1
        start = max(0, i - k)
        sel = T[start:]
        return sel[-10:]
    if kind == "TOK":
        budget = w[1]; sel = []; used = 0
        for t in reversed(T):
            n = tokenize(turn_line(t, c)) + 1
            if sel and used + n > budget:
                break
            sel.insert(0, t); used += n
        return sel
    raise ValueError(w)


def mmss(sec):
    sec = int(sec); return f"{sec // 60:02d}:{sec % 60:02d}"


def turn_line(t, c):
    txt = t["text"] if c["C"] != 4 else (t["text"][:60] + ("…" if len(t["text"]) > 60 else ""))
    if c["C"] == 3:
        return txt
    if c["C"] == 2:
        return f'[{t["speaker"]} {mmss(t["start_sec"])}] {txt}'
    return f'{t["speaker"]}: {txt}'


def agenda_line(a, c, mark=""):
    s = f'{mark}{a["agenda_id"]}. {a["title"]}'
    if c["A"] == 2 and a.get("keywords"):
        s += f' ({", ".join(a["keywords"])})'
    if c["A"] == 3 and a.get("description"):
        s += f' - {a["description"]}'
    return s


def user_prompt(s, c, secs, turns):
    cur = s["current_agenda_id"]; title = {a["agenda_id"]: a["title"] for a in s["agenda_list"]}
    if c["E"] == 2:
        d = {"agenda_list": [{"id": a["agenda_id"], "title": a["title"]} for a in s["agenda_list"]], "current_agenda_id": cur}
        if c["T"] == 1:
            d["seconds_since_last_intervention"] = secs
        d["recent_turns"] = [{"speaker": t["speaker"], "text": t["text"]} for t in turns]
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if c["E"] == 3:
        out = ["<안건>" + "|".join(f'{a["agenda_id"]} {a["title"]}' for a in s["agenda_list"]) + "</안건>", f"<현재>{cur}</현재>"]
        if c["T"] == 1:
            out.append(f"<경과>{secs}</경과>")
        out.append("<대화>\n" + "\n".join(f'{t["speaker"]}:{t["text"]}' for t in turns) + "\n</대화>")
        return "\n".join(out)
    if c["B"] == 1:
        out = ["[회의 안건 목록]"] + [agenda_line(a, c) for a in s["agenda_list"]] + [f"[현재 안건] {cur}. {title[cur]}"]
    else:
        out = ["[회의 안건 목록] (▶ = 현재 안건)"] + [agenda_line(a, c, "▶" if a["agenda_id"] == cur else "") for a in s["agenda_list"]]
    if c["T"] == 1:
        out.append(f"[직전 개입 후 경과] {secs}초")
    elif c["T"] == 2:
        out.append(f"[직전 개입 후 경과] {'2분 이상' if secs >= 120 else '2분 미만'}")
    out.append("[최근 대화]")
    out += [turn_line(t, c) for t in turns]
    return "\n".join(out)


LABEL = {"AGENDA_SHIFT": "SHIFT", "OFF_AGENDA": "OFF", "SOCIAL": "SOCIAL", "CURRENT": "CURRENT"}
CODE = {"O": "OFF", "C": "SOCIAL", "N": "CURRENT"}


def parse(c, text):
    t = text.strip()
    try:
        if c["O"] in ("O1", "O2"):
            j = json.loads(t)
            return LABEL[j["type"]], j.get("agenda_id"), j.get("intervene"), True, None
        m = re.fullmatch(r"(S([1-9])|O|C|N)", t) if c["O"] == "O3" else re.search(r"→\s*(S([1-9])|O|C|N)\s*$", t)
        if not m:
            return None, None, None, False, "no code"
        code = m.group(1)
        return ("SHIFT", int(m.group(2)), None, True, None) if code.startswith("S") else (CODE[code], None, None, True, None)
    except Exception as e:
        return None, None, None, False, repr(e)[:120]


# ------------------------------------------------------------------------------------------- conditions
DEFAULT = dict(O="O3", L=4, E=1, A=1, B=1, C=1, T=1, F=1, W=["N", 6], secs=None)


def stage_conds(stage, base):
    b = dict(DEFAULT, **base)
    C = {}
    if stage == "q1":
        for o in ("O1", "O2", "O3"):
            for l in (3, 4):
                C[f"Q1_{o}_L{l}"] = dict(b, O=o, L=l)
        C["Q1_O4_L4"] = dict(b, O="O4", L=4)
        C["Q1gate_O1_L4_t30"] = dict(b, O="O1", L=4, secs=30)
        C["Q1gate_O1_L4_t300"] = dict(b, O="O1", L=4, secs=300)
    elif stage == "q2":
        C["Q2_base"] = dict(b)
        for name, ch in [("A2_keywords", dict(A=2)), ("A3_desc", dict(A=3)), ("B2_marker", dict(B=2)), ("C2_timestamp", dict(C=2)),
                         ("C3_nospeaker", dict(C=3)), ("C4_trunc60", dict(C=4)), ("T2_bucket", dict(T=2)), ("T3_notime", dict(T=3)),
                         ("E2_json_in", dict(E=2)), ("E3_tags", dict(E=3)), ("F2_fewshot", dict(F=2))]:
            if any(b.get(k) == v for k, v in ch.items()):
                continue  # already the base value
            C[f"Q2_{name}"] = dict(b, **ch)
    elif stage == "q3":
        for n in (1, 2, 3, 4, 6, 8, 12):
            C[f"Q3_N{n}"] = dict(b, W=["N", n])
        C["Q3_ALL"] = dict(b, W=["ALL"])
        for tb in (120, 200, 320):
            C[f"Q3_TOK{tb}"] = dict(b, W=["TOK", tb])
        for sec in (60, 120):
            C[f"Q3_TIME{sec}"] = dict(b, W=["TIME", sec])
        for k in (1, 2):
            for sim in ("S0", "S1", "S2"):
                C[f"Q3_RUN_k{k}_{sim}"] = dict(b, W=["RUN", k, sim])
    return C


def run_one(s, name, c, cache_prompt, out_path):
    secs = c["secs"] if c.get("secs") is not None else s["seconds_since_last_intervention"]
    turns = select_turns(s, c)
    msgs = [{"role": "system", "content": system_prompt(c)}, {"role": "user", "content": user_prompt(s, c, secs, turns)}]
    r = chat(msgs, MAXTOK[c["O"]], grammar(c), cache_prompt)
    lab, aid, m_int, ok, perr = parse(c, r["raw_output"]) if not r["error"] else (None, None, None, False, "request error")
    code_int = bool(lab == "OFF" and secs >= COOLDOWN_S) if ok else None
    rec = {"sample_id": s["sample_id"], "meeting_id": s["meeting_id"], "condition": name, "prompt_version": PROMPT_VERSION,
           "config": c, "seconds_used": secs, "cache_prompt": cache_prompt, "n_turns_sent": len(turns),
           "first_turn_sent": turns[0]["turn_id"], "messages": msgs, "grammar": grammar(c), "pred_label": lab,
           "pred_agenda_id": aid if lab == "SHIFT" else None, "intervene_model": m_int, "intervene_code_gate": code_int,
           "intervene_final": (m_int if c["O"] == "O1" else code_int), "parse_ok": ok, "parse_error": perr, **r}
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["q1", "q2", "q3", "q5", "final", "smoke"])
    ap.add_argument("--data", default="dev"); ap.add_argument("--base", default="{}"); ap.add_argument("--conds", default=None)
    ap.add_argument("--cache", type=int, default=1); ap.add_argument("--tag", default=""); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", type=int, default=0, help="1: keep valid lines of an existing output (backup kept), skip done pairs")
    a = ap.parse_args()
    samples = [json.loads(l) for l in open(f"{BASE}/data/qwen_input_{a.data}.jsonl", encoding="utf-8") if l.strip()]
    samples.sort(key=lambda s: (s["meeting_id"], s["sample_id"]))  # meeting order: agenda-list prefix reuse
    if a.limit:
        samples = samples[:a.limit]
    base = json.loads(a.base)
    conds = json.load(open(a.conds)) if a.conds else stage_conds("q1" if a.stage == "smoke" else a.stage, base)
    tag = f"{a.stage}_{a.data}" + (f"_{a.tag}" if a.tag else "")
    out_dir = f"{BASE}/results_v2"; os.makedirs(f"{out_dir}/raw", exist_ok=True)
    out_path = f"{out_dir}/raw/{tag}.jsonl"
    done = set()
    if a.resume and os.path.exists(out_path):
        good = []
        for l in open(out_path, encoding="utf-8", errors="replace"):
            try:
                r = json.loads(l); good.append(l if l.endswith("\n") else l + "\n"); done.add((r["sample_id"], r["condition"]))
            except Exception:
                pass
        os.replace(out_path, out_path + f".before_resume_{time.strftime('%Y%m%d_%H%M%S')}")
        open(out_path, "w", encoding="utf-8").writelines(good)
        print(json.dumps({"resume_kept": len(good)}), flush=True)
    srv = Server(f"{out_dir}/server_{tag}.log"); srv.start()
    info = {"stage": a.stage, "data": a.data, "cache_prompt": bool(a.cache), "load_s": srv.load_s, "backend_log": srv.backend,
            "prompt_version": PROMPT_VERSION, "n_samples": len(samples), "conditions": conds, "start": time.strftime("%F %T")}
    print(json.dumps({k: info[k] for k in ("stage", "data", "load_s", "backend_log", "n_samples")}, ensure_ascii=False), flush=True)
    meetings = sorted({s["meeting_id"] for s in samples}); names = list(conds)
    try:
        # meeting-major; within a meeting all samples of one condition run consecutively (prefix cache), condition order
        # rotated per meeting so thermal/time drift is spread over conditions
        for mi, m in enumerate(meetings):
            ms = [s for s in samples if s["meeting_id"] == m]
            k = mi % len(names)
            for n in names[k:] + names[:k]:
                for s in ms:
                    if (s["sample_id"], n) in done:
                        continue
                    run_one(s, n, conds[n], bool(a.cache), out_path)
            print(time.strftime("%T"), "done meeting", m, flush=True)
    finally:
        srv.stop(); info["end"] = time.strftime("%F %T")
        json.dump(info, open(f"{out_dir}/run_{tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
