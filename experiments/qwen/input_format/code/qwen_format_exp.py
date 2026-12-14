#!/usr/bin/env python3
"""Qwen drift-type judgment: input/output format experiment (Q1, Q2, Q3, Q5) on the 30 synthetic blind samples.

BLIND PROTOCOL: this script only reads the blind input file (no labels). It never opens the answer key; scoring is done
afterwards by score.py on the PC. All prompt variants below were fixed before the first run and are not tuned on results.

Existing setup, unchanged: ~/dev/llm/llama.cpp/build/bin/llama-server, ~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf, -ngl 99 -c 4096.

Usage:
  qwen_format_exp.py smoke                 # 2 samples x every condition, format/parse check only
  qwen_format_exp.py grid                  # Q1+Q2+Q3, sample-major interleaved order, cache_prompt=false
  qwen_format_exp.py cache --tag <name>    # Q5: O3L4 / O2L4 baseline with cache_prompt=true, meeting order
Outputs: ~/rubik-model-collision-followup/qwen_format/results/{raw/*.jsonl, server_*.log, run_*.json}"""
import argparse, http.client, json, os, re, subprocess, sys, threading, time

HOME = os.path.expanduser("~")
BASE = f"{HOME}/rubik-model-collision-followup/qwen_format"
DATA = f"{BASE}/data/qwen_input_30.jsonl"  # identical copy (md5 071318b3...) of Qwen_블라인드표본_30개.jsonl, ASCII name on board
OUT = f"{BASE}/results"
RAW = f"{OUT}/raw"
LLAMA = f"{HOME}/dev/llm/llama.cpp/build/bin/llama-server"
MODEL = f"{HOME}/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"
PORT = 8096
COOLDOWN_S = 120
PROMPT_VERSION = "v1-2026-10-20"
mono = time.monotonic
os.makedirs(RAW, exist_ok=True)

SAMPLES = [json.loads(l) for l in open(DATA, encoding="utf-8")]


# ------------------------------------------------------------------------------------------- monitoring
def _read(p, cast=int):
    try:
        return cast(open(p).read().split()[0])
    except Exception:
        return None


class Sampler(threading.Thread):
    """0.25 s samples: MemAvailable, llama-server RSS, GPU busy %, GPU clock, GPU temperature."""

    def __init__(self):
        super().__init__(daemon=True)
        self.pid = None; self.samples = []; self.stop = False

    def run(self):
        while not self.stop:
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
            gb = _read("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage")
            clk = _read("/sys/class/kgsl/kgsl-3d0/gpuclk")
            tmp = _read("/sys/class/thermal/thermal_zone25/temp")
            self.samples.append((t, ma, rss, gb, clk and clk // 1_000_000, tmp and tmp / 1000))
            time.sleep(0.25)

    def window(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1] or self.samples[-1:]
        f = lambda i, fn: fn([x[i] for x in s if x[i] is not None]) if any(x[i] is not None for x in s) else None
        avg = lambda v: round(sum(v) / len(v), 1)
        return {"mem_available_min_mb": f(1, min), "llama_rss_max_mb": f(2, max), "gpu_busy_avg": f(3, avg),
                "gpu_clk_mhz_avg": f(4, avg), "gpu_temp_max_c": f(5, max)}


SAMPLER = Sampler(); SAMPLER.start()


class Server:
    def __init__(self, tag):
        self.tag = tag; self.p = None; self.log = f"{OUT}/server_{tag}.log"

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
        return self.load_s

    def stop(self):
        if self.p:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()
        SAMPLER.pid = None


def chat(messages, max_tokens, grammar=None, cache_prompt=False):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "stream": True,
            "cache_prompt": cache_prompt}
    if grammar:
        body["grammar"] = grammar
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


# ------------------------------------------------------------------------------------------- prompt pieces (fixed)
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


def system_prompt(c):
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
    else:  # O4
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


MAXTOK = {"O1": 40, "O2": 32, "O3": 4, "O4": 80}


def user_prompt(s, c, secs):
    turns = s["recent_turns"][-c["N"]:]
    cur = s["current_agenda_id"]
    title = {a["agenda_id"]: a["title"] for a in s["agenda_list"]}
    if c["E"] == 2:  # JSON input
        d = {"agenda_list": [{"id": a["agenda_id"], "title": a["title"]} for a in s["agenda_list"]], "current_agenda_id": cur}
        if c["T"] == 1:
            d["seconds_since_last_intervention"] = secs
        d["recent_turns"] = [{"speaker": t["speaker"], "text": t["text"]} if c["C"] == 1 else t["text"] for t in turns]
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if c["E"] == 3:  # minimal tags
        out = ["<안건>" + "|".join(f'{a["agenda_id"]} {a["title"]}' for a in s["agenda_list"]) + "</안건>", f"<현재>{cur}</현재>"]
        if c["T"] == 1:
            out.append(f"<경과>{secs}</경과>")
        out.append("<대화>\n" + "\n".join((f'{t["speaker"]}:' if c["C"] == 1 else "") + t["text"] for t in turns) + "\n</대화>")
        return "\n".join(out)
    # E1: Korean sections, static parts first (cache friendly)
    if c["B"] == 1:
        out = ["[회의 안건 목록]"] + [f'{a["agenda_id"]}. {a["title"]}' for a in s["agenda_list"]] + [f"[현재 안건] {cur}. {title[cur]}"]
    else:
        out = ["[회의 안건 목록] (▶ = 현재 안건)"] + [("▶" if a["agenda_id"] == cur else "") + f'{a["agenda_id"]}. {a["title"]}'
                                                 for a in s["agenda_list"]]
    if c["T"] == 1:
        out.append(f"[직전 개입 후 경과] {secs}초")
    elif c["T"] == 2:
        out.append(f"[직전 개입 후 경과] {'2분 이상' if secs >= 120 else '2분 미만'}")
    out.append("[최근 대화]")
    out += [(f'{t["speaker"]}: ' if c["C"] == 1 else "") + t["text"] for t in turns]
    return "\n".join(out)


LABEL = {"AGENDA_SHIFT": "SHIFT", "OFF_AGENDA": "OFF", "SOCIAL": "SOCIAL", "CURRENT": "CURRENT"}
CODE = {"O": "OFF", "C": "SOCIAL", "N": "CURRENT"}


def parse(c, text):
    """-> (label, agenda_id, model_intervene, ok, err)"""
    t = text.strip()
    try:
        if c["O"] in ("O1", "O2"):
            j = json.loads(t)
            lab = LABEL[j["type"]]
            return lab, j.get("agenda_id"), j.get("intervene"), True, None
        m = re.fullmatch(r"(S([1-9])|O|C|N)", t) if c["O"] == "O3" else re.search(r"→\s*(S([1-9])|O|C|N)\s*$", t)
        if not m:
            return None, None, None, False, "no code"
        code = m.group(1)
        return ("SHIFT", int(m.group(2)), None, True, None) if code.startswith("S") else (CODE[code], None, None, True, None)
    except Exception as e:
        return None, None, None, False, repr(e)[:120]


# ------------------------------------------------------------------------------------------- conditions (fixed)
BASE_C = dict(O="O3", L=4, E=1, B=1, C=1, T=1, N=6, F=1, secs=None)
CONDS = {}
for o in ("O1", "O2", "O3", "O4"):
    for l in (3, 4):
        CONDS[f"Q1_{o}_L{l}"] = dict(BASE_C, O=o, L=l)
CONDS["Q1gate_O1_L4_t30"] = dict(BASE_C, O="O1", secs=30)
CONDS["Q1gate_O1_L4_t300"] = dict(BASE_C, O="O1", secs=300)
CONDS.update({"Q2_B2_marker": dict(BASE_C, B=2), "Q2_C3_nospeaker": dict(BASE_C, C=3), "Q2_T2_bucket": dict(BASE_C, T=2),
              "Q2_T3_notime": dict(BASE_C, T=3), "Q2_E2_json_in": dict(BASE_C, E=2), "Q2_E3_tags": dict(BASE_C, E=3),
              "Q2_F2_fewshot": dict(BASE_C, F=2)})
for n in (1, 2, 3, 4, 7):
    CONDS[f"Q3_N{n}"] = dict(BASE_C, N=n)
# Q1_O3_L4 == baseline for Q2/Q3 (O3, L4, E1, B1, C1, T1, N6, F1)


def run_one(s, name, c, cache_prompt=False, exp="grid"):
    secs = c["secs"] if c["secs"] is not None else s["seconds_since_last_intervention"]
    msgs = [{"role": "system", "content": system_prompt(c)}, {"role": "user", "content": user_prompt(s, c, secs)}]
    r = chat(msgs, MAXTOK[c["O"]], grammar(c), cache_prompt)
    lab, aid, m_int, ok, perr = parse(c, r["raw_output"]) if not r["error"] else (None, None, None, False, "request error")
    code_int = bool(lab == "OFF" and secs >= COOLDOWN_S) if ok else None
    rec = {"sample_id": s["sample_id"], "meeting_id": s["meeting_id"], "condition": name, "prompt_version": PROMPT_VERSION,
           "config": c, "seconds_used": secs, "cache_prompt": cache_prompt, "messages": msgs, "grammar": grammar(c),
           "pred_label": lab, "pred_agenda_id": aid if lab == "SHIFT" else None,
           "intervene_model": m_int, "intervene_code_gate": code_int,
           "intervene_final": (m_int if c["O"] == "O1" else code_int), "parse_ok": ok, "parse_error": perr, **r}
    with open(f"{RAW}/{exp}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["smoke", "grid", "cache"]); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.mode + (f"_{a.tag}" if a.tag else "")
    srv = Server(tag); load = srv.start()
    info = {"mode": a.mode, "tag": a.tag, "load_s": load, "backend_log": srv.backend, "prompt_version": PROMPT_VERSION,
            "n_samples": len(SAMPLES), "conditions": CONDS, "start": time.strftime("%F %T")}
    print(json.dumps(info, ensure_ascii=False)[:400], flush=True)
    names = list(CONDS)
    try:
        if a.mode == "smoke":
            for s in SAMPLES[:2]:
                for n in names:
                    r = run_one(s, n, CONDS[n], exp="smoke")
                    print(s["sample_id"], n, repr(r["raw_output"]), r["parse_ok"], r["prompt_n"], r["total_ms"], flush=True)
        elif a.mode == "grid":
            # sample-major order, condition order rotated per sample: thermal/time drift spreads evenly over conditions
            for i, s in enumerate(SAMPLES):
                k = i % len(names)
                for n in names[k:] + names[:k]:
                    run_one(s, n, CONDS[n])
                print(time.strftime("%T"), "done", s["sample_id"], flush=True)
        else:
            for n in ("Q1_O3_L4", "Q1_O2_L4"):
                for s in SAMPLES:  # meeting order: consecutive calls share system prompt + agenda list prefix
                    run_one(s, n, CONDS[n], cache_prompt=True, exp=f"cache_{a.tag}")
                print(time.strftime("%T"), "cache done", n, flush=True)
    finally:
        srv.stop()
        info["end"] = time.strftime("%F %T")
        json.dump(info, open(f"{OUT}/run_{tag}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
