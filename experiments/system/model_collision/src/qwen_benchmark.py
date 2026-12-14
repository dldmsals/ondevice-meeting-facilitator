#!/usr/bin/env python3
"""Qwen benchmark client for an already-running llama-server (OpenAI-compatible streaming API).
Measures TTFT / total latency / tokens per second per request and the server process RSS."""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log


def build_messages(P, n):
    turns = "\n".join(f"{s}: {t}" for s, t in P["turns"][-n:])
    user = (f"[현재 안건]\n{P['agenda']}\n\n[최근 대화 {n}턴]\n{turns}\n\n[개입 후보]\n{P['trigger']}\n\n"
            f"[사용 가능한 템플릿]\n{', '.join(P['templates'])}\n\nJSON으로만 답하라.")
    return [{"role": "system", "content": P["system"]}, {"role": "user", "content": user}]


def request(url, messages, max_tokens):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; text = ""; chunks = 0; timings = None
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            j = json.loads(data)
            if j.get("timings"):
                timings = j["timings"]
            for ch in j.get("choices", []):
                c = (ch.get("delta") or {}).get("content")
                if c:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text += c; chunks += 1
    total = time.perf_counter() - t0
    return ttft, total, text, chunks, timings


def main():
    ap = base_args("Qwen llama-server benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--server-pid", type=int, required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--period", type=float, default=5.0, help="realistic request period (s)")
    a = ap.parse_args()
    P = json.load(open(a.prompts, encoding="utf-8"))
    variants = list(P["variants"].items())
    out = Csv(a.out, ["prompt_id", "input_tokens", "output_tokens", "ttft_ms", "total_latency_ms",
                      "tokens_per_sec", "prompt_eval_ms", "gen_ms", "server_rss_mb", "success", "error", "output"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    log(f"qwen start mode={a.mode}")
    i = 0; next_t = t0
    while not clk.done():
        if a.mode == "realistic":
            pid, n = "turn5", P["variants"]["turn5"]
        else:
            pid, n = variants[i % len(variants)]
        ph = clk.phase()
        try:
            ttft, total, text, chunks, tm = request(a.url, build_messages(P, n), P["max_tokens"])
            tps = tm.get("predicted_per_second") if tm else (chunks / (total - ttft) if ttft and total > ttft else "")
            out.row(exp_id=a.exp_id, phase=ph, prompt_id=pid,
                    input_tokens=tm.get("prompt_n") if tm else "",
                    output_tokens=tm.get("predicted_n") if tm else chunks,
                    ttft_ms=round(ttft * 1000, 1) if ttft else "", total_latency_ms=round(total * 1000, 1),
                    tokens_per_sec=round(tps, 2) if tps != "" else "",
                    prompt_eval_ms=round(tm["prompt_ms"], 1) if tm else "",
                    gen_ms=round(tm["predicted_ms"], 1) if tm else "",
                    server_rss_mb=rss_mb(a.server_pid), success=1, error="",
                    output=text.replace("\n", " ")[:150])
        except Exception as e:  # record and continue
            out.row(exp_id=a.exp_id, phase=ph, prompt_id=pid, server_rss_mb=rss_mb(a.server_pid),
                    success=0, error=repr(e)[:200])
            time.sleep(1)
        i += 1
        if a.mode == "realistic":
            next_t += a.period
            if next_t < time.time():  # request overran the period: no backlog burst
                next_t = time.time()
            clk.sleep_until(next_t)
    out.close(); log("qwen done")


if __name__ == "__main__":
    main()
