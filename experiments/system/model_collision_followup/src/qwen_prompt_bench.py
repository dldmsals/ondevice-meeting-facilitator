#!/usr/bin/env python3
"""Qwen prompt-size benchmark with the existing llama.cpp server binary and model (unchanged args -ngl 99 -c 4096).
For short / medium / existing prompts: 1 warm-up + N measured requests, JSON schema constrained output (max 16 tokens).
Records prompt tokens, prompt processing, TTFT, total latency, tokens/s, JSON validity and GPU temperature.
Usage: qwen_prompt_bench.py <out_dir> [n=10] [port=8092]"""
import glob, http.client, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gpu_temp():
    v = [int(open(f"{z}/temp").read()) / 1000 for z in glob.glob("/sys/class/thermal/thermal_zone*")
         if open(f"{z}/type").read().startswith("gpuss")]
    return max(v) if v else None


def main():
    global MAXTOK
    out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 10; port = int(sys.argv[3]) if len(sys.argv) > 3 else 8092
    MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    os.makedirs(out, exist_ok=True)
    P = json.load(open(f"{ROOT}/data/qwen_prompts_followup.json", encoding="utf-8"))
    cmd = [os.path.expanduser("~/dev/llm/llama.cpp/build/bin/llama-server"), "-m", os.path.expanduser("~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"),
           "--port", str(port), "--host", "127.0.0.1", "-ngl", "99", "-c", "4096"]
    srv = subprocess.Popen(cmd, stdout=open(f"{out}/qwen_server.log", "w"), stderr=subprocess.STDOUT)
    json.dump({"command": " ".join(cmd), "n": n, "max_tokens": MAXTOK}, open(f"{out}/run_meta.json", "w"))
    for _ in range(180):
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=1); c.request("GET", "/health")
            if c.getresponse().status == 200:
                break
        except OSError:
            pass
        time.sleep(1)
    rows = []
    try:
        for kind in ("short", "medium", "existing"):
            for i in range(n + 1):
                msgs = [{"role": "system", "content": P["system"]}, {"role": "user", "content": P["user"][kind]}]
                body = json.dumps({"messages": msgs, "max_tokens": MAXTOK, "temperature": 0.0, "stream": True, "cache_prompt": False,
                                   "grammar": P["grammar"]}).encode()   # compact GBNF (no whitespace); JSON-schema mode let the model spend tokens on spaces
                g0 = gpu_temp(); c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                t0 = time.monotonic(); c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                r = c.getresponse(); ttft = None; text = ""; tm = None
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
                            ttft = ttft or time.monotonic() - t0; text += cc
                total = time.monotonic() - t0
                try:
                    o = json.loads(text); valid = o.get("decision") in ("INTERVENE", "WAIT", "LED_ONLY") and o.get("template") in P["schema"]["properties"]["template"]["enum"]
                except ValueError:
                    valid = False
                rows.append({"kind": kind, "i": i, "warmup": i == 0, "prompt_n": tm and tm.get("prompt_n"), "prompt_ms": tm and round(tm.get("prompt_ms"), 1),
                             "ttft_ms": round(ttft * 1000, 1) if ttft else None, "total_ms": round(total * 1000, 1),
                             "predicted_n": tm and tm.get("predicted_n"), "tps": tm and round(tm.get("predicted_per_second"), 2),
                             "json_valid": valid, "gpu_temp_before_c": g0, "gpu_temp_after_c": gpu_temp(), "text": text})
                print(kind, i, rows[-1]["prompt_n"], rows[-1]["ttft_ms"], rows[-1]["total_ms"], valid, text, flush=True)
                time.sleep(2)
    finally:
        srv.terminate(); srv.wait(10)
    json.dump(rows, open(f"{out}/qwen_prompt_rows.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
