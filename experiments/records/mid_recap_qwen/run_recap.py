#!/usr/bin/env python3
"""Board: run the decision-memo requests (prep_recap.py output) on Qwen2.5-1.5B Q4_0 (GPU, OpenCL).
A separate llama-server is started on 127.0.0.1:8098 with the existing binary and model file (read only; the 8080
server and its settings are not touched) and stopped at the end. Call under flock /tmp/stt_board.lock.
usage: python3 run_recap.py <req.jsonl> <out.jsonl>"""
import http.client, json, os, subprocess, sys, time

H = os.path.expanduser("~")
LLAMA = f"{H}/dev/llm/llama.cpp/build/bin/llama-server"
MODEL = f"{H}/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"
PORT = 8098


def call(messages, max_tokens=256):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": 42, "cache_prompt": True,
            "response_format": {"type": "json_object"}}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    return r, time.time() - t


def main():
    req, out = sys.argv[1], sys.argv[2]
    log = open(out + ".server.log", "w")
    p = subprocess.Popen([LLAMA, "-m", MODEL, "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "99", "-c", "4096"],
                         stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            try:
                c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2); c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            if p.poll() is not None:
                raise RuntimeError("llama-server exited, see " + out + ".server.log")
            time.sleep(0.5)
        rows = [json.loads(l) for l in open(req, encoding="utf-8") if l.strip()]
        _, warm = call([rows[0]["messages"][0], {"role": "user", "content": "준비"}], max_tokens=8)
        print(f"warm-up (system prompt) {warm:.1f}s", flush=True)
        with open(out, "w", encoding="utf-8") as fo:
            for d in rows:
                r, wall = call(d["messages"])
                tm = r.get("timings", {})
                rec = {"cond": d["cond"], "win": d["win"], "t_end_ms": d["t_end_ms"], "ids": d["ids"],
                       "content": r["choices"][0]["message"]["content"], "wall_s": round(wall, 2),
                       "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                       "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms")}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
                print(d["cond"], d["win"], f"{wall:.1f}s", rec["prompt_n"], rec["predicted_n"], flush=True)
    finally:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
