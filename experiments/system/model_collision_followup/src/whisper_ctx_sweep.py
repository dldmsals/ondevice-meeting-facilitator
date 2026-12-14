#!/usr/bin/env python3
"""Offline sweep of the resident worker's encoder context floor (audio_ctx) on ground-truth utterances.
For each ctx_min: start the worker, send each utterance (mic0 of the 4ch scenario, 0.3 s padding) as one segment,
wait for its final, record decode time and CER. ctx_min=1500 means the full 30 s window.
Usage: whisper_ctx_sweep.py <out_dir> [n_utts=15] [ctx_min list, e.g. 0,500,750,1000,1500] [threads=4] [taskset cpus]"""
import json, os, re, socket, struct, subprocess, sys, time, wave
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(SRC)
PARENT = os.path.expanduser("~/rubik-model-collision")
sys.path.insert(0, SRC)
from analyze_followup import lev


def main():
    out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    ctxs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,500,750,1000,1500").split(",")]
    threads = sys.argv[4] if len(sys.argv) > 4 else "4"; pin = sys.argv[5] if len(sys.argv) > 5 else ""
    os.makedirs(out, exist_ok=True)
    sc = json.load(open(f"{ROOT}/data/scenario_A.json"))
    with wave.open(f"{ROOT}/data/scenario_A_4ch.wav") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 4)[:, 0]
    utts = [e for e in sc["events"] if e["kind"] in ("single", "rapid")][:n]
    rows = []
    for cm in ctxs:
        sp = f"/tmp/wsweep_{cm}.sock"
        cmd = (["taskset", "-c", pin] if pin else []) + [f"{ROOT}/bin/whisper_worker", f"{PARENT}/models/whisper_models/ggml-base-q5_1.bin",
               sp, threads, "1e9", "8", "1" if cm < 1500 else "0", str(cm)]
        p = subprocess.Popen(cmd, stderr=subprocess.DEVNULL)
        s = socket.socket(socket.AF_UNIX)
        for _ in range(100):
            try:
                s.connect(sp); break
            except OSError:
                time.sleep(0.1)
        f = s.makefile("rb")
        for i, e in enumerate(utts):
            a, b = int((e["start"] - 0.3) * 16000), int((e["end"] + 0.3) * 16000)
            pcm = x[a:b].tobytes()
            s.sendall(struct.pack("<IIII", 1, i + 1, 0, len(pcm) // 2) + pcm + struct.pack("<IIII", 2, i + 1, 0, 0))
            while True:
                m = json.loads(f.readline().decode("utf-8", "replace"))
                if m["type"] == "final":
                    break
            ref = re.sub(r"[\s\W]", "", e["text"]); hyp = re.sub(r"[\s\W]", "", m["text"])
            rows.append({"ctx_min": cm, "utt": i + 1, "audio_sec": m["audio_sec"], "decode_s": round(m["t_dec_end"] - m["t_dec_start"], 3),
                         "cer": round(lev(ref, hyp) / len(ref), 3), "text": m["text"][:60]})
            print(rows[-1], flush=True)
        s.close(); p.terminate(); p.wait(5)
    summ = {}
    for cm in ctxs:
        r = [x_ for x_ in rows if x_["ctx_min"] == cm]
        rtf = [x_["decode_s"] / x_["audio_sec"] for x_ in r]
        summ[cm] = {"cer_mean": round(float(np.mean([x_["cer"] for x_ in r])), 3), "cer_p50": round(float(np.median([x_["cer"] for x_ in r])), 3),
                    "decode_s_p50": round(float(np.median([x_["decode_s"] for x_ in r])), 3), "decode_s_p95": round(float(np.percentile([x_["decode_s"] for x_ in r], 95)), 3),
                    "rtf_p50": round(float(np.median(rtf)), 3), "rtf_p95": round(float(np.percentile(rtf, 95)), 3),
                    "audio_sec_mean": round(float(np.mean([x_["audio_sec"] for x_ in r])), 2)}
    json.dump({"command": " ".join(sys.argv), "threads": threads, "taskset": pin, "rows": rows, "summary": summ},
              open(f"{out}/ctx_sweep.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
