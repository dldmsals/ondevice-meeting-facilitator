#!/usr/bin/env python3
"""whisper.cpp CPU benchmark: repeatedly transcribes the same WAV with whisper-cli.
Per run: processing time, RTF, peak RSS (ru_maxrss of the child) and CPU utilization (child CPU time / wall)."""
import os, subprocess, sys, time, wave
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, Csv, Clock, log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = base_args("whisper.cpp benchmark")
    ap.add_argument("--model", default=f"{ROOT}/models/whisper_models/ggml-base-q5_1.bin")
    ap.add_argument("--audio", default=f"{ROOT}/data/audio/korean_meeting_30s.wav")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    with wave.open(a.audio) as w:
        dur = w.getnframes() / w.getframerate()
    cli = f"{ROOT}/models/whisper.cpp/build/bin/whisper-cli"
    cmd = [cli, "-m", a.model, "-f", a.audio, "-l", "ko", "-t", str(a.threads), "-np", "-nt"]
    out = Csv(a.out, ["model", "threads", "audio_duration_sec", "processing_time_sec", "rtf", "process_rss_mb",
                      "cpu_util_pct", "success", "error", "text"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    log(f"whisper start mode={a.mode} model={os.path.basename(a.model)}")
    next_t = t0
    while not clk.done():
        ph = clk.phase(); s = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            so, se = p.communicate(timeout=max(120, dur * 5))
        except subprocess.TimeoutExpired:
            p.kill(); so, se = p.communicate()
        # communicate() reaped the child, so read its rusage from the children counters delta instead
        wall = time.perf_counter() - s
        ru = _child_usage()
        ok = p.returncode == 0
        out.row(exp_id=a.exp_id, phase=ph, model=os.path.basename(a.model), threads=a.threads,
                audio_duration_sec=round(dur, 2), processing_time_sec=round(wall, 3), rtf=round(wall / dur, 4),
                process_rss_mb=round(ru["maxrss_kb"] / 1024, 1), cpu_util_pct=round(100 * ru["cpu_s"] / wall, 1),
                success=int(ok), error="" if ok else se.decode(errors="replace")[-200:].replace("\n", " "),
                text=so.decode(errors="replace").strip().replace("\n", " ")[:120])
        if a.mode == "realistic":  # keep real-time pace: one 30 s chunk per 30 s
            next_t += dur
            if next_t < time.time():
                next_t = time.time()
            clk.sleep_until(next_t)
    out.close(); log("whisper done")


_prev = [0.0]


def _child_usage():
    import resource
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = r.ru_utime + r.ru_stime
    d = cpu - _prev[0]; _prev[0] = cpu
    # ru_maxrss for RUSAGE_CHILDREN is the max over all reaped children; each run uses the same
    # binary/model, so this equals the per-run peak after the first run.
    return {"cpu_s": d, "maxrss_kb": r.ru_maxrss}


if __name__ == "__main__":
    main()
