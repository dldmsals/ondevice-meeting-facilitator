#!/usr/bin/env python3
"""ODAS (odaslive: SSL + SST + SSS) CPU-load benchmark with 4-channel AMI audio replayed through a FIFO.
realistic: audio is written at real-time pace; if ODAS cannot keep up the writer blocks and `lag_ms` grows.
stress:    audio is written as fast as ODAS consumes it; `audio_sec_per_sec` is the processing speed (x real time).
One CSV row per second."""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLK = os.sysconf("SC_CLK_TCK")
BYTES_PER_SEC = 16000 * 4 * 2


def cpu_ticks(pid):
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])
    except OSError:
        return None


def main():
    ap = base_args("ODAS benchmark")
    ap.add_argument("--audio", default=f"{ROOT}/data/audio/ami_4ch_60s.raw")
    ap.add_argument("--chunk-ms", type=float, default=20.0)
    a = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    fifo = f"{out_dir}/odas_in.fifo"
    if os.path.exists(fifo):
        os.remove(fifo)
    os.mkfifo(fifo)
    cfg = open(f"{ROOT}/configs/odas_ami_4mic.cfg.in").read().replace("@FIFO@", fifo).replace("@OUT@", out_dir)
    cfg_path = f"{out_dir}/odas_run.cfg"
    open(cfg_path, "w").write(cfg)
    audio = open(a.audio, "rb").read()
    chunk = int(BYTES_PER_SEC * a.chunk_ms / 1000) // 8 * 8
    p = subprocess.Popen([f"{ROOT}/models/odas/build/bin/odaslive", "-c", cfg_path],
                         stdout=open(f"{out_dir}/odaslive.stdout.log", "w"), stderr=subprocess.STDOUT)
    w = open(fifo, "wb", buffering=0)          # blocks until odaslive opens the FIFO
    log(f"odas started pid={p.pid} mode={a.mode} chunk={chunk}B")
    out = Csv(a.out, ["audio_sec_written", "wall_sec", "lag_ms", "audio_sec_per_sec", "max_write_block_ms",
                      "odas_cpu_pct", "odas_rss_mb", "odas_alive", "success", "error"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    pos, written = 0, 0
    sec_start, sec_written, sec_ticks, max_blk = time.time(), 0, cpu_ticks(p.pid), 0.0
    err = ""
    try:
        while not clk.done():
            if a.mode == "realistic":
                ahead = written / BYTES_PER_SEC - (time.time() - t0)
                if ahead > 0:
                    time.sleep(min(ahead, 0.01)); continue
            buf = audio[pos:pos + chunk]
            if len(buf) < chunk:
                pos = 0; buf = audio[:chunk]
            s = time.perf_counter()
            try:
                w.write(buf)
            except BrokenPipeError as e:
                err = repr(e); break
            max_blk = max(max_blk, time.perf_counter() - s)
            pos += chunk; written += chunk; sec_written += chunk
            now = time.time()
            if now - sec_start >= 1.0:
                tk = cpu_ticks(p.pid)
                cpu = 100.0 * (tk - sec_ticks) / CLK / (now - sec_start) if tk is not None and sec_ticks is not None else ""
                out.row(exp_id=a.exp_id, phase=clk.phase(now), audio_sec_written=round(written / BYTES_PER_SEC, 3),
                        wall_sec=round(now - t0, 3), lag_ms=round(((now - t0) - written / BYTES_PER_SEC) * 1000, 1),
                        audio_sec_per_sec=round(sec_written / BYTES_PER_SEC / (now - sec_start), 3),
                        max_write_block_ms=round(max_blk * 1000, 2), odas_cpu_pct=round(cpu, 1) if cpu != "" else "",
                        odas_rss_mb=rss_mb(p.pid), odas_alive=int(p.poll() is None), success=1, error="")
                sec_start, sec_written, sec_ticks, max_blk = now, 0, tk, 0.0
    finally:
        alive = p.poll() is None
        if err or not alive:
            out.row(exp_id=a.exp_id, phase=clk.phase(), odas_alive=int(alive), success=0,
                    error=err or f"odaslive exited rc={p.returncode}")
        try:
            w.close()
        except OSError:
            pass
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
        out.close(); os.remove(fifo); log("odas done")


if __name__ == "__main__":
    main()
