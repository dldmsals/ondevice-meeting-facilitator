"""Shared helpers for the benchmark processes: start barrier, warmup tagging, RSS, CSV, signal handling."""
import argparse, csv, os, signal, sys, time

STOP = [False]


def _stop(*_):
    STOP[0] = True


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)


def base_args(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--mode", choices=["realistic", "stress", "stress2"], default="realistic")
    ap.add_argument("--duration", type=float, default=300, help="measurement seconds (after warmup)")
    ap.add_argument("--warmup", type=float, default=0, help="seconds tagged as warmup before measurement")
    ap.add_argument("--start-at", type=float, default=0, help="epoch barrier; sleep until then")
    ap.add_argument("--exp-id", default="adhoc")
    ap.add_argument("--out", required=True, help="CSV output path")
    return ap


def wait_barrier(start_at):
    if start_at:
        d = start_at - time.time()
        if d > 0:
            time.sleep(d)
    return time.time()


def rss_mb(pid=None):
    try:
        for line in open(f"/proc/{pid or os.getpid()}/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return ""


class Csv:
    def __init__(self, path, fields):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "w", newline="", buffering=1)
        self.w = csv.DictWriter(self.f, fieldnames=["timestamp", "exp_id", "phase"] + fields, extrasaction="ignore")
        self.w.writeheader()

    def row(self, **kw):
        kw.setdefault("timestamp", f"{time.time():.3f}")
        self.w.writerow(kw)

    def close(self):
        self.f.close()


class Clock:
    """Tracks warmup/measure phases and end time relative to the barrier start."""

    def __init__(self, t0, warmup, duration):
        self.t0, self.warmup, self.end = t0, warmup, t0 + warmup + duration

    def phase(self, t=None):
        return "warmup" if (t or time.time()) - self.t0 < self.warmup else "measure"

    def done(self):
        return STOP[0] or time.time() >= self.end

    def sleep_until(self, t):
        while not self.done() and time.time() < t:
            time.sleep(min(0.05, max(0, t - time.time())))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)
