#!/usr/bin/env python3
"""1 s system monitor (stdlib only). Writes system/process/thermal CSVs into an output dir."""
import argparse, glob, os, signal, subprocess, time

def read(p, default=None):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return default

def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0])
    return d

def cpu_times():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    idle = v[3] + v[4]
    return sum(v), idle


def core_times():
    """{cpuN: (total, idle)} per core from /proc/stat."""
    out = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split(); v = list(map(int, f[1:]))
            out[f[0]] = (sum(v), v[3] + v[4])
    return out

CLK = os.sysconf("SC_CLK_TCK")
PAGE_KB = os.sysconf("SC_PAGE_SIZE") // 1024

def proc_snapshot():
    out = {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            st = open(d + "/stat").read()
            r = st.rfind(")")
            comm = st[st.find("(") + 1:r]
            f = st[r + 2:].split()
            ticks = int(f[11]) + int(f[12])
            rss_kb = int(f[21]) * PAGE_KB
            out[int(d[6:])] = (comm, ticks, rss_kb)
        except (OSError, ValueError, IndexError):
            pass
    return out

def smaps(pid):
    """PSS and Private_Dirty (MB) from /proc/<pid>/smaps_rollup; empty if not readable."""
    try:
        d = {}
        for line in open(f"/proc/{pid}/smaps_rollup"):
            k, _, v = line.partition(":")
            if k in ("Pss", "Private_Dirty"):
                d[k] = int(v.split()[0]) / 1024
        return f"{d.get('Pss', 0):.1f}", f"{d.get('Private_Dirty', 0):.1f}"
    except (OSError, ValueError, IndexError):
        return "", ""


def cmdline(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()[:200]
    except OSError:
        return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--exp-id", default="none")
    ap.add_argument("--duration", type=float, default=0, help="0 = until signalled")
    ap.add_argument("--min-rss-mb", type=float, default=30)
    ap.add_argument("--min-cpu", type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    zones = sorted(glob.glob("/sys/class/thermal/thermal_zone*"), key=lambda z: int(z.rsplit("e", 1)[1]))
    znames = [read(z + "/type", os.path.basename(z)) for z in zones]
    cpus = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
    policies = sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*"), key=lambda p: int(p.rsplit("y", 1)[1]))
    kgsl = "/sys/class/kgsl/kgsl-3d0"

    fs = open(os.path.join(a.out, "system_metrics.csv"), "w", buffering=1)
    fp = open(os.path.join(a.out, "process_metrics.csv"), "w", buffering=1)
    ft = open(os.path.join(a.out, "thermal_metrics.csv"), "w", buffering=1)
    fs.write("timestamp,exp_id,mem_total_kb,mem_available_kb,swap_used_kb,load1,load5,cpu_total_pct,"
             + ",".join(f"cpu{i}_freq_mhz" for i in range(len(cpus)))
             + "," + ",".join(f"{os.path.basename(p)}_max_mhz" for p in policies)
             + ",gpu_busy_pct,gpu_clk_mhz,gpu_temp_c,gpu_thermal_pwrlevel,htp_util,"
             + ",".join(f"cpu{i}_util_pct" for i in range(len(cpus))) + "\n")
    fp.write("timestamp,exp_id,pid,comm,cpu_pct,rss_mb,pss_mb,private_dirty_mb,cmdline\n")
    ft.write("timestamp,exp_id," + ",".join(znames) + "\n")

    # OOM / killed-process watcher via kernel journal (user is in adm group)
    oom = open(os.path.join(a.out, "dmesg_oom.log"), "w", buffering=1)
    jproc = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso",
                              "--grep", "oom|Out of memory|Killed process|killed|kgsl.*fault|fastrpc.*err"],
                             stdout=oom, stderr=subprocess.STDOUT)

    stop = [False]
    def h(*_): stop[0] = True
    signal.signal(signal.SIGTERM, h); signal.signal(signal.SIGINT, h)

    t0 = time.time()
    tot0, idle0 = cpu_times(); p0 = proc_snapshot(); w0 = time.time(); c0 = core_times()
    next_t = time.time() + a.interval
    try:
        while not stop[0]:
            time.sleep(max(0, next_t - time.time())); next_t += a.interval
            now = time.time(); ts = f"{now:.3f}"
            tot1, idle1 = cpu_times(); p1 = proc_snapshot(); dt = now - w0; c1 = core_times()
            cpu_pct = 100.0 * (1 - (idle1 - idle0) / max(1, tot1 - tot0))
            m = meminfo(); la = open("/proc/loadavg").read().split()
            freqs = [str(int(read(c, "0")) // 1000) for c in cpus]
            pmax = [str(int(read(p + "/scaling_max_freq", "0")) // 1000) for p in policies]
            gb = (read(kgsl + "/gpu_busy_percentage", "not_available") or "").replace("%", "").strip()
            gc = read(kgsl + "/gpuclk"); gc = str(int(gc) // 1000000) if gc and gc.isdigit() else "not_available"
            gt = read(kgsl + "/temp", "not_available"); tp = read(kgsl + "/thermal_pwrlevel", "not_available")
            fs.write(f"{ts},{a.exp_id},{m['MemTotal']},{m['MemAvailable']},{m['SwapTotal']-m['SwapFree']},"
                     f"{la[0]},{la[1]},{cpu_pct:.1f}," + ",".join(freqs) + "," + ",".join(pmax)
                     + f",{gb},{gc},{gt},{tp},not_available,"
                     + ",".join(f"{100.0 * (1 - (c1[k][1] - c0[k][1]) / max(1, c1[k][0] - c0[k][0])):.1f}" if k in c0 else ""
                                for k in (f"cpu{i}" for i in range(len(cpus)))) + "\n")
            ft.write(f"{ts},{a.exp_id}," + ",".join(read(z + "/temp", "") or "" for z in zones) + "\n")
            for pid, (comm, ticks, rss) in p1.items():
                prev = p0.get(pid)
                c = 100.0 * (ticks - prev[1]) / CLK / dt if prev and prev[0] == comm else 0.0
                if rss / 1024 >= a.min_rss_mb or c >= a.min_cpu:
                    cl = cmdline(pid).replace('"', "'")
                    pss, pd = smaps(pid)
                    fp.write(f'{ts},{a.exp_id},{pid},{comm},{c:.1f},{rss/1024:.1f},{pss},{pd},"{cl}"\n')
            tot0, idle0, p0, w0, c0 = tot1, idle1, p1, now, c1
            if a.duration and now - t0 >= a.duration:
                break
    finally:
        jproc.terminate()
        for f in (fs, fp, ft, oom): f.close()

if __name__ == "__main__":
    main()
