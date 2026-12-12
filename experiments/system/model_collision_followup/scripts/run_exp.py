#!/usr/bin/env python3
"""Run one follow-up pipeline experiment from a base config + overrides, with run metadata.
Usage: run_exp.py <exp_id> <group> <base.json> [trial] [json overrides]
Writes logs/<group>/<exp_id>[_tN]/run_meta.json: exact command, config, input checksums, start temperatures,
start MemAvailable, monotonic start/end, exit code. Waits for CPU temperature <= COOL_C (max 300 s) before start."""
import glob, hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def temps():
    out = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        ty = open(f"{z}/type").read().strip()
        if ty.startswith(("cpu", "gpuss", "nspss", "ddr")):
            out[ty] = int(open(f"{z}/temp").read()) / 1000
    return out


def deep_update(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v


def main():
    exp, group, base = sys.argv[1], sys.argv[2], sys.argv[3]
    trial = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    over = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    cfg = json.load(open(base))
    deep_update(cfg, over)
    run_id = f"{exp}_t{trial}" if trial else exp
    out = f"{ROOT}/logs/{group}/{run_id}"
    if os.path.exists(out):
        sys.exit(f"refusing to overwrite {out}")
    os.makedirs(out)
    cfg.update(exp_id=run_id, out=out)
    cfgp = f"{out}/config.json"
    json.dump(cfg, open(cfgp, "w"), indent=1)
    cool_c = float(os.environ.get("COOL_C", 60))
    w0 = time.time()
    while max(v for k, v in temps().items() if k.startswith("cpu")) > cool_c and time.time() - w0 < 300:
        time.sleep(5)
    sha = {}
    for k in ("scenario_wav", "scenario_json"):
        sha[os.path.basename(cfg[k])] = hashlib.sha256(open(cfg[k], "rb").read()).hexdigest()
    cmd = [f"{ROOT}/.venv/bin/python", f"{ROOT}/src/pipeline.py", cfgp]
    meta = {"run_id": run_id, "exp": exp, "group": group, "trial": trial, "command": " ".join(cmd),
            "base_config": base, "overrides": over, "input_sha256": sha, "cooldown_wait_s": round(time.time() - w0, 1),
            "start_temps_c": temps(), "start_mem_available_kb": int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]),
            "t_start_mono": time.monotonic(), "t_start_wall": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(f"{out}/run_meta.json", "w"), indent=1)
    timeout = cfg.get("duration_s", 3600) + 900
    with open(f"{out}/pipeline.stdout.log", "w") as so:
        try:
            rc = subprocess.run(cmd, stdout=so, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    meta.update(exit_code=rc, t_end_mono=time.monotonic(), end_temps_c=temps())
    try:
        meta["process_status"] = json.load(open(f"{out}/status.json"))
    except (OSError, ValueError):
        meta["process_status"] = None
    json.dump(meta, open(f"{out}/run_meta.json", "w"), indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {run_id} rc={rc} status={meta['process_status'] and meta['process_status']['status']}")


if __name__ == "__main__":
    main()
