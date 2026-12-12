#!/usr/bin/env python3
"""E8 package stateful test (stateful_sequences.jsonl, legacy designed sequences): run the UNMODIFIED package
run_stateful_tests.py (closed_loop / teacher_forced) against llama-server started here (existing binary, port 8096)."""
import importlib.util, os, subprocess, sys
HOME = os.path.expanduser("~"); E = f"{HOME}/rubik-model-collision-followup/qwen_eseries"
spec = importlib.util.spec_from_file_location("exp2", f"{HOME}/rubik-model-collision-followup/qwen_format/code/qwen_format_exp2.py")
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
srv = X.Server(f"{E}/results/server_e8_stateful.log"); srv.start(); print("backend", srv.backend, flush=True)
try:
    for win in ("3", "5"):
        for pol in ("closed_loop", "teacher_forced"):
            subprocess.run([sys.executable, f"{E}/pkg/run_stateful_tests.py", "--endpoint", f"http://127.0.0.1:{X.PORT}/v1/chat/completions",
                            "--window", win, "--policy", pol, "--out", f"{E}/results/raw/e8_stateful_w{win}_{pol}.csv"], check=False)
finally:
    srv.stop()
