#!/usr/bin/env python3
"""Write the config file for one E stage, varying ONE factor from the current base (winner of earlier stages).
usage: python gen_cfg.py <stage> <out.json> [key=value ...]   (key=value overrides the base, e.g. mode=four format=verbose)
Stages follow EXPERIMENT_PLAN.md: E2 format, E3 agenda style, E4 window, E5 winner vs adaptive, E6 time style, E7 response style x task."""
import json, sys

stage, out = sys.argv[1], sys.argv[2]
base = {"mode": "four", "task": "semantic", "format": "compact", "agenda_style": "title_only", "window": "3",
        "time_style": "none", "response_style": "json_object"}
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); base[k] = v


def c(name, **kw):
    d = dict(base); d.update(kw); d["name"] = name; return d


if stage == "E2":
    C = [c(f"E2_{f}", format=f, window="3", agenda_style="title_only", time_style="none") for f in ("compact", "verbose", "json")]
elif stage == "E3":
    C = [c(f"E3_{a}", agenda_style=a) for a in ("id_only", "title_only", "title_desc")]
elif stage == "E4":
    C = [c(f"E4_N{n}", window=str(n)) for n in (1, 3, 5, 8)]
elif stage == "E5":
    C = [c(f"E5_N{base['window']}", window=base["window"]), c("E5_adaptive", window="adaptive")]
elif stage == "E6":
    C = [c("E6_T0_semantic", task="semantic", time_style="none")] + \
        [c(f"E6_{t}_combined", task="combined", time_style=t) for t in ("elapsed", "boolean", "raw")]
elif stage == "E7":
    C = [c(f"E7_{r}_{'O1' if t == 'semantic' else 'O2'}", response_style=r, task=t,
           time_style=("none" if t == "semantic" else "elapsed"))
         for t in ("semantic", "combined") for r in ("none", "json_object", "json_schema")]
elif stage == "E9":
    C = [c("E9_final")]
else:
    raise SystemExit("unknown stage")
json.dump(C, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, [x["name"] for x in C])
