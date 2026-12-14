#!/usr/bin/env python3
"""Recompute CER / speed for every ~/stt_eval/results/<tag>.jsonl, leaving out utterances without a real reference
(scenario 'long' events carry the placeholder text "(long utterance)", row -1).
Also prints a per-set table and writes results/summary_clean.csv.

usage: python summarize.py [tag ...]"""
import glob, json, os, sys

RES = os.path.expanduser("~/stt_eval/results")


def main():
    tags = sys.argv[1:] or sorted(os.path.basename(f)[:-6] for f in glob.glob(f"{RES}/*.jsonl"))
    out = open(f"{RES}/summary_clean.csv", "w", encoding="utf-8")
    out.write("tag,set,n,cer,rtf,mean_sec,worst_utt_cer\n")
    for t in tags:
        rows = [json.loads(l) for l in open(f"{RES}/{t}.jsonl", encoding="utf-8")]
        rows = [r for r in rows if r.get("kind") != "long" and not r["text"].startswith("(")]
        parts = []
        for s in ("clean", "room"):
            g = [r for r in rows if r["set"] == s]
            if not g:
                continue
            e, n = sum(r["edits"] for r in g), sum(r["ref_len"] for r in g)
            sec, dur = sum(r["sec"] for r in g), sum(r["dur"] for r in g)
            worst = max(r["edits"] / max(1, r["ref_len"]) for r in g)
            out.write(f"{t},{s},{len(g)},{e / n:.4f},{sec / dur:.3f},{sec / len(g):.3f},{worst:.3f}\n")
            parts.append(f"{s} CER {e / n:.3f} (n={len(g)}, RTF {sec / dur:.2f})")
        print(f"{t:22s} " + " | ".join(parts))


if __name__ == "__main__":
    main()
