#!/usr/bin/env python3
"""Build LoRA SFT data (PC only; uses answer keys, output goes to Colab for training, never to the board).

Inputs are the EXACT messages the board sent with the Q final config (FINAL_TOK120: system v1 + user prompt, 120-token
window), so training matches inference. Target = the short JSON the grammar allows.
Split (meeting-level, test untouched):
  train : dev cases of M01-M05 + dev replay calls M01/M02 (q6_replay, FINAL_TOK120; current agenda as it was in the prompt)
  val   : dev cases of M06 (unseen domain, for epoch choice / sanity)
  test  : test 80 (M07-M10) + replay M07/M08  -> evaluated on the board after training, never used here
usage: python build_lora_data.py   (writes qwen_lora/data/{train,val}.jsonl + data_summary.json)"""
import collections, csv, json, os

Q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen_format")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TYPE = {"SHIFT": "AGENDA_SHIFT", "OFF": "OFF_AGENDA", "SOCIAL": "SOCIAL", "CURRENT": "CURRENT"}
VAL_MEETINGS = {"M06"}


def target(label, aid):
    return json.dumps({"type": TYPE[label], "agenda_id": aid if label == "SHIFT" else None}, ensure_ascii=False, separators=(",", ":"))


def main():
    os.makedirs(OUT, exist_ok=True)
    key = {r["sample_id"]: r for r in csv.DictReader(open(f"{Q}/answer_key_LOCAL_ONLY/qwen_answer_key_dev.csv", encoding="utf-8-sig"))}
    train, val = [], []
    for l in open(f"{Q}/results_v2/raw/q5_dev_cache.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["condition"] != "FINAL_TOK120":
            continue
        k = key[r["sample_id"]]; lab = k["gold_label"]; aid = int(k["gold_agenda_id"]) if k["gold_agenda_id"] else None
        ex = {"id": r["sample_id"], "meeting_id": r["meeting_id"], "source": "dev_case", "label": lab,
              "messages": r["messages"] + [{"role": "assistant", "content": target(lab, aid)}]}
        (val if r["meeting_id"] in VAL_MEETINGS else train).append(ex)
    # dev replay calls (closed loop of the Q final run): label relative to the agenda the prompt actually carried
    for l in open(f"{Q}/results_v2/raw/q6_replay.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["condition"] != "FINAL_TOK120" or not r["called"] or r["meeting_id"] not in ("M01", "M02"):
            continue
        kk = {int(x["turn_id"]): x for x in csv.DictReader(open(f"{Q}/answer_key_LOCAL_ONLY/full_replay/meeting_full_{r['meeting_id']}_key.csv", encoding="utf-8-sig"))}
        g = kk[r["turn_id"]]; cur = r["agenda_before"]
        if g["gold_state"] == "OFF":
            lab, aid = "OFF", None
        elif g["gold_state"] == "SOCIAL":
            lab, aid = "SOCIAL", None
        elif int(g["gold_agenda_id"]) == cur:
            lab, aid = "CURRENT", None
        else:
            lab, aid = "SHIFT", int(g["gold_agenda_id"])
        train.append({"id": f"{r['meeting_id']}_t{r['turn_id']}", "meeting_id": r["meeting_id"], "source": "dev_replay", "label": lab,
                      "messages": r["messages"] + [{"role": "assistant", "content": target(lab, aid)}]})
    for name, rows in (("train", train), ("val", val)):
        with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    summ = {n: {"n": len(rows), "labels": dict(collections.Counter(x["label"] for x in rows)),
                "sources": dict(collections.Counter(x["source"] for x in rows)), "meetings": sorted({x["meeting_id"] for x in rows})}
            for n, rows in (("train", train), ("val", val))}
    summ["test_untouched"] = "test 80 (M07-M10) + replay M07/M08: evaluated on the board only after training"
    json.dump(summ, open(f"{OUT}/data_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
