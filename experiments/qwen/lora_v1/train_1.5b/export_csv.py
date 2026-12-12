#!/usr/bin/env python3
"""Export LoRA train/val (data/*.jsonl) to one Excel-readable CSV for sharing. Contains dev only, no test data.
usage: python export_csv.py   (writes 공유_학습데이터/qwen_lora_학습데이터.csv + system_prompt.txt)"""
import csv, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "공유_학습데이터")


def split_user(text):
    """[헤더] 단위로 나눈다. 다시 이어 붙여 원문과 같은지 main에서 확인한다."""
    parts = re.split(r"^\[([^\]\n]+)\][ \n]?", text, flags=re.M)
    assert parts[0] == "", text
    return [(parts[i], parts[i + 1]) for i in range(1, len(parts), 2)]


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, systems, headers = [], set(), None
    for split in ("train", "val"):
        for l in open(f"{HERE}/data/{split}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            s, u, a = (m["content"] for m in r["messages"])
            systems.add(s)
            secs = split_user(u)
            names = [h for h, _ in secs]
            assert headers in (None, names), names
            headers = names
            ans = json.loads(a)
            assert {"AGENDA_SHIFT": "SHIFT", "OFF_AGENDA": "OFF"}.get(ans["type"], ans["type"]) == r["label"], r["id"]
            rows.append({"split": split, "id": r["id"], "meeting_id": r["meeting_id"], "source": r["source"], "label": r["label"],
                         "answer_agenda_id": "" if ans["agenda_id"] is None else ans["agenda_id"], "answer_json": a,
                         **{h: v.strip() for h, v in secs}, "_u": u})
    assert len(systems) == 1
    # 나눈 칸의 내용이 원문에 그대로 있는지 확인
    for x in rows:
        assert all(x[h] in x["_u"] for h in headers), x["id"]
        del x["_u"]
    cols = ["split", "id", "meeting_id", "source"] + headers + ["label", "answer_agenda_id", "answer_json"]
    with open(f"{OUT}/qwen_lora_학습데이터.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    open(f"{OUT}/system_prompt.txt", "w", encoding="utf-8-sig").write(systems.pop() + "\n")
    print(cols, len(rows))


if __name__ == "__main__":
    main()
