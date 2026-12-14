#!/usr/bin/env python3
"""Build the Korean STT evaluation set on the board (16 kHz mono wav + reference text).
  clean : 100 utterances drawn at random (seed 42) from the Zeroth-Korean test split (read speech, CC BY 4.0)
  room  : 'single' utterances of scenario_B (same Zeroth sentences rendered in a simulated room,
          RT60 0.3 s, noise about 25 dB below speech), mic channel 0, cut with 0.2 s padding.
          'overlap' and 'rapid' are left out (no single reference per segment), 'long' has no reference text at all.
Output: ~/stt_eval/set/{clean,room}/<id>.wav and ~/stt_eval/set/refs.jsonl
Run with ~/rubik-model-collision/.venv/bin/python (pyarrow). Audio is decoded with ffmpeg."""
import json, os, random, subprocess, wave

import numpy as np
import pyarrow.parquet as pq

HOME = os.path.expanduser("~")
PARQ = f"{HOME}/rubik-model-collision/data/raw/zeroth_test.parquet"
SCEN = f"{HOME}/rubik-model-collision-followup/data/scenario_B"
OUT = f"{HOME}/stt_eval/set"


def write_wav(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm.astype(np.int16).tobytes())


def main():
    os.makedirs(f"{OUT}/clean", exist_ok=True); os.makedirs(f"{OUT}/room", exist_ok=True)
    refs = open(f"{OUT}/refs.jsonl", "w", encoding="utf-8")

    t = pq.read_table(PARQ)
    cols = t.column_names
    text_col = next(c for c in ("text", "sentence", "transcript") if c in cols)
    audio = t.column("audio").to_pylist(); texts = t.column(text_col).to_pylist()
    idx = sorted(random.Random(42).sample(range(len(texts)), 100))
    for i in idx:
        a = audio[i]
        raw = a["bytes"] if isinstance(a, dict) else a
        pcm = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "pipe:1"], input=raw, capture_output=True, check=True).stdout
        uid = f"clean_{i:04d}"
        write_wav(f"{OUT}/clean/{uid}.wav", np.frombuffer(pcm, np.int16))
        refs.write(json.dumps({"id": uid, "set": "clean", "wav": f"clean/{uid}.wav", "text": texts[i],
                               "dur": round(len(pcm) / 2 / 16000, 2)}, ensure_ascii=False) + "\n")
    print(f"clean: {len(idx)} of {len(texts)} rows (columns {cols})")

    meta = json.load(open(f"{SCEN}.json", encoding="utf-8"))
    w = wave.open(f"{SCEN}_4ch.wav"); ch = w.getnchannels(); sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch)[:, 0]
    n = 0
    for e in meta["events"]:
        if e["kind"] != "single":  # 'long' events have no reference text ("(long utterance)", row -1)
            continue
        s, t_end = max(0, int((e["start"] - 0.2) * sr)), min(len(x), int((e["end"] + 0.2) * sr))
        uid = f"room_{e['utterance_id']:03d}"
        write_wav(f"{OUT}/room/{uid}.wav", x[s:t_end])
        refs.write(json.dumps({"id": uid, "set": "room", "wav": f"room/{uid}.wav", "text": e["text"], "kind": e["kind"],
                               "dur": round((t_end - s) / sr, 2)}, ensure_ascii=False) + "\n")
        n += 1
    print(f"room: {n} utterances from {meta['name']} ({meta['room']})")


if __name__ == "__main__":
    main()
