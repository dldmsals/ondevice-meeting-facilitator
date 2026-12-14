#!/usr/bin/env python3
"""Build data/audio/korean_meeting_{30,60}s.wav (16 kHz mono PCM16) from the Zeroth-Korean test parquet.
Read-speech utterances (rows 0, 37, 74, ...) are concatenated with 0.4 s gaps and cut to the exact length.
This is the code that produced the files used in the experiments (it was first run inline)."""
import json, os, subprocess
import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = pq.read_table(f"{ROOT}/data/raw/zeroth_test.parquet").to_pylist()


def dec(b):
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000",
                                         "pipe:1"], input=b, capture_output=True, check=True).stdout, dtype=np.int16)


gap = np.zeros(int(0.4 * 16000), np.int16)
for target, name in ((30, "korean_meeting_30s"), (60, "korean_meeting_60s")):
    pcm, used, i = [], [], 0
    while sum(len(x) for x in pcm) < target * 16000:
        idx = (i * 37) % len(t)
        pcm += [dec(t[idx]["audio"]["bytes"]), gap]
        used.append({"row": idx, "text": t[idx]["text"]}); i += 1
    y = np.concatenate(pcm)[:target * 16000]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
                    "-c:a", "pcm_s16le", f"{ROOT}/data/audio/{name}.wav"], input=y.tobytes(), check=True)
    json.dump({"source": "Bingsu/zeroth-korean test split (Zeroth-Korean, CC BY 4.0), HF parquet test-00000-of-00001",
               "note": "read speech utterances concatenated with 0.4 s gaps, cut to exact length; not a real meeting",
               "rows": used}, open(f"{ROOT}/data/audio/{name}.json", "w"), ensure_ascii=False, indent=1)
    print(name, len(used), "utterances")
