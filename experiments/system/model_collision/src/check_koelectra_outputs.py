#!/usr/bin/env python3
"""Sanity check: KoELECTRA TFLite logits (HTP int8 / CPU int8 / CPU fp32) vs. the TF reference logits."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import tflite_qnn as T
from wordpiece import WordPiece

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
it = json.load(open(f"{ROOT}/data/text/koelectra_inputs.json", encoding="utf-8"))["items"][0]
ids, mask, _ = WordPiece(f"{ROOT}/models/koelectra/vocab.txt").encode(it["text"])
ref = np.load(f"{ROOT}/models/koelectra/reference_logits_item0.npy")
print("reference", np.round(ref, 4), flush=True)
for be, f in (("htp", "int8"), ("cpu", "int8"), ("cpu", "fp32")):
    m = T.Model(f"{ROOT}/models/koelectra/koelectra_small_seq128_{f}.tflite", be)
    for i, inp in enumerate(m.inputs):
        m.set_input(i, np.array([mask if "mask" in inp["name"] else ids], np.int32))
    m.invoke()
    print(be, f, np.round(m.get_output(0), 4), flush=True)
os._exit(0)
