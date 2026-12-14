#!/usr/bin/env python3
"""Convert KoELECTRA-small (+ untrained 4-class head, same seed as the parent study) to full-int8 TFLite at a given
sequence length, into a NEW folder (the parent 128-token model is left untouched).
Speed/memory measurement only - the head is untrained, outputs are meaningless.
Run with the parent project's conversion venv: ~/rubik-model-collision/.venv-convert/bin/python convert_koelectra_seq.py <seq>"""
import json, os, sys
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
from transformers import TFElectraForSequenceClassification

HOME = os.path.expanduser("~")
sys.path.insert(0, f"{HOME}/rubik-model-collision-followup/src")
from wordpiece import WordPiece

SEQ = int(sys.argv[1])
NAME = "monologg/koelectra-small-v3-discriminator"
OUT = f"{HOME}/rubik-model-collision-followup/models/koelectra_seq{SEQ}"
os.makedirs(OUT, exist_ok=True)
wp = WordPiece(f"{HOME}/rubik-model-collision/models/koelectra/vocab.txt")
items = json.load(open(f"{HOME}/rubik-model-collision/data/text/koelectra_inputs.json", encoding="utf-8"))["items"]
# longer calibration texts: concatenate consecutive items so that inputs actually fill the longer sequence
texts = [" ".join(it["text"] for it in items[i:i + max(1, SEQ // 110)]) for i in range(0, len(items))]
tf.random.set_seed(0)
model = TFElectraForSequenceClassification.from_pretrained(NAME, from_pt=True, num_labels=4)


@tf.function(input_signature=[tf.TensorSpec([1, SEQ], tf.int32, name="input_ids"), tf.TensorSpec([1, SEQ], tf.int32, name="attention_mask")])
def serve(input_ids, attention_mask):
    return {"logits": model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=tf.zeros_like(input_ids), training=False).logits}


def rep():
    for t in texts:
        ids, mask, _ = wp.encode(t, SEQ)
        yield {"input_ids": np.array([ids], np.int32), "attention_mask": np.array([mask], np.int32)}


conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
p = f"{OUT}/koelectra_small_seq{SEQ}_int8.tflite"
open(p, "wb").write(conv.convert())
lens = [wp.encode(t, 10 ** 6)[2] for t in texts[:20]]
print(json.dumps({"seq": SEQ, "file": p, "bytes": os.path.getsize(p), "calib_text_tokens_first20": lens}))
