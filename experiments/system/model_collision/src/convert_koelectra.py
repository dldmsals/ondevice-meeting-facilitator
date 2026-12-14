#!/usr/bin/env python3
"""Convert monologg/koelectra-small-v3-discriminator + untrained 4-class head to TFLite (seq 128):
float32 and full-integer (int8 weights/activations, int32 token inputs) for the QNN HTP delegate.
Run inside .venv-convert (tensorflow, tf-keras, transformers<5, torch)."""
import json, os, sys
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
from transformers import ElectraTokenizer, TFElectraForSequenceClassification

sys.path.insert(0, os.path.dirname(__file__))
from wordpiece import WordPiece

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "monologg/koelectra-small-v3-discriminator"
SEQ = 128
OUT = f"{ROOT}/models/koelectra"
os.makedirs(OUT, exist_ok=True)

tok = ElectraTokenizer.from_pretrained(NAME)
tok.save_pretrained(OUT)
items = json.load(open(f"{ROOT}/data/text/koelectra_inputs.json", encoding="utf-8"))["items"]

# 1) check the dependency-free tokenizer against the HF tokenizer
wp = WordPiece(f"{OUT}/vocab.txt")
mism, lens = 0, []
for it in items:
    hf = tok(it["text"], max_length=SEQ, truncation=True, padding="max_length")["input_ids"]
    ids, _, n = wp.encode(it["text"], SEQ)
    mism += hf != ids; lens.append(n)
print(f"tokenizer mismatches: {mism}/{len(items)}; token count min/mean/max: {min(lens)}/{np.mean(lens):.1f}/{max(lens)}")

# 2) model with untrained (randomly initialised, fixed seed) classification head
tf.random.set_seed(0)
model = TFElectraForSequenceClassification.from_pretrained(NAME, from_pt=True, num_labels=4)


@tf.function(input_signature=[tf.TensorSpec([1, SEQ], tf.int32, name="input_ids"),
                              tf.TensorSpec([1, SEQ], tf.int32, name="attention_mask")])
def serve(input_ids, attention_mask):
    return {"logits": model(input_ids=input_ids, attention_mask=attention_mask,
                            token_type_ids=tf.zeros_like(input_ids), training=False).logits}


cf = serve.get_concrete_function()
conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], model)
open(f"{OUT}/koelectra_small_seq128_fp32.tflite", "wb").write(conv.convert())


def rep():
    for it in items:
        ids, mask, _ = wp.encode(it["text"], SEQ)
        yield {"input_ids": np.array([ids], np.int32), "attention_mask": np.array([mask], np.int32)}


conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
try:
    open(f"{OUT}/koelectra_small_seq128_int8.tflite", "wb").write(conv.convert())
    print("int8 (full integer) OK")
except Exception as e:
    print("full-int8 failed, retrying with float fallback ops:", repr(e)[:300])
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
    open(f"{OUT}/koelectra_small_seq128_int8.tflite", "wb").write(conv.convert())
    print("int8 with float fallback OK")

# 3) reference logits for a sanity check of the TFLite models
ids, mask, _ = wp.encode(items[0]["text"], SEQ)
ref = serve(tf.constant([ids], tf.int32), tf.constant([mask], tf.int32))["logits"].numpy()
np.save(f"{OUT}/reference_logits_item0.npy", ref)
print("reference logits item0:", ref)
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(f"{OUT}/{f}"))
