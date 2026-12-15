#!/usr/bin/env python3
"""안건 관련도 분류기(D-110, klue/roberta-base 잡음학습 W4 ep2)를 보드 NPU(QNN HTP)용 TFLite로 (11-25, 사용자: 분류기는 NPU).
팀 공용 KoELECTRA 변환(~/rubik-model-collision/src/convert_koelectra.py)과 같은 방식 — 보드의 팀 공용 .venv-convert로 실행만 한다.

  cd ~/meeting_ai/분류기 && ~/rubik-model-collision/.venv-convert/bin/python convert_tflite.py [--act int8|int16] [--mask-min -15] [--tag 이름]
  1차(11-25): 전부 int8 → 정확도 무너짐(dev Macro F1 0.898 → 0.477, fp32 TFLite는 torch와 같음). 원인 후보: 어텐션 마스크(−10000)와
  BERT 활성값 튐이 int8 눈금을 거칠게 만듦 → --mask-min(마스크 아래쪽을 잘라 −15로; exp(−15)≈3e−7이라 결과는 그대로) ·
  --act int16(A16W8: 가중치 int8, 활성값 int16 — HTP 지원)
입력 ckpt/(PyTorch 체크포인트) · rep.jsonl(보정용 학습 창 300개, LLM 라벨 데이터, 라벨 안 씀)
출력 tflite/cls_seq192_fp32.tflite, tflite/cls_seq192_int8.tflite (int32 입력 3개: input_ids, attention_mask, position_ids)
길이 192 고정(W4 dev 창의 99.9%가 들어감). position_ids를 입력으로 받아 그래프 안 누적합(cumsum)을 없앤다.
"""
import json, os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import argparse
import numpy as np
import tensorflow as tf
from transformers import TFRobertaForSequenceClassification
from transformers.models.roberta import modeling_tf_roberta as MR
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--act", default="int8", choices=["int8", "int16"])
ap.add_argument("--mask-min", type=float, default=None, help="어텐션 마스크(더하는 값)의 아래 한계, 예 -15")
ap.add_argument("--tag", default="")
ap.add_argument("--no-fp32", action="store_true")
ap.add_argument("--mask-float", action="store_true", help="attention_mask를 float32 입력으로 — int16 양자화가 CAST를 못 다뤄서(11-25)")
A = ap.parse_args()
if A.mask_min is not None:                                  # 어텐션 점수에 더하는 마스크를 [mask_min, 0]으로 자른다
    _orig = MR.TFRobertaSelfAttention.call
    def _call(self, hidden_states, attention_mask, *args, **kwargs):
        if attention_mask is not None:
            attention_mask = tf.maximum(attention_mask, A.mask_min)
        return _orig(self, hidden_states, attention_mask, *args, **kwargs)
    MR.TFRobertaSelfAttention.call = _call
TAG = A.tag or (A.act + ("" if A.mask_min is None else f"_mask{int(A.mask_min)}") + ("_mf" if A.mask_float else ""))
MDT = tf.float32 if A.mask_float else tf.int32

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT, OUT, SEQ, PAD = f"{HERE}/ckpt", f"{HERE}/tflite", 192, 1
os.makedirs(OUT, exist_ok=True)


def encoder():
    tk = Tokenizer.from_file(f"{CKPT}/tokenizer.json")
    tk.enable_truncation(max_length=SEQ, strategy="only_second"); tk.no_padding()
    return tk


def encode(tk, agenda, window):
    e = tk.encode(agenda, window); n = len(e.ids)
    ids = np.full((1, SEQ), PAD, np.int32); att = np.zeros((1, SEQ), np.int32); pos = np.full((1, SEQ), PAD, np.int32)
    ids[0, :n] = e.ids; att[0, :n] = 1; pos[0, :n] = np.arange(PAD + 1, PAD + 1 + n)
    return ids, att, pos


tk = encoder()
model = TFRobertaForSequenceClassification.from_pretrained(CKPT, from_pt=True)


@tf.function(input_signature=[tf.TensorSpec([1, SEQ], tf.int32, name="input_ids"),
                              tf.TensorSpec([1, SEQ], MDT, name="attention_mask"),
                              tf.TensorSpec([1, SEQ], tf.int32, name="position_ids")])
def serve(input_ids, attention_mask, position_ids):
    return {"logits": model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            token_type_ids=tf.zeros_like(input_ids), training=False).logits}


cf = serve.get_concrete_function()
if not A.no_fp32:
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], model)
    open(f"{OUT}/cls_seq192_fp32{'' if A.mask_min is None else f'_mask{int(A.mask_min)}'}.tflite", "wb").write(conv.convert())
    print("fp32 OK", flush=True)

rep_rows = [json.loads(l) for l in open(f"{HERE}/rep.jsonl", encoding="utf-8")]


def rep():
    for r in rep_rows:
        ids, att, pos = encode(tk, r["agenda"], r["window"])
        yield {"input_ids": ids, "attention_mask": att.astype(np.float32) if A.mask_float else att, "position_ids": pos}


conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
Q = (tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8 if A.act == "int16" else tf.lite.OpsSet.TFLITE_BUILTINS_INT8)
conv.target_spec.supported_ops = [Q]
try:
    open(f"{OUT}/cls_seq192_{TAG}.tflite", "wb").write(conv.convert()); print(f"{TAG} (full integer) OK", flush=True)
except Exception as e:
    print(f"{TAG} full-integer failed, float fallback:", repr(e)[:300], flush=True)
    conv.target_spec.supported_ops = [Q, tf.lite.OpsSet.TFLITE_BUILTINS]
    open(f"{OUT}/cls_seq192_{TAG}.tflite", "wb").write(conv.convert()); print(f"{TAG} with float fallback OK", flush=True)

# 확인용: TF 원본 확률(창 20개) — TFLite와 맞대 본다
ref = []
for r in rep_rows[:20]:
    ids, att, pos = encode(tk, r["agenda"], r["window"])
    z = serve(tf.constant(ids), tf.constant(att.astype(np.float32) if A.mask_float else att), tf.constant(pos))["logits"].numpy()[0]
    ref.append(float(np.exp(z[1]) / np.exp(z).sum()))
json.dump(ref, open(f"{OUT}/ref_tf_p_rel_rep20_{TAG}.json", "w"))
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(f"{OUT}/{f}"))
