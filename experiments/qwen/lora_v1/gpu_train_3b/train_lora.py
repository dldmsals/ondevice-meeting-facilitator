#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen2.5-3B-Instruct (same recipe as the 1.5B v1 run) for the 4-way drift-type judgement (runs on any CUDA GPU, Windows or Linux).

Loss is computed only on the assistant answer (the short JSON); the prompt part is masked.
After each epoch the adapter is evaluated on val (M06, generation, greedy) and the best epoch's adapter is kept.
usage:
  pip install "torch" "transformers>=4.44" "peft>=0.12" "accelerate"
  python train_lora.py --train data/train.jsonl --val data/val.jsonl --out out/lora_3b_v1 [--base Qwen/Qwen2.5-3B-Instruct --epochs 4 --lr 2e-4 --r 16]"""
import argparse, collections, json, os, random, time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen2.5-3B-Instruct"  # override with --base (1.5B v1 used Qwen/Qwen2.5-1.5B-Instruct)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def encode(tok, ex, max_len):
    prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
    answer = ex["messages"][-1]["content"] + tok.eos_token  # <|im_end|> for Qwen chat
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]; a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[-max_len:]; labels = ([-100] * len(p_ids) + a_ids)[-max_len:]
    return ids, labels


def batches(data, bs, pad_id, shuffle, seed):
    idx = list(range(len(data)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        chunk = [data[j] for j in idx[i:i + bs]]; L = max(len(x[0]) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id); lab = torch.full((len(chunk), L), -100); att = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, (a, b) in enumerate(chunk):  # left padding
            ids[k, L - len(a):] = torch.tensor(a); lab[k, L - len(b):] = torch.tensor(b); att[k, L - len(a):] = 1
        yield ids, lab, att


@torch.no_grad()
def evaluate(model, tok, rows, dev):
    model.eval(); ok = 0; per = collections.Counter(); tot = collections.Counter(); outs = []
    for ex in rows:
        prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        out = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gold = json.loads(ex["messages"][-1]["content"])
        try:
            pred = json.loads(text); hit = pred.get("type") == gold["type"] and (gold["type"] != "AGENDA_SHIFT" or pred.get("agenda_id") == gold["agenda_id"])
        except Exception:
            hit = False
        ok += hit; tot[gold["type"]] += 1; per[gold["type"]] += hit; outs.append({"id": ex["id"], "gold": gold, "pred": text, "hit": bool(hit)})
    model.train()
    return ok / len(rows), {k: f"{per[k]}/{tot[k]}" for k in tot}, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl"); ap.add_argument("--val", default="data/val.jsonl"); ap.add_argument("--out", default="out/lora_3b_v1")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--grad_accum", type=int, default=2); ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
    assert torch.cuda.is_available(), "CUDA GPU not found"
    dev = "cuda"; bf16 = torch.cuda.is_bf16_supported()
    print("BASE:", a.base, "| GPU:", torch.cuda.get_device_name(0), "| bf16" if bf16 else "| fp16 autocast", flush=True)
    tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if bf16 else torch.float32).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    train_rows, val_rows = load(a.train), load(a.val)
    data = [encode(tok, ex, a.max_len) for ex in train_rows]
    print("train", len(data), "val", len(val_rows), "max tokens", max(len(x[0]) for x in data), flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(data) + a.bs - 1) // a.bs) // a.grad_accum
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.1 * steps)), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=not bf16)
    acc0, per0, _ = evaluate(model, tok, val_rows, dev); print(f"epoch 0 (base) val acc {acc0:.3f} {per0}", flush=True)
    log = [{"epoch": 0, "val_acc": acc0, "per": per0}]; best = -1
    model.train()
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); tl = 0; n = 0
        for i, (ids, lab, att) in enumerate(batches(data, a.bs, tok.pad_token_id, True, a.seed + ep)):
            with torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16):
                loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev)).loss / a.grad_accum
            scaler.scale(loss).backward(); tl += loss.item() * a.grad_accum; n += 1
            if (i + 1) % a.grad_accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
        acc, per, outs = evaluate(model, tok, val_rows, dev)
        print(f"epoch {ep} loss {tl / n:.4f} val acc {acc:.3f} {per} ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": ep, "train_loss": tl / n, "val_acc": acc, "per": per})
        if acc > best:  # keep best epoch (ties -> earlier epoch, less overfit)
            best = acc; model.save_pretrained(f"{a.out}/adapter"); tok.save_pretrained(f"{a.out}/adapter")
            json.dump(outs, open(f"{a.out}/val_predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            log[-1]["saved"] = True
    json.dump({"args": vars(a), "log": log, "best_val_acc": best}, open(f"{a.out}/train_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("best val acc", best, "-> adapter saved to", f"{a.out}/adapter")


if __name__ == "__main__":
    main()
