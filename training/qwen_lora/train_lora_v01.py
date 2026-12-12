#!/usr/bin/env python3
"""Qwen2.5-1.5B-Instruct LoRA — v0.1 형식(문서/16, D-102·D-105). 팀 공용 `train_lora.py`(팀 공유 Qwen 실험 자료, 11-19)의 복사본.

원본에서 바꾼 것만:
  · 평가(evaluate): `type` 대신 v0.1의 `read`·`act`(other면 `agenda`까지)가 맞으면 정답. say는 맞추지 않고 §4 길이만 본다.
    추가로 act 정확도, offtopic→return 재현, 말하지 말아야 할 때 말한 수를 같이 적는다.
  · 생성 길이: max_new_tokens 24 → 96 (say 문장 때문)
  · --base 옵션 (기본 Qwen/Qwen2.5-1.5B-Instruct), 로그에 토큰 길이 분포
  · --check-len: 학습 없이 토큰 길이만 세고 끝낸다 (max_len 1024가 충분한지)
그대로 둔 것: 데이터·프롬프트·출력 형식, LoRA r16·alpha32·dropout0.05·대상 모듈, lr 2e-4 cosine warmup 10%, batch 4×accum 2,
  4 epoch, max_len 1024, seed 42, 답(JSON)에만 loss, epoch마다 val 생성 정확도로 가장 좋은 adapter 저장(같으면 앞 epoch).
usage:
  python train_lora_v01.py --train train.jsonl --val val.jsonl --out out/lora_v01
"""
import argparse, collections, json, os, random, time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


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
    act_ok = 0; ret = [0, 0]; spoke = [0, 0]; long_say = 0
    for ex in rows:
        prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        gold = json.loads(ex["messages"][-1]["content"])
        try:
            pred = json.loads(text)
        except Exception:
            pred = {}
        hit = pred.get("read") == gold["read"] and pred.get("act") == gold["act"] and (gold["read"] != "other" or pred.get("agenda") == gold.get("agenda"))
        act_ok += pred.get("act") == gold["act"]
        if gold["act"] == "return":
            ret[1] += 1; ret[0] += pred.get("act") == "return"
        else:
            spoke[1] += 1; spoke[0] += pred.get("act") in ("return", "new_agenda")
        long_say += len(pred.get("say") or "") > 40
        ok += hit; tot[gold["read"]] += 1; per[gold["read"]] += hit
        outs.append({"id": ex["id"], "gold": gold, "pred": text, "hit": bool(hit)})
    model.train()
    extra = {"act_acc": round(act_ok / len(rows), 3), "return_recall": f"{ret[0]}/{ret[1]}", "spoke_wrong": f"{spoke[0]}/{spoke[1]}", "say_over40": long_say}
    return ok / len(rows), {k: f"{per[k]}/{tot[k]}" for k in tot}, outs, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--out", default="out/lora_v01")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--grad_accum", type=int, default=2); ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--check-len", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_rows, val_rows = load(a.train), load(a.val)
    if a.check_len:
        L = sorted(len(encode(tok, ex, 10 ** 9)[0]) for ex in train_rows + val_rows)
        print(f"토큰 길이 {len(L)}개: 중위 {L[len(L) // 2]} · p95 {L[int(len(L) * .95)]} · 최대 {L[-1]} · {a.max_len} 넘는 것 {sum(x > a.max_len for x in L)}", flush=True)
        return
    assert torch.cuda.is_available(), "CUDA GPU not found"
    dev = "cuda"; bf16 = torch.cuda.is_bf16_supported()
    print("GPU:", torch.cuda.get_device_name(0), "| bf16" if bf16 else "| fp16 autocast", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16 if bf16 else torch.float32).to(dev)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    data = [encode(tok, ex, a.max_len) for ex in train_rows]
    lens = sorted(len(x[0]) for x in data)
    print("train", len(data), "val", len(val_rows), "tokens median", lens[len(lens) // 2], "max", lens[-1], flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * ((len(data) + a.bs - 1) // a.bs) // a.grad_accum
    sch = get_cosine_schedule_with_warmup(opt, max(1, int(0.1 * steps)), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=not bf16)
    acc0, per0, _, ex0 = evaluate(model, tok, val_rows, dev); print(f"epoch 0 (base) val acc {acc0:.3f} {per0} {ex0}", flush=True)
    log = [{"epoch": 0, "val_acc": acc0, "per": per0, **ex0}]; best = -1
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
        acc, per, outs, ex = evaluate(model, tok, val_rows, dev)
        print(f"epoch {ep} loss {tl / n:.4f} val acc {acc:.3f} {per} {ex} ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": ep, "train_loss": tl / n, "val_acc": acc, "per": per, **ex})
        if acc > best:  # keep best epoch (ties -> earlier epoch, less overfit)
            best = acc; model.save_pretrained(f"{a.out}/adapter"); tok.save_pretrained(f"{a.out}/adapter")
            json.dump(outs, open(f"{a.out}/val_predictions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            log[-1]["saved"] = True
    json.dump({"args": vars(a), "log": log, "best_val_acc": best}, open(f"{a.out}/train_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("best val acc", best, "-> adapter saved to", f"{a.out}/adapter")


if __name__ == "__main__":
    main()
