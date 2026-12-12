# -*- coding: utf-8 -*-
"""안건 관련도 분류기(D-110, E10 W4 잡음학습 ep2)를 보드용 ONNX로 (11-25, 사용자: 보드에 분류기 올려 전체 파이프라인).

  python3 training/classifier/export_onnx.py export        → 데이터/모델/e10b_W4_noise10_ep2/onnx/{model.onnx, model_int8.onnx, tokenizer.json}
  python3 training/classifier/export_onnx.py check [N]     → dev 창(깨끗·잡음 10%)에서 torch · ONNX fp32 · ONNX int8 확률 비교 + Macro F1 (맥 전용 정답)

보드와 같은 방식으로 토큰화한다: `tokenizers` 라이브러리 + tokenizer.json, (안건, 창) 쌍, 512토큰에서 창 쪽만 자름(학습 collate와 같음).
출력은 logits [batch, 2] — 관련 확률 = softmax[:, 1].
"""
import json, os, sys, time
import numpy as np

CKPT = '데이터/모델/e10b_W4_noise10_ep2'
OUT = f'{CKPT}/onnx'


def board_tokenizer():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f'{CKPT}/tokenizer.json')
    tk.enable_truncation(max_length=512, strategy='only_second')
    tk.no_padding()
    return tk


def encode(tk, agenda, window):
    e = tk.encode(agenda, window)
    return np.array([e.ids], dtype=np.int64), np.array([e.attention_mask], dtype=np.int64)


def cmd_export():
    import torch
    from transformers import AutoModelForSequenceClassification
    os.makedirs(OUT, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT).eval()
    tk = board_tokenizer()
    ids, att = encode(tk, '안건 예시', 'A: 안녕하세요\nB: 네')
    torch.onnx.export(model, (torch.tensor(ids), torch.tensor(att)), f'{OUT}/model.onnx',
                      input_names=['input_ids', 'attention_mask'], output_names=['logits'],
                      dynamic_axes={'input_ids': {0: 'b', 1: 's'}, 'attention_mask': {0: 'b', 1: 's'}, 'logits': {0: 'b'}},
                      opset_version=17, dynamo=False)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(f'{OUT}/model.onnx', f'{OUT}/model_int8.onnx', weight_type=QuantType.QInt8)
    import shutil
    shutil.copy(f'{CKPT}/tokenizer.json', f'{OUT}/tokenizer.json')
    for f in ('model.onnx', 'model_int8.onnx'):
        print(f, f'{os.path.getsize(f"{OUT}/{f}") / 1e6:.0f}MB')


def cmd_check(n):
    import torch, onnxruntime as ort
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import score_e10b as S
    G = S.gold()
    tk = board_tokenizer(); hf = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(CKPT).eval()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = {k: ort.InferenceSession(f'{OUT}/{f}', so, providers=['CPUExecutionProvider']) for k, f in (('fp32', 'model.onnx'), ('int8', 'model_int8.onnx'))}
    sm = lambda z: np.exp(z[:, 1]) / np.exp(z).sum(1)
    for name, path in (('깨끗', '데이터/e10b/W4/dev_in.jsonl'), ('잡음 10%', '데이터/e10b/W4/dev_in_noisy10.jsonl')):
        rows = [json.loads(l) for l in open(path, encoding='utf-8')][:n or None]
        P = {'torch': [], 'fp32': [], 'int8': []}; tok_same = 0; t_int8 = []
        with torch.no_grad():
            for r in rows:
                ids, att = encode(tk, r['agenda'], r['window'])
                h = hf(r['agenda'], r['window'], truncation='only_second', max_length=512)['input_ids']
                tok_same += h == ids[0].tolist()
                P['torch'].append(float(torch.softmax(model(input_ids=torch.tensor(ids), attention_mask=torch.tensor(att)).logits, -1)[0, 1]))
                P['fp32'].append(float(sm(sess['fp32'].run(None, {'input_ids': ids, 'attention_mask': att})[0])[0]))
                t0 = time.time(); z = sess['int8'].run(None, {'input_ids': ids, 'attention_mask': att})[0]; t_int8.append(time.time() - t0)
                P['int8'].append(float(sm(z)[0]))
        print(f'\n[{name}] {len(rows)}창 · 토큰화가 학습 때와 같음 {tok_same}/{len(rows)} · int8 맥 CPU 창당 중위 {np.median(t_int8) * 1000:.0f}ms')
        for k in ('fp32', 'int8'):
            d = np.abs(np.array(P[k]) - np.array(P['torch']))
            flip = sum((a > 0.5) != (b > 0.5) for a, b in zip(P[k], P['torch']))
            print(f'  {k}: torch와 확률 차 최대 {d.max():.4f} 평균 {d.mean():.4f} · 0.5 기준 판정이 바뀐 창 {flip}')
        for k, v in P.items():
            pr = {r['id']: int(p > 0.5) for r, p in zip(rows, v)}
            m = S.metrics([(G[i]['label'], pr[i]) for i in pr if i in G])
            print(f'  {k:5s} Macro F1 {m["macro_f1"]:.3f} · 무관 정밀 {m["unrel_p"]:.2f} 재현 {m["unrel_r"]:.2f}')


if __name__ == '__main__':
    if sys.argv[1] == 'export':
        cmd_export()
    else:
        cmd_check(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
