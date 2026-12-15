# -*- coding: utf-8 -*-
"""보드용 안건 관련도 분류기 (D-110 잡음학습 W4 ep2, ONNX int8, CPU onnxruntime) — 11-25.

  모듈:  from cls_board import Relevance;  r = Relevance(dir);  r.p_rel(안건 글, 'A: …\nB: …')   → 관련 확률
  재기:  taskset -c 4-7 ~/meeting_ai/venv/bin/python cls_board.py bench <dev_in.jsonl> [N] [--threads 4]

입력은 학습 때와 같다: (현재 안건 글, 최근 4턴 창) 쌍, 512토큰에서 창 쪽만 자름. 보드에는 numpy·onnxruntime·tokenizers만 필요.
"""
import json, os, sys, time
import numpy as np


class Relevance:
    def __init__(self, d, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(d, 'model_int8.onnx'), so, providers=['CPUExecutionProvider'])
        self.tk = Tokenizer.from_file(os.path.join(d, 'tokenizer.json'))
        self.tk.enable_truncation(max_length=512, strategy='only_second'); self.tk.no_padding()

    def p_rel(self, agenda, window):
        e = self.tk.encode(agenda, window)
        ids = np.array([e.ids], dtype=np.int64); att = np.array([e.attention_mask], dtype=np.int64)
        z = self.sess.run(None, {'input_ids': ids, 'attention_mask': att})[0][0].astype(np.float64)
        z = np.exp(z - z.max())
        return float(z[1] / z.sum()), len(e.ids)


def bench(path, n, threads):
    d = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time(); R = Relevance(d, threads); load = time.time() - t0
    rows = [json.loads(l) for l in open(path, encoding='utf-8')][:n]
    T, L = [], []
    for r in rows:
        t = time.time(); _, nt = R.p_rel(r['agenda'], r['window']); T.append(time.time() - t); L.append(nt)
    T = np.array(T) * 1000
    print(f'불러오기 {load:.1f}초 · 창 {len(rows)}개 · 토큰 중위 {int(np.median(L))} · 창당 중위 {np.median(T):.0f}ms p90 {np.percentile(T, 90):.0f}ms (스레드 {threads})', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    th = int(a[a.index('--threads') + 1]) if '--threads' in a else 4
    if a[0] == 'bench':
        bench(a[1], int(a[2]) if len(a) > 2 and not a[2].startswith('--') else 60, th)
