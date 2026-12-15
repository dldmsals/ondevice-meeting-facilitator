# -*- coding: utf-8 -*-
"""보드 NPU(QNN HTP)용 안건 관련도 분류기 — TFLite int8(convert_tflite.py) + 팀 공용 tflite_qnn.py(시스템 TFLite C API + QNN delegate) — 11-25.

  모듈:  from cls_npu import RelevanceNPU;  r = RelevanceNPU(경로, 'htp');  r.p_rel(안건 글, 창)  → (관련 확률, 토큰 수)
  dev:   ~/meeting_ai/venv/bin/python cls_npu.py dev <dev_in.jsonl> <out.jsonl> [--backend htp|cpu] [--model tflite/cls_seq192_int8.tflite] [--n N]
         (라벨 없는 입력 → {id, p_rel, ms}. 채점은 맥에서)
입력 만드는 법은 convert_tflite.py와 같다: 192토큰 고정, 창 쪽만 자름, 남는 자리는 pad(1), position_ids = 2..n+1.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser('~/rubik-model-collision/src'))     # 팀 공용 코드 — 가져다 실행만 한다
HERE = os.path.dirname(os.path.abspath(__file__))
SEQ, PAD = 192, 1


class RelevanceNPU:
    def __init__(self, model=None, backend='htp', threads=2, tok_dir=None):
        import tflite_qnn as T
        from tokenizers import Tokenizer
        self.m = T.Model(model or f'{HERE}/tflite/cls_seq192_int8.tflite', backend, threads=threads)
        self.label = T.backend_label(self.m)
        self.order = {i['name']: k for k, i in enumerate(self.m.inputs)}
        self.tk = Tokenizer.from_file(os.path.join(tok_dir or f'{HERE}/ckpt', 'tokenizer.json'))
        self.tk.enable_truncation(max_length=SEQ, strategy='only_second'); self.tk.no_padding()

    def _slot(self, key):
        for name, k in self.order.items():
            if key in name:
                return k
        raise KeyError(key)

    def p_rel(self, agenda, window):
        e = self.tk.encode(agenda, window); n = len(e.ids)
        ids = np.full((1, SEQ), PAD, np.int32); att = np.zeros((1, SEQ), np.int32); pos = np.full((1, SEQ), PAD, np.int32)
        ids[0, :n] = e.ids; att[0, :n] = 1; pos[0, :n] = np.arange(PAD + 1, PAD + 1 + n)
        for key, arr in (('input_ids', ids), ('attention_mask', att), ('position_ids', pos)):
            k = self._slot(key)
            self.m.set_input(k, arr.astype(self.m.inputs[k]['dtype']))           # 마스크가 float32인 모델(--mask-float)도
        self.m.invoke()
        z = self.m.get_output(0).reshape(-1).astype(np.float64)
        z = np.exp(z - z.max())
        return float(z[1] / z.sum()), n


def cmd_dev(src, dst, backend, model, n):
    t0 = time.time(); R = RelevanceNPU(model, backend); load = time.time() - t0
    rows = [json.loads(l) for l in open(src, encoding='utf-8')][:n or None]
    T = []
    with open(dst, 'w', encoding='utf-8') as f:
        for r in rows:
            t = time.time(); p, _ = R.p_rel(r['agenda'], r['window']); ms = (time.time() - t) * 1000; T.append(ms)
            f.write(json.dumps({'id': r['id'], 'p_rel': round(p, 5), 'ms': round(ms, 1)}) + '\n')
    print(f'{R.label} · 불러오기 {load:.1f}초 · {len(rows)}창 · 창당 중위 {np.median(T):.1f}ms p90 {np.percentile(T, 90):.1f}ms → {dst}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    if a[0] == 'dev':
        cmd_dev(a[1], a[2], opt('--backend', 'htp'), opt('--model', None), int(opt('--n', 0)))
