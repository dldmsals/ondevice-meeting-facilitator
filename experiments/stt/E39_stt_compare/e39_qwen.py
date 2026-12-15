# -*- coding: utf-8 -*-
"""E39 M3 — Qwen3-ASR-0.6B를 보드 CPU에서 rec3 61조각에 그대로 (12-06).

언어 = 한국어 지정, 배경 글 없음(사용자: 안건 키워드 점수는 필요 없다). 데모 서비스와 따로 만든 가상환경(venv_qwenasr)에서.
조각·채점은 다른 방법과 같다(e39_run.cuts → 맥 e39_score.py). 글자는 보드 E39 폴더와 맥 전용 폴더에만.

  ~/meeting_ai/venv_qwenasr/bin/python e39_qwen.py --model ~/meeting_ai/모델/Qwen3-ASR-0.6B --out 결과/m3_qwen.jsonl [--threads 4] [--dtype float32|bfloat16] [--limit 5]
"""
import argparse, json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cuts(session, ch=1):
    t0 = json.load(open(os.path.join(session, 'audio.json')))['start_ms']
    pcm = np.fromfile(os.path.join(session, 'audio.pcm'), np.int16).reshape(-1, 2)[:, ch].astype(np.float32) / 32768
    L = [json.loads(l) for l in open(os.path.join(session, 'stt_sv_cut.jsonl'), encoding='utf-8', errors='surrogateescape') if l.strip()]
    for u in L:
        yield u['start_ms'], u['end_ms'], pcm[(u['start_ms'] - t0) * 16:(u['end_ms'] - t0) * 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', default=os.path.expanduser('~/stt_live/sessions/rec3_1119a'))
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--dtype', default='float32')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from qwen_asr import Qwen3ASRModel
    t = time.time()
    model = Qwen3ASRModel.from_pretrained(a.model, dtype=getattr(torch, a.dtype), device_map='cpu',
                                          max_inference_batch_size=1, max_new_tokens=256)
    print(f'불러옴 {time.time() - t:.1f}초 · {a.dtype} · 스레드 {a.threads}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tm, dur = [], []
    with open(a.out, 'w', encoding='utf-8') as f:
        for k, (s, e, x) in enumerate(cuts(a.session)):
            if a.limit and k >= a.limit:
                break
            t = time.time()
            with torch.inference_mode():
                r = model.transcribe(audio=(x, 16000), language='Korean')
            dt = time.time() - t
            tm.append(dt); dur.append(len(x) / 16000)
            f.write(json.dumps({'start_ms': s, 'end_ms': e, 'text': (r[0].text or '').strip(), 'sec': round(dt, 3)}, ensure_ascii=False) + '\n')
            f.flush()
            print(f'  {k + 1:02d} 소리 {dur[-1]:.1f}초 → {dt:.1f}초', flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f'M3: 발언 {len(tm)} · 발언당 중위 {np.median(tm):.2f}초 · 최대 {max(tm):.2f}초 · 실시간 배율(걸린 시간/소리) {sum(tm) / sum(dur):.2f} · 최대 메모리 {rss:.0f}MB → {a.out}')


if __name__ == '__main__':
    main()
