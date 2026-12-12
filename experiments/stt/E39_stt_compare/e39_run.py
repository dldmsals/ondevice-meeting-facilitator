# -*- coding: utf-8 -*-
"""E39 보드 실행 — rec3 발언 조각(지금 파이프라인이 자른 61개, ch1)을 여러 방식으로 받아써 jsonl로 낸다 (12-06).

  python e39_run.py --session ~/stt_live/sessions/rec3_1119a --model-dir <SenseVoice> --method greedy  --out 결과/greedy.jsonl
  python e39_run.py ... --method sherpa                                        (지금 서비스와 같은 sherpa-onnx)
  python e39_run.py ... --method lm --lm <ngram.pkl> [--alpha 0.5 --beta 1.0 --beam 8]   (언어 모델 빔 탐색)
  python e39_run.py ... --method hot --lm <ngram.pkl> --alpha 0.2 --beta 0.5 --gamma <γ> --hot-titles '안건1|안건2|…'   (M4: + 안건 낱말 힌트, 12-07)

줄마다 {"start_ms", "end_ms", "text", "sec"} — 글자가 들어 있으므로 보드 E39 폴더와 맥 전용 ~/받아쓰기_E39/에만 둔다.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sv_decode as D  # noqa: E402


def cuts(session, ch=1):
    t0 = json.load(open(os.path.join(session, 'audio.json')))['start_ms']
    pcm = np.fromfile(os.path.join(session, 'audio.pcm'), np.int16).reshape(-1, 2)[:, ch].astype(np.float32) / 32768
    L = [json.loads(l) for l in open(os.path.join(session, 'stt_sv_cut.jsonl'), encoding='utf-8', errors='surrogateescape') if l.strip()]
    for u in L:
        yield u['start_ms'], u['end_ms'], pcm[(u['start_ms'] - t0) * 16:(u['end_ms'] - t0) * 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--model-file', default='model.int8.onnx')
    ap.add_argument('--method', choices=['sherpa', 'greedy', 'lm', 'hot'], required=True)
    ap.add_argument('--lm')
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--beam', type=int, default=8)
    ap.add_argument('--gamma', type=float, default=0.0)
    ap.add_argument('--hot-titles', default='', help="회의 전에 입력한 안건 제목·키워드·참석자 이름, '|'로 나눔")
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.method == 'sherpa':
        import sherpa_onnx
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(model=os.path.join(a.model_dir, a.model_file),
                                                             tokens=os.path.join(a.model_dir, 'tokens.txt'),
                                                             num_threads=4, use_itn=True, language='ko')

        def run(x):
            s = rec.create_stream(); s.accept_waveform(D.SR, x); rec.decode_stream(s)
            return s.result.text.strip()
    else:
        sv = D.SenseVoice(a.model_dir, model_file=a.model_file)
        if a.method == 'greedy':
            def run(x):
                return sv.greedy(sv.logits(x))
        elif a.method == 'lm':
            import ctc_lm
            lm = ctc_lm.NGram.load(a.lm)
            dec = ctc_lm.Decoder(sv, lm, alpha=a.alpha, beta=a.beta, beam=a.beam)

            def run(x):
                return dec.decode(sv.logits(x))
        else:
            import ctc_lm, ctc_hot
            lm = ctc_lm.NGram.load(a.lm)
            words = ctc_hot.hot_words(a.hot_titles.split('|'))
            print(f'힌트 낱말 {len(words)}개 · γ {a.gamma}', flush=True)
            dec = ctc_hot.HotDecoder(sv, lm, words, gamma=a.gamma, alpha=a.alpha, beta=a.beta, beam=a.beam)

            def run(x):
                return dec.decode(sv.logits(x))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tm = []
    with open(a.out, 'w', encoding='utf-8') as f:
        for s, e, x in cuts(a.session):
            t = time.time(); text = run(x); dt = time.time() - t
            tm.append(dt)
            f.write(json.dumps({'start_ms': s, 'end_ms': e, 'text': text, 'sec': round(dt, 3)}, ensure_ascii=False) + '\n')
    print(f'{a.method}: 발언 {len(tm)} · 발언당 중위 {np.median(tm):.2f}초 · 최대 {max(tm):.2f}초 → {a.out}')


if __name__ == '__main__':
    main()
