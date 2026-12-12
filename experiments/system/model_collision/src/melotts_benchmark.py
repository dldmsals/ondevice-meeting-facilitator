#!/usr/bin/env python3
"""MeloTTS Korean (myshell-ai/MeloTTS, language KR) CPU benchmark. Runs in .venv-melo.
The model is loaded and one sentence is synthesized before the start barrier (load ~60 s, first call ~60 s),
so the measured runs exclude one-time initialization. Load / first-call times are logged to stderr."""
import os, sys, time, wave
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", f"{ROOT}/models/hf_cache")


def main():
    ap = base_args("MeloTTS Korean benchmark")
    ap.add_argument("--sentences", default=f"{ROOT}/data/text/tts_sentences.txt")
    ap.add_argument("--period", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("MELO_THREADS", "4")))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from melo.api import TTS
    sents = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip()]
    s0 = time.perf_counter()
    m = TTS(language="KR", device="cpu")
    spk = m.hps.data.spk2id["KR"]
    load_s = time.perf_counter() - s0
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "melo_tmp.wav")
    s1 = time.perf_counter(); m.tts_to_file(sents[0], spk, tmp, speed=1.0, quiet=True); first_s = time.perf_counter() - s1
    log(f"melotts loaded threads={a.threads} load_s={load_s:.1f} first_synth_s={first_s:.1f} rss_mb={rss_mb()}")
    out = Csv(a.out, ["sentence_id", "text_length", "generated_audio_sec", "processing_time_sec", "rtf",
                      "first_audio_sec", "process_rss_mb", "success", "error"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    k, sched = 0, t0
    while not clk.done():
        sid = k % len(sents); text = sents[sid]; s = time.perf_counter()
        try:
            m.tts_to_file(text, spk, tmp, speed=1.0, quiet=True)
            proc = time.perf_counter() - s
            with wave.open(tmp) as w:
                dur = w.getnframes() / w.getframerate()
            # tts_to_file returns only after the whole sentence is synthesized: first audio = processing time
            out.row(exp_id=a.exp_id, phase=clk.phase(), sentence_id=sid + 1, text_length=len(text),
                    generated_audio_sec=round(dur, 3), processing_time_sec=round(proc, 3), rtf=round(proc / dur, 4),
                    first_audio_sec=round(proc, 3), process_rss_mb=rss_mb(), success=1, error="")
        except Exception as e:
            out.row(exp_id=a.exp_id, phase=clk.phase(), sentence_id=sid + 1, success=0, error=repr(e)[:200])
        k += 1
        if a.mode == "realistic":
            sched += a.period
            if sched < time.time():
                sched = time.time()
            clk.sleep_until(sched)
    out.close(); log("melotts done")


if __name__ == "__main__":
    main()
