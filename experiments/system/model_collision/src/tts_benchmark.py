#!/usr/bin/env python3
"""Korean TTS CPU benchmark with sherpa-onnx (VITS, mimic3 ko_KO kss_low, ONNX Runtime CPU).
MeloTTS Korean was blocked at install time (fugashi/MeCab build), see report."""
import os, sys, time, wave
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log
import sherpa_onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = f"{ROOT}/models/tts/vits-mimic3-ko_KO-kss_low"


def main():
    ap = base_args("TTS benchmark")
    ap.add_argument("--sentences", default=f"{ROOT}/data/text/tts_sentences.txt")
    ap.add_argument("--period", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--save-dir", default="")
    a = ap.parse_args()
    sents = [s.strip() for s in open(a.sentences, encoding="utf-8") if s.strip()]
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f"{MD}/ko_KO-kss_low.onnx", tokens=f"{MD}/tokens.txt",
                                                   data_dir=f"{MD}/espeak-ng-data"),
        num_threads=a.threads, provider="cpu"))
    tts = sherpa_onnx.OfflineTts(cfg)
    log(f"tts loaded threads={a.threads}")
    out = Csv(a.out, ["sentence_id", "text_length", "generated_audio_sec", "processing_time_sec", "rtf",
                      "first_audio_sec", "process_rss_mb", "success", "error"])
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)
    k, sched = 0, t0
    while not clk.done():
        sid = k % len(sents); text = sents[sid]; first = [None]; s = time.perf_counter()

        def cb(samples, progress):
            if first[0] is None:
                first[0] = time.perf_counter() - s
            return 1  # continue
        try:
            audio = tts.generate(text, sid=0, speed=1.0, callback=cb)
            proc = time.perf_counter() - s
            dur = len(audio.samples) / audio.sample_rate
            out.row(exp_id=a.exp_id, phase=clk.phase(), sentence_id=sid + 1, text_length=len(text),
                    generated_audio_sec=round(dur, 3), processing_time_sec=round(proc, 3),
                    rtf=round(proc / dur, 4) if dur else "", first_audio_sec=round(first[0] or proc, 3),
                    process_rss_mb=rss_mb(), success=1, error="")
            if a.save_dir and k < len(sents):
                os.makedirs(a.save_dir, exist_ok=True)
                with wave.open(f"{a.save_dir}/tts_{sid + 1:02d}.wav", "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(audio.sample_rate)
                    w.writeframes((np.clip(np.array(audio.samples), -1, 1) * 32767).astype(np.int16).tobytes())
        except Exception as e:
            out.row(exp_id=a.exp_id, phase=clk.phase(), sentence_id=sid + 1, success=0, error=repr(e)[:200])
        k += 1
        if a.mode == "realistic":
            sched += a.period
            clk.sleep_until(sched)
    out.close(); log("tts done")


if __name__ == "__main__":
    main()
