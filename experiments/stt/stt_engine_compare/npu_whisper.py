#!/usr/bin/env python3
"""Whisper-Small (multilingual) on the QCS6490 NPU (Hexagon HTP), Korean, greedy.
Model: Qualcomm AI Hub whisper_small_quantized v0.66.0, QNN context binaries for qualcomm_qcs6490, w8a16 (QAIRT 2.50):
  encoder.bin  input_features [1,80,3000] uint16  -> k/v_cache_cross_0..11 uint8
  decoder.bin  input_ids [1,1] int32, position_ids [1] int32, k/v_cache_self_i_in [12,1,64,199]/[12,1,199,64] uint8,
               k/v_cache_cross_i, attention_mask [1,1,1,200] uint16 -> k/v_cache_self_i_out, logits [1,51865,1,1] uint16
  Quantisation parameters come from metadata.json next to the .bin files. Inputs/outputs are passed in their native
  (quantised) types and matched by name, so the graph order does not matter.
Decoding follows AI Hub's hf_whisper app: the self-attention cache is right-aligned; at step n position 199-n of the mask
is opened (0 instead of -100) and position_ids = n. Prefix <|startoftranscript|><|ko|><|transcribe|><|notimestamps|> is
forced, then argmax with special/timestamp tokens suppressed, stop at <|endoftext|>, 200 tokens, 8 tokens per second of
audio + 10, the same token 4 times in a row, or a block of 2-8 tokens repeated 3 times (the quantised model sometimes
loops, e.g. "ㄹㄹㄹㄹ…" after the sentence; first test 2026-11-18).
Features: Whisper log-mel (n_fft 400, hop 160, 80 mel, 30 s window padded with zeros, log10, max-8 clamp, (x+4)/4),
mel filters from openai/whisper assets/mel_filters.npz. Text: openai/whisper assets/multilingual.tiktoken (byte BPE).
Runtime: qai_appbuilder (QAI AppBuilder) 2.51.40, Python 3.12 venv ~/npu_venv.

usage (test): ~/npu_venv/bin/python npu_whisper.py <wav> [<wav> ...]"""
import base64, json, os, sys, time

import numpy as np

HOME = os.path.expanduser("~")
MDIR = f"{HOME}/stt_eval/models/whisper_small_npu"
SOT, EOT, KO, TRANSCRIBE, NOTS, TS0 = 50258, 50257, 50264, 50359, 50363, 50364
PREFIX = [SOT, KO, TRANSCRIBE, NOTS]
NPOS, NL = 200, 12


def _q(x, p, dt):
    info = np.iinfo(dt)
    return np.clip(np.round(x / p["scale"]) + p["zero_point"], info.min, info.max).astype(dt)


def _dq(x, p):
    return (x.astype(np.float32) - p["zero_point"]) * p["scale"]


class Mel:
    def __init__(self):
        self.filters = np.load(f"{MDIR}/mel_filters.npz")["mel_80"].astype(np.float32)   # [80, 201]
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)  # periodic hann

    def __call__(self, audio):
        x = np.zeros(480000, np.float32); x[:min(len(audio), 480000)] = audio[:480000]
        x = np.pad(x, 200, mode="reflect")
        n = 1 + (len(x) - 400) // 160
        idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * self.window, axis=1)) ** 2          # [n, 201]
        spec = spec[:-1].T                                                    # [201, 3000]
        mel = self.filters @ spec
        logm = np.log10(np.maximum(mel, 1e-10))
        logm = np.maximum(logm, logm.max() - 8.0)
        return ((logm + 4.0) / 4.0)[None].astype(np.float32)                  # [1, 80, 3000]


class Tokens:
    def __init__(self):
        self.b = {}
        for line in open(f"{MDIR}/multilingual.tiktoken", encoding="utf-8"):
            if line.strip():
                t, r = line.split(); self.b[int(r)] = base64.b64decode(t)

    def decode(self, ids):
        return b"".join(self.b.get(i, b"") for i in ids if i < EOT).decode("utf-8", errors="replace")


class NPUWhisper:
    def __init__(self):
        from qai_appbuilder import QNNContext, QNNConfig, Runtime, LogLevel, ProfilingLevel, DataType, PerfProfile
        self.PerfProfile = PerfProfile
        meta = json.load(open(f"{MDIR}/metadata.json"))["model_files"]
        self.me, self.md = meta["encoder.bin"], meta["decoder.bin"]
        QNNConfig.Config(Runtime.HTP, LogLevel.ERROR, ProfilingLevel.OFF)
        self.enc = QNNContext("whisper_encoder", f"{MDIR}/encoder.bin", input_data_type=DataType.NATIVE,
                              output_data_type=DataType.NATIVE)
        self.dec = QNNContext("whisper_decoder", f"{MDIR}/decoder.bin", input_data_type=DataType.NATIVE,
                              output_data_type=DataType.NATIVE)
        self.enc_in, self.enc_out = list(self.enc.getInputName()), list(self.enc.getOutputName())
        self.dec_in, self.dec_out = list(self.dec.getInputName()), list(self.dec.getOutputName())
        self.mel, self.tok = Mel(), Tokens()
        PerfProfile.SetPerfProfileGlobal(PerfProfile.BURST)
        allowed = np.zeros(51865, bool); allowed[:EOT + 1] = True                # text tokens + <|endoftext|>
        self.suppress = ~allowed

    def _shape(self, d, name):
        return d[name]["shape"]

    def tokens(self, audio):
        mi = self.me["inputs"]["input_features"]
        feats = _q(self.mel(audio), mi["quantization_parameters"], np.uint16)
        outs = self.enc.Inference([feats])
        cross = {n: np.asarray(o).reshape(self.me["outputs"][n]["shape"]) for n, o in zip(self.enc_out, outs)}
        di, do = self.md["inputs"], self.md["outputs"]
        feed = dict(cross)
        for i in range(NL):
            for kv in ("k", "v"):
                n = f"{kv}_cache_self_{i}_in"
                feed[n] = np.full(di[n]["shape"], di[n]["quantization_parameters"]["zero_point"], np.uint8)
        mp = di["attention_mask"]["quantization_parameters"]
        mask = np.full((1, 1, 1, NPOS), -100.0, np.float32)
        lp = do["logits"]["quantization_parameters"]
        ids = list(PREFIX[:1]); out = []
        max_new = min(NPOS - len(PREFIX) - 1, int(len(audio) / 16000 * 8) + 10)   # Korean speech: < ~8 tokens/s
        for n in range(NPOS - 1):
            mask[0, 0, 0, NPOS - n - 1] = 0.0
            feed["input_ids"] = np.array([[ids[n]]], np.int32)
            feed["position_ids"] = np.array([n], np.int32)
            feed["attention_mask"] = _q(mask, mp, np.uint16)
            res = self.dec.Inference([feed[name] for name in self.dec_in])
            res = dict(zip(self.dec_out, res))
            for i in range(NL):
                for kv in ("k", "v"):
                    feed[f"{kv}_cache_self_{i}_in"] = np.asarray(res[f"{kv}_cache_self_{i}_out"]).reshape(
                        di[f"{kv}_cache_self_{i}_in"]["shape"])
            if n + 1 < len(PREFIX):
                ids.append(PREFIX[n + 1]); continue                              # forced prefix
            logits = _dq(np.asarray(res["logits"]).reshape(-1), lp)
            logits[self.suppress] = -np.inf
            if not out:
                logits[EOT] = -np.inf                                            # no empty transcript
            t = int(np.argmax(logits))
            if t == EOT:
                break
            out.append(t); ids.append(t)
            if len(out) >= max_new:
                break
            if len(out) >= 4 and len(set(out[-4:])) == 1:            # "ㄹㄹㄹㄹ": same token 4 times -> stop
                out = out[:-3]; break
            for L in range(2, 9):                                      # a block of 2-8 tokens repeated 3 times
                if len(out) >= 3 * L and out[-L:] == out[-2 * L:-L] == out[-3 * L:-2 * L]:
                    out = out[:-2 * L]; break
            else:
                continue
            break
        return out

    def __call__(self, audio):
        return self.tok.decode(self.tokens(audio)).strip()


def read_wav(path):
    import wave
    w = wave.open(path); assert w.getframerate() == 16000 and w.getsampwidth() == 2
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels())[:, 0]
    return x.astype(np.float32) / 32768


if __name__ == "__main__":
    t0 = time.time(); m = NPUWhisper(); print(f"load {time.time() - t0:.1f}s", flush=True)
    for f in sys.argv[1:]:
        a = read_wav(f); t0 = time.time(); txt = m(a)
        print(f"{os.path.basename(f)} {len(a) / 16000:.1f}s -> {time.time() - t0:.2f}s | {txt}", flush=True)
