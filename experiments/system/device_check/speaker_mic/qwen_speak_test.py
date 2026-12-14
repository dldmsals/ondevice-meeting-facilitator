#!/usr/bin/env python3
"""Speaker test on the board: ask Qwen a question, turn the answer into speech with the existing VITS TTS, play it.
Runs on the board with ~/rubik-model-collision/.venv/bin/python (has sherpa_onnx).
Uses the existing llama-server and model as they are (-ngl 99 -c 4096); starts the server only if none is running
and stops it again at the end. Plays on the default PipeWire sink (the DELL soundbar) unless --sink is given.

usage: python qwen_speak_test.py ["질문"] [--sink NAME] [--no-play]"""
import argparse, json, os, subprocess, time, urllib.request, wave

import numpy as np
import sherpa_onnx

HOME = os.path.expanduser("~")
SERVER = f"{HOME}/dev/llm/llama.cpp/build/bin/llama-server"
MODEL = os.environ.get("QWEN_MODEL", f"{HOME}/qwen/qwen2.5-1.5b-instruct-q4_0.gguf")
PORT = 8095
TTS_DIR = f"{HOME}/rubik-model-collision/models/tts/vits-mimic3-ko_KO-kss_low"
OUT = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "너는 회의 진행을 돕는 비서다. 한국어로 한두 문장, 짧고 공손하게 말한다. 목록, 기호, 영어를 쓰지 않는다."
DEFAULT_Q = "회의가 안건과 상관없는 이야기로 흘러가고 있어. 참석자들에게 원래 안건으로 돌아가자고 부드럽게 말해 줘."


def server_up():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).status == 200
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=DEFAULT_Q)
    ap.add_argument("--sink", default=""); ap.add_argument("--no-play", action="store_true")
    a = ap.parse_args()

    proc = None
    if not server_up():
        log = open(f"{OUT}/llama_server.log", "w")
        proc = subprocess.Popen([SERVER, "-m", MODEL, "-ngl", "99", "-c", "4096", "--host", "127.0.0.1", "--port", str(PORT)],
                                stdout=log, stderr=subprocess.STDOUT)
        t = time.time()
        while not server_up():
            if proc.poll() is not None or time.time() - t > 120:
                raise SystemExit(f"llama-server did not start, see {OUT}/llama_server.log")
            time.sleep(0.5)
        print(f"server ready in {time.time() - t:.1f}s")
    try:
        body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": a.question}],
                "temperature": 0.3, "max_tokens": 80}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time()
        answer = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"].strip()
        t_llm = time.time() - t
    finally:
        if proc:
            proc.terminate(); proc.wait(timeout=20)
    print("Q:", a.question); print("A:", answer)

    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f"{TTS_DIR}/ko_KO-kss_low.onnx", tokens=f"{TTS_DIR}/tokens.txt",
                                                   data_dir=f"{TTS_DIR}/espeak-ng-data"), num_threads=2, provider="cpu"))
    tts = sherpa_onnx.OfflineTts(cfg)
    t = time.time()
    audio = tts.generate(answer, sid=0, speed=1.0)
    t_tts = time.time() - t
    wav = f"{OUT}/qwen_answer.wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(audio.sample_rate)
        w.writeframes((np.clip(np.array(audio.samples), -1, 1) * 32767).astype(np.int16).tobytes())
    dur = len(audio.samples) / audio.sample_rate
    print(f"qwen {t_llm:.2f}s | tts {t_tts:.2f}s for {dur:.1f}s of audio | saved {wav}")
    if not a.no_play:
        subprocess.run(["paplay"] + ([f"--device={a.sink}"] if a.sink else []) + [wav], check=True)
        print("played")


if __name__ == "__main__":
    main()
