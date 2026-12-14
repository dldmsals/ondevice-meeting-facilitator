#!/usr/bin/env python3
"""Test recorder that writes a session folder in the teammate's demo format, for checking stt_session.py.
  audio.pcm / audio.json : arecord hw:CARD=Array, 16 kHz 2ch S16_LE; start_ms = board UTC ms of the first sample
  diar.jsonl             : every 20 ms {"t_ms", "spk"}; spk = nearest seat to the XVF3800 direction (within 25 deg),
                           null when the chip says no speech, -1 when no seat is close enough
  seats.json             : {"names": ["참석자 1", ...], "seat_doa": [...]}
Seats: given with --seats "57,293", otherwise learned on the fly (a new speech direction more than 25 deg from every
seat becomes a new seat, up to 4). Much simpler than the teammate's diarization (no smoothing, no camera); it only
produces data in the same format. The chip is read with the teammate's doa_logger.read (imported, not modified).
Run with ~/eunmin_작업/venv/bin/python (pyusb).

usage: python test_capture.py <session dir> [--dur 30] [--seats "57,293"]"""
import argparse, json, os, subprocess, sys, threading, time

sys.path.insert(0, os.path.expanduser("~/eunmin_작업"))
import usb.core  # noqa: E402
from doa_logger import VID, PID, read  # noqa: E402


def adiff(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session"); ap.add_argument("--dur", type=float, default=30); ap.add_argument("--seats", default="")
    a = ap.parse_args()
    os.makedirs(a.session, exist_ok=True)
    seats = [float(x) for x in a.seats.split(",") if x.strip()]
    learn = not seats
    dev = usb.core.find(idVendor=VID, idProduct=PID)
    if dev is None:
        sys.exit("XVF3800 not found")
    stop = threading.Event()

    def write_seats():
        json.dump({"names": [f"참석자 {i + 1}" for i in range(len(seats))], "seat_doa": seats},
                  open(f"{a.session}/seats.json", "w", encoding="utf-8"), ensure_ascii=False)

    def diar_loop():
        out = open(f"{a.session}/diar.jsonl", "w", buffering=1)
        while not stop.is_set():
            t_ms = int(time.time() * 1000)
            try:
                doa, speech = read(dev, "DOA_VALUE")
            except Exception:
                time.sleep(0.02); continue
            spk = None
            if speech:
                d = [adiff(doa, s) for s in seats]
                if d and min(d) <= 25:
                    spk = d.index(min(d))
                elif learn and len(seats) < 4:
                    seats.append(float(doa)); write_seats(); spk = len(seats) - 1
                else:
                    spk = -1
            out.write(json.dumps({"t_ms": t_ms, "spk": spk, "doa": doa}) + "\n")
            time.sleep(0.02)

    write_seats()
    threading.Thread(target=diar_loop, daemon=True).start()
    rec = subprocess.Popen(["arecord", "-q", "-D", "hw:CARD=Array,DEV=0", "-f", "S16_LE", "-r", "16000", "-c", "2", "-t", "raw"],
                           stdout=subprocess.PIPE)
    pcm = open(f"{a.session}/audio.pcm", "wb")
    first = True; t0 = time.time()
    while time.time() - t0 < a.dur:
        b = rec.stdout.read(320 * 4)
        if not b:
            break
        if first:   # the chunk just read ends now, so its first sample is 20 ms earlier
            json.dump({"start_ms": int(time.time() * 1000) - 20, "rate": 16000, "channels": 2},
                      open(f"{a.session}/audio.json", "w"))
            first = False
        pcm.write(b); pcm.flush()
    stop.set(); rec.terminate(); time.sleep(0.1)
    print("seats:", seats)


if __name__ == "__main__":
    main()
