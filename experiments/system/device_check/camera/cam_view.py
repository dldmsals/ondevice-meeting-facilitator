#!/usr/bin/env python3
"""Live view of the board camera on this PC, over SSH only (no port is opened on the board).
The board runs ffmpeg and writes MJPEG to stdout; this script cuts it into JPEG frames and shows them with OpenCV.
Close with q or Esc in the window (or Ctrl+C in the terminal).

usage: python cam_view.py [--ip 172.20.10.3] [--width 960] [--fps 15] [--test 5]
Password: env RUBIK_PW, otherwise asked in the terminal. It is never written to a file.
--test N: no window, just count frames for N seconds (connection check)."""
import argparse, getpass, os, subprocess, sys, time

import cv2
import numpy as np

PLINK = r"C:\Program Files\PuTTY\plink.exe"
HOSTKEY = "SHA256:NpVzpnVQASom9fCv/8BA8eShW+jUwF8q2Q94kHLClCk"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="172.20.10.3"); ap.add_argument("--dev", default="/dev/v4l/by-id/usb-Magic_Control_Technology_Corp._j5create_360_Meeting_Webcam_V1.00.31-video-index0")  # stable across reboots (videoN changes)
    ap.add_argument("--width", type=int, default=960); ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--test", type=float, default=0)
    a = ap.parse_args()
    pw = os.environ.get("RUBIK_PW") or getpass.getpass("board password: ")
    remote = (f"exec ffmpeg -hide_banner -loglevel error -f v4l2 -input_format mjpeg -video_size 1280x720 -i {a.dev} "
              f"-vf scale={a.width}:-2 -r {a.fps} -c:v mjpeg -q:v 6 -f mjpeg -")
    p = subprocess.Popen([PLINK, "-batch", "-ssh", "-hostkey", HOSTKEY, "-pw", pw, f"ubuntu@{a.ip}", remote],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    buf = b""; n = 0; t0 = time.time()
    try:
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                print("stream ended:", p.stderr.read().decode("utf-8", "replace")[-500:], file=sys.stderr); break
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8"); e = buf.find(b"\xff\xd9", s + 2)
                if s < 0 or e < 0:
                    break
                jpg, buf = buf[s:e + 2], buf[e + 2:]
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                n += 1
                if a.test:
                    continue
                cv2.imshow(f"RUBIK Pi camera ({a.ip})", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return
            if a.test and time.time() - t0 >= a.test:
                return
    except KeyboardInterrupt:
        pass
    finally:
        dt = time.time() - t0
        print(f"frames {n} in {dt:.1f}s ({n / dt:.1f} fps)" if dt else "", file=sys.stderr)
        p.terminate()  # closing SSH ends ffmpeg on the board too
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
