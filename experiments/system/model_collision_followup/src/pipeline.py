#!/usr/bin/env python3
"""Follow-up pipeline: independent worker processes connected with real IPC, traced with monotonic timestamps.

  producer  --mp.Queue(chunks)-->  vad  --UDS-->  whisper_worker (C++, resident model)
     |                              |  <--UDS (partial/final JSON lines)--
     |--mp.Queue(4ch)--> odas (FIFO -> odaslive -> TCP JSON tracks)
  vision (ffmpeg latest frame -> face detection 2 FPS -> IoU tracker -> landmark (HTP) -> mouth motion)
  vad/whisper finals --mp.Queue--> ke (KoELECTRA HTP) --mp.Queue--> decision
  odas / vision evidence --latest-value queues--> decision (current speaker)
  decision --mp.Queue--> qwen (llama-server HTTP stream, cancellation) ; decision --mp.Queue--> tts (VITS, playback sim)
  tts playback is mixed into the microphone signal by the producer (simulated echo, no AEC); vad gates ASR during
  playback with a reference-energy check (software gating simulation).

Every process writes JSONL events (and CSV for per-chunk stats) into the experiment directory.
Run: pipeline.py <config.json>"""
import json, os, queue, random, signal, socket, struct, subprocess, sys, threading, time, wave
import multiprocessing as mp
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
PARENT = os.path.expanduser("~/rubik-model-collision")
sys.path.insert(0, SRC)
FS, CH_SAMPLES = 16000, 320            # 20 ms chunks
mono = time.monotonic


# ----------------------------------------------------------------------------------------------- helpers
class JL:
    """JSONL event logger (line-buffered)."""
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, ev, **kw):
        kw["ev"] = ev; kw.setdefault("t", mono())
        self.f.write(json.dumps(kw, ensure_ascii=False) + "\n")


def set_affinity(cfg, name):
    cpus = cfg.get("affinity", {}).get(name)
    if cpus:
        s = set()
        for part in str(cpus).split(","):
            a, _, b = part.partition("-"); s.update(range(int(a), int(b or a) + 1))
        os.sched_setaffinity(0, s)


def put_latest(q, item, counter):
    """latest-value queue (maxsize 1): overwrite the unread item and count it."""
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait(); counter.value += 1
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            counter.value += 1


def wait_start(sh):
    while sh["t0"].value == 0 and not sh["stop"].is_set():
        time.sleep(0.005)
    return sh["t0"].value


# ----------------------------------------------------------------------------------------------- producer
def producer(cfg, sh, vad_q, odas_q):
    set_affinity(cfg, "producer")
    out = cfg["out"]; log = JL(f"{out}/producer.jsonl")
    with wave.open(cfg["scenario_wav"]) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 4)
    per_loop = len(data) // CH_SAMPLES
    total = int(min(cfg["loops"] * per_loop, cfg.get("duration_s", 1e9) / 0.02))
    echo, gain = sh["echo"], 10 ** (cfg.get("tts", {}).get("echo_db", -20) / 20)
    sh["ready"]["producer"].set(); t0 = wait_start(sh)
    log("start", t0=t0, total_chunks=total, per_loop=per_loop)
    odas_drop = lag_max = 0.0; odas_drop = 0
    for seq in range(total):
        if sh["stop"].is_set():
            break
        t_cap = t0 + (seq + 1) * 0.02          # a mic delivers the chunk when its 20 ms are complete
        d = t_cap - mono()
        if d > 0:
            time.sleep(d)
        i = seq % per_loop
        ch = data[i * CH_SAMPLES:(i + 1) * CH_SAMPLES].astype(np.int32)
        pl = sh["play_len"].value
        if pl > 0:                                   # simulated loudspeaker echo of the TTS playback
            o = int(round((t_cap - 0.02 - sh["play_start"].value) * FS))
            if -CH_SAMPLES < o < pl:
                a, b = max(o, 0), min(o + CH_SAMPLES, pl)
                seg = np.frombuffer(echo.get_obj(), np.float32)[a:b] * gain * 32767
                ch[a - o:b - o, :] += seg.astype(np.int32)[:, None]
        ch = np.clip(ch, -32768, 32767).astype(np.int16)
        t_send = mono()
        vad_q.put((seq, t_cap, t_send, ch[:, 0].tobytes()))
        if odas_q is not None:
            try:
                odas_q.put_nowait((seq, t_cap, ch.tobytes()))
            except queue.Full:
                odas_drop += 1
        lag_max = max(lag_max, t_send - t_cap)
        if seq % 500 == 0:
            log("stat", seq=seq, vad_qsize=vad_q.qsize(), odas_qsize=odas_q.qsize() if odas_q else None,
                odas_drop=odas_drop, producer_lag_max_ms=round(lag_max * 1000, 2)); lag_max = 0.0
    log("end", seq=seq, odas_drop=odas_drop)
    vad_q.put(None)
    if odas_q is not None:
        odas_q.put(None)


# ----------------------------------------------------------------------------------------------- VAD + ASR gateway
def vad_proc(cfg, sh, vad_q, ke_q, dec_q):
    import webrtcvad
    set_affinity(cfg, "vad")
    out = cfg["out"]; log = JL(f"{out}/vad.jsonl"); alog = JL(f"{out}/asr.jsonl")
    csvf = open(f"{out}/vad_chunks.csv", "w", buffering=1)
    csvf.write("seq,t_cap,t_send,t_deq,t_done,is_speech,human,state,qsize\n")
    vcfg = cfg.get("vad", {})
    vad = webrtcvad.Vad(vcfg.get("mode", 2))
    start_n, end_n, preroll_n = vcfg.get("start_frames", 2), vcfg.get("end_frames", 20), vcfg.get("preroll_chunks", 50)
    ring = []
    sock = None
    if cfg["enable"].get("whisper"):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        for _ in range(600):
            try:
                sock.connect(cfg["whisper_socket"]); break
            except OSError:
                time.sleep(0.1)

        def reader():
            buf = b""
            while True:
                d = sock.recv(65536)
                if not d:
                    return
                buf += d
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    # whisper may cut a multi-byte UTF-8 character at a token boundary
                    m = json.loads(line.decode("utf-8", "replace")); m["t_recv"] = mono()
                    alog("whisper", **m)
                    if m["type"] == "final":
                        ke_q.put(("final", m["utt"], m["text"], m["t_dec_end"], mono()))
                        dec_q.put(("asr_final", m["utt"], m["t_dec_end"], mono()))
                    elif m["type"] == "partial":
                        dec_q.put(("asr_partial", m["utt"], m["t_dec_end"], mono()))
        threading.Thread(target=reader, daemon=True).start()

    def send(typ, utt, seq, pcm=b""):
        if sock:
            sock.sendall(struct.pack("<IIII", typ, utt, seq, len(pcm) // 2) + pcm)

    echo, gain = sh["echo"], 10 ** (cfg.get("tts", {}).get("echo_db", -20) / 20)
    gate_k = cfg.get("tts", {}).get("gate_ratio", 4.0)
    state, run, sil, utt, last_seq, drops = 0, 0, 0, 0, -1, 0
    sh["ready"]["vad"].set(); wait_start(sh)
    while True:
        m = vad_q.get()
        if m is None:
            break
        t_deq = mono(); seq, t_cap, t_send, pcm = m
        if seq != last_seq + 1:
            drops += seq - last_seq - 1; log("drop", seq=seq, missing=seq - last_seq - 1)
        last_seq = seq
        is_sp = vad.is_speech(pcm, FS)
        x = np.frombuffer(pcm, np.int16).astype(np.float32)
        tts_on = False
        pl = sh["play_len"].value
        if pl > 0:
            o = int(round((t_cap - 0.02 - sh["play_start"].value) * FS))
            if -CH_SAMPLES < o < pl:
                tts_on = True
                a, b = max(o, 0), min(o + CH_SAMPLES, pl)
                ref = np.frombuffer(echo.get_obj(), np.float32)[a:b] * gain * 32767
                ref_e = float((ref ** 2).mean()) if len(ref) else 0.0
                mic_e = float((x ** 2).mean())
                human = is_sp and mic_e > gate_k * ref_e + 1e4
            else:
                human = is_sp
        else:
            human = is_sp
        if state == 0:
            run = run + 1 if human else 0
            if run >= start_n:
                state, sil, utt = 1, 0, utt + 1
                t_det = mono()
                onset_seq = seq - start_n + 1
                log("start", utt=utt, seq=seq, onset_seq=onset_seq, t_det=t_det, t_cap=t_cap, tts_on=tts_on)
                dec_q.put(("vad_start", utt, t_det, onset_seq, tts_on))
                if tts_on:
                    sh["tts_stop"].value = 1
                    log("bargein", utt=utt, t_det=t_det, seq=seq)
                pre = b"".join(p for _, p in ring)          # ring holds at most preroll_n chunks
                first_seq = ring[0][0] if ring else seq
                t_s = mono(); send(1, utt, first_seq, pre + pcm)
                log("asr_send_start", utt=utt, t=t_s, preroll_chunks=len(ring), first_seq=first_seq)
        else:
            send(1, utt, seq, pcm)
            sil = 0 if human else sil + 1
            if sil >= end_n:
                state, run = 0, 0
                t_end = mono()
                log("end", utt=utt, seq=seq, end_seq=seq - end_n + 1, t_det=t_end)
                send(2, utt, seq)
                dec_q.put(("vad_end", utt, t_end))
        ring.append((seq, pcm))
        if len(ring) > preroll_n:
            ring.pop(0)
        t_done = mono()
        csvf.write(f"{seq},{t_cap:.6f},{t_send:.6f},{t_deq:.6f},{t_done:.6f},{int(is_sp)},{int(human)},{state},{vad_q.qsize()}\n")
    if state == 1:
        send(2, utt, last_seq)
    log("exit", drops=drops, last_seq=last_seq)
    time.sleep(cfg.get("drain_s", 8))       # wait for pending finals
    csvf.close()


# ----------------------------------------------------------------------------------------------- ODAS
def odas_proc(cfg, sh, odas_q, odas_latest, ovw):
    set_affinity(cfg, "odas")
    out = cfg["out"]; log = JL(f"{out}/odas.jsonl")
    fifo = f"{out}/odas_in.fifo"
    if os.path.exists(fifo):
        os.remove(fifo)
    os.mkfifo(fifo)
    tmpl = open(f"{ROOT}/configs/odas_followup.cfg.in").read()
    cfgp = f"{out}/odas_run.cfg"
    open(cfgp, "w").write(tmpl.replace("@FIFO@", fifo))
    pin = cfg.get("affinity", {}).get("odas")
    cmd = (["taskset", "-c", str(pin)] if pin else []) + [f"{ROOT}/models/odas_fixed/build/bin/odaslive", "-c", cfgp]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=open(f"{out}/odaslive.log", "w"), bufsize=0)
    log("launch", pid=p.pid, cmd=cmd)
    w = open(fifo, "wb", buffering=0)
    sh["ready"]["odas"].set(); t0 = wait_start(sh)
    stats = {"n": 0, "lat": []}

    def reader():
        buf, depth = "", 0
        while True:
            d = p.stdout.read1(65536) if hasattr(p.stdout, "read1") else os.read(p.stdout.fileno(), 65536)
            if not d:
                return
            s = d.decode(errors="replace")
            for ch in s:
                buf += ch
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        t_r = mono()
                        try:
                            o = json.loads(buf)
                        except ValueError:
                            buf = ""; continue
                        buf = ""
                        ts = o.get("timeStamp", 0)
                        t_audio = t0 + (ts + 1) * 128 / FS
                        srcs = [x for x in o.get("src", []) if x.get("id", 0) and x.get("activity", 0) > 0.3]
                        stats["n"] += 1; stats["lat"].append(t_r - t_audio)
                        if srcs:
                            best = max(srcs, key=lambda x: x.get("activity", 0))
                            ang = float(np.degrees(np.arctan2(best["y"], best["x"]))) % 360
                            put_latest(odas_latest, ("odas", ts, t_audio, t_r, ang, best.get("activity")), ovw)
                        if stats["n"] % 125 == 0:   # ~1 s of 8 ms frames
                            lat = stats["lat"]; stats["lat"] = []
                            log("rate", outputs=stats["n"], lat_p50_ms=round(float(np.median(lat)) * 1000, 2),
                                lat_max_ms=round(max(lat) * 1000, 2), timeStamp=ts, active=len(srcs))
                elif depth == 0:
                    buf = ""
    threading.Thread(target=reader, daemon=True).start()
    blocked_max, n = 0.0, 0
    while True:
        m = odas_q.get()
        if m is None:
            break
        seq, t_cap, b = m
        s = mono(); w.write(b); blocked_max = max(blocked_max, mono() - s); n += 1
        if n % 500 == 0:
            log("feed", seq=seq, qsize=odas_q.qsize(), write_block_max_ms=round(blocked_max * 1000, 2),
                feed_lag_ms=round((mono() - t_cap) * 1000, 2), odas_alive=p.poll() is None); blocked_max = 0.0
    w.close(); time.sleep(1); p.terminate()
    try:
        p.wait(5)
    except subprocess.TimeoutExpired:
        p.kill()
    log("exit", outputs=stats["n"], rc=p.returncode)


# ----------------------------------------------------------------------------------------------- vision
LIPS = (13, 14, 78, 308)      # upper inner lip, lower inner lip, mouth corners (MediaPipe face mesh)


def vision_proc(cfg, sh, vis_latest, ovw):
    set_affinity(cfg, "vision")
    import tflite_qnn as T
    from PIL import Image
    out = cfg["out"]; log = JL(f"{out}/vision.jsonl")
    vc = cfg.get("vision", {})
    det_kind = vc.get("detector", "float_cpu")
    if det_kind == "float_cpu":
        det = T.Model(f"{PARENT}/models/vision/float/mediapipe_face-tflite-float/face_detector.tflite", "cpu", threads=2)
    else:
        det = T.Model(f"{PARENT}/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_detector.tflite", "htp")
    lmk = T.Model(f"{PARENT}/models/vision/w8a8/mediapipe_face-tflite-w8a8/face_landmark_detector.tflite", "htp")
    from facedet import letterbox, decode, IN
    W, H = 1280, 720
    frame = {"id": -1, "img": None, "t": 0.0}
    lock = threading.Lock()
    dec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-stream_loop", "-1", "-re", "-i",
                            f"{PARENT}/data/video/meeting_faces_60s.mp4", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3)

    def decoder():
        n = W * H * 3; fid = 0
        while not sh["stop"].is_set():
            b = dec.stdout.read(n)
            if len(b) < n:
                return
            with lock:
                frame["id"], frame["img"], frame["t"] = fid, np.frombuffer(b, np.uint8).reshape(H, W, 3), mono()
            fid += 1
    threading.Thread(target=decoder, daemon=True).start()
    tracks, next_tid = {}, 1
    sh["ready"]["vision"].set(); t0 = wait_start(sh)
    tick, next_det, next_tick = 0, t0, t0
    lm_period = 1 / vc.get("candidate_fps", 15)
    other_every = int(round(vc.get("candidate_fps", 15) / vc.get("other_fps", 3)))
    last_det_fid = -1
    while not sh["stop"].is_set():
        now = mono()
        if now >= next_det:                                           # ---- face detection 2 FPS
            with lock:
                fid, img, t_capf = frame["id"], frame["img"], frame["t"]
            late = now - next_det
            s0 = mono(); x, sc = letterbox(img)
            if det_kind == "float_cpu":
                det.set_input(0, x[None].astype(np.float32) / 255.0)
            else:
                det.set_input(0, x[None])
            s1 = mono(); det.invoke(); s2 = mono()
            boxes = decode(det, thr=vc.get("det_thr", 0.5 if det_kind == "float_cpu" else 0.5)); s3 = mono()
            # IoU tracker (ByteTrack-style greedy IoU association, simplified: single stage, no Kalman)
            px = [(b[:4] * IN / sc) for b in boxes]
            used = set()
            for tid, tr in list(tracks.items()):
                best, bi = 0.3, None
                for j, bb in enumerate(px):
                    if j in used:
                        continue
                    ix = max(0, min(tr["box"][2], bb[2]) - max(tr["box"][0], bb[0])); iy = max(0, min(tr["box"][3], bb[3]) - max(tr["box"][1], bb[1]))
                    inter = ix * iy; uni = (tr["box"][2] - tr["box"][0]) * (tr["box"][3] - tr["box"][1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
                    iou = inter / uni if uni > 0 else 0
                    if iou > best:
                        best, bi = iou, j
                if bi is None:
                    tr["miss"] += 1
                    if tr["miss"] > 4:
                        del tracks[tid]
                else:
                    used.add(bi); tr["box"], tr["miss"] = px[bi], 0
            for j, bb in enumerate(px):
                if j not in used:
                    tracks[next_tid] = {"box": bb, "miss": 0, "mar": [], "lm_t": 0.0}; next_tid += 1
            s4 = mono()
            log("det", frame_id=fid, t_cap=t_capf, late_ms=round(late * 1000, 2), pre_ms=round((s1 - s0) * 1000, 2),
                inf_ms=round((s2 - s1) * 1000, 2), post_ms=round((s3 - s2) * 1000, 2), track_ms=round((s4 - s3) * 1000, 2),
                n_det=len(boxes), n_tracks=len(tracks), deadline_ok=(s4 - next_det) < 0.5)
            next_det += 0.5
            if next_det < mono():
                next_det = mono()
            last_det_fid = fid
        if now >= next_tick and tracks:                               # ---- landmarks 15 FPS candidate / 3 FPS others
            with lock:
                fid, img, t_capf = frame["id"], frame["img"], frame["t"]
            # candidate = track with the highest recent mouth motion, else the largest box
            def score(tr):
                return np.std(tr["mar"][-5:]) if len(tr["mar"]) >= 3 else 0.0
            order = sorted(tracks.items(), key=lambda kv: (score(kv[1]), (kv[1]["box"][2] - kv[1]["box"][0])), reverse=True)
            cand = order[0][0]
            todo = [cand] + ([tid for tid, _ in order[1:7]] if tick % other_every == 0 else [])
            for tid in todo:
                tr = tracks[tid]; b = tr["box"]
                cx, cy, sz = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * 1.5
                s0 = mono()
                crop = Image.fromarray(img).crop((int(cx - sz / 2), int(cy - sz / 2), int(cx + sz / 2), int(cy + sz / 2))).resize((192, 192))
                lmk.set_input(0, np.asarray(crop, np.uint8)[None]); s1 = mono(); lmk.invoke(); s2 = mono()
                L = lmk.get_output(1)[0]
                mar = float(np.linalg.norm(L[LIPS[0], :2] - L[LIPS[1], :2]) / (np.linalg.norm(L[LIPS[2], :2] - L[LIPS[3], :2]) + 1e-6))
                tr["mar"] = (tr["mar"] + [mar])[-10:]
                motion = float(np.std(tr["mar"][-5:])) if len(tr["mar"]) >= 3 else 0.0
                s3 = mono()
                log("lmk", frame_id=fid, t_cap=t_capf, track=tid, candidate=tid == cand, pre_ms=round((s1 - s0) * 1000, 2),
                    inf_ms=round((s2 - s1) * 1000, 2), mouth_ms=round((s3 - s2) * 1000, 2),
                    cap_to_result_ms=round((s3 - t_capf) * 1000, 2))
                if tid == cand:
                    put_latest(vis_latest, ("vision", fid, t_capf, mono(), tid, motion), ovw)
            tick += 1; next_tick += lm_period
            if next_tick < mono():
                next_tick = mono()
        time.sleep(max(0.0, min(next_det, next_tick) - mono()) if tracks else max(0.0, next_det - mono()))
    dec.kill(); log("exit")
    os._exit(0)


# ----------------------------------------------------------------------------------------------- KoELECTRA
def ke_proc(cfg, sh, ke_q, dec_q):
    set_affinity(cfg, "ke")
    import tflite_qnn as T
    from wordpiece import WordPiece
    out = cfg["out"]; log = JL(f"{out}/ke.jsonl")
    wp = WordPiece(f"{PARENT}/models/koelectra/vocab.txt")
    m = T.Model(f"{PARENT}/models/koelectra/koelectra_small_seq128_int8.tflite", "htp")
    names = [i["name"] for i in m.inputs]
    log("backend", backend=T.backend_label(m))
    sh["ready"]["ke"].set(); wait_start(sh)
    agenda = "[안건] 모바일 앱 v2.0 출시 일정 확정 [대화] "
    while True:
        it = ke_q.get()
        if it is None:
            break
        _, utt, text, t_final, t_fwd = it
        t_deq = mono()
        ids, mask, n = wp.encode(agenda + text)
        for i, nm in enumerate(names):
            m.set_input(i, np.array([mask if "mask" in nm else ids], np.int32))
        s1 = mono(); m.invoke(); s2 = mono()
        pred = int(np.argmax(m.get_output(0)))
        t_pub = mono()
        dec_q.put(("ke_result", utt, pred, t_final, t_pub))
        log("ke", utt=utt, t_final=t_final, t_fwd=t_fwd, t_deq=t_deq, inf_ms=round((s2 - s1) * 1000, 2), tokens=n,
            t_pub=t_pub, final_to_result_ms=round((t_pub - t_final) * 1000, 2), qsize=ke_q.qsize())
    os._exit(0)


# ----------------------------------------------------------------------------------------------- Qwen client
QWEN_PROMPTS = None


def qwen_proc(cfg, sh, qcmd, dec_q):
    import http.client
    set_affinity(cfg, "qwen_client")
    out = cfg["out"]; log = JL(f"{out}/qwen.jsonl")
    qc = cfg.get("qwen", {})
    port = qc.get("port", 8091)
    prompts = json.load(open(f"{ROOT}/data/qwen_prompts_followup.json", encoding="utf-8"))
    schema = prompts["schema"]
    active = {}

    def slots_busy():
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2); c.request("GET", "/slots")
            r = json.loads(c.getresponse().read()); c.close()
            return any(s.get("is_processing") for s in r)
        except Exception:
            return None

    def run(rid, kind, t_enq):
        msgs = [{"role": "system", "content": prompts["system"]}, {"role": "user", "content": prompts["user"][kind]}]
        body = json.dumps({"messages": msgs, "max_tokens": qc.get("max_tokens", 16), "temperature": 0.0, "stream": True,
                           "cache_prompt": False, "grammar": prompts["grammar"]}).encode()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        active[rid] = c
        t_send = mono(); ttft = None; text = ""; tm = None; err = ""
        try:
            c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                if j.get("timings"):
                    tm = j["timings"]
                for ch in j.get("choices", []):
                    cc = (ch.get("delta") or {}).get("content")
                    if cc:
                        if ttft is None:
                            ttft = mono() - t_send
                        text += cc
        except Exception as e:
            err = repr(e)[:160]
        t_done = mono()
        cancelled = active.pop(rid, None) is None
        try:
            valid = isinstance(json.loads(text), dict) and json.loads(text).get("decision") in ("INTERVENE", "WAIT", "LED_ONLY")
        except ValueError:
            valid = False
        log("result", rid=rid, kind=kind, t_enq=t_enq, t_send=t_send, ttft_ms=round(ttft * 1000, 1) if ttft else None,
            total_ms=round((t_done - t_send) * 1000, 1), prompt_n=tm.get("prompt_n") if tm else None,
            prompt_ms=tm.get("prompt_ms") if tm else None, predicted_n=tm.get("predicted_n") if tm else None,
            tps=tm.get("predicted_per_second") if tm else None, json_valid=valid, cancelled=cancelled, err=err, text=text[:120])
        if not cancelled and not err:
            dec_q.put(("qwen_result", rid, t_done, valid))

    sh["ready"]["qwen"].set(); wait_start(sh)
    while True:
        cmd = qcmd.get()
        if cmd is None:
            break
        if cmd[0] == "req":
            _, rid, kind, t_enq = cmd
            log("req_recv", rid=rid, kind=kind, t_enq=t_enq, handoff_ms=round((mono() - t_enq) * 1000, 2))
            threading.Thread(target=run, args=(rid, kind, t_enq), daemon=True).start()
        elif cmd[0] == "cancel":
            _, rid, t_enq, utt = cmd
            c = active.pop(rid, None)
            t_c = mono()
            if c is None:
                log("cancel_noop", rid=rid, utt=utt); continue
            busy_before = slots_busy()
            try:
                c.sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            c.close()
            # wait until the server reports no slot processing (real generation stop)
            t_idle = None
            for _ in range(400):
                b = slots_busy()
                if b is False:
                    t_idle = mono(); break
                time.sleep(0.025)
            log("cancel", rid=rid, utt=utt, t_cmd=t_enq, t_close=t_c, t_server_idle=t_idle, busy_before=busy_before,
                close_to_idle_ms=round((t_idle - t_c) * 1000, 1) if t_idle else None)
            if qc.get("probe_after_cancel"):
                # server reuse check: a minimal request on the same server must complete after the cancellation
                pr = {"ok": False}
                try:
                    pc = http.client.HTTPConnection("127.0.0.1", port, timeout=60); t_p = mono()
                    pc.request("POST", "/completion", json.dumps({"prompt": "OK", "n_predict": 2, "cache_prompt": False}).encode(),
                               {"Content-Type": "application/json"})
                    pj = json.loads(pc.getresponse().read()); pc.close()
                    pr = {"ok": "content" in pj, "probe_ms": round((mono() - t_p) * 1000, 1), "tokens": pj.get("tokens_predicted")}
                except Exception as e:
                    pr["err"] = repr(e)[:120]
                log("cancel_probe", rid=rid, utt=utt, **pr)
    os._exit(0)


# ----------------------------------------------------------------------------------------------- TTS
def tts_proc(cfg, sh, tcmd, dec_q):
    set_affinity(cfg, "tts")
    import sherpa_onnx
    out = cfg["out"]; log = JL(f"{out}/tts.jsonl")
    md = f"{PARENT}/models/tts/vits-mimic3-ko_KO-kss_low"
    tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=f"{md}/ko_KO-kss_low.onnx", tokens=f"{md}/tokens.txt",
                                                   data_dir=f"{md}/espeak-ng-data"),
        num_threads=cfg.get("tts", {}).get("threads", 2), provider="cpu")))
    sents = [s.strip() for s in open(f"{PARENT}/data/text/tts_sentences.txt", encoding="utf-8") if s.strip()]
    s0 = mono()
    cache = []
    for s in sents:
        a = tts.generate(s, sid=0, speed=1.0)
        y = np.array(a.samples, np.float32)
        if a.sample_rate != FS:
            y = np.interp(np.arange(0, len(y) * FS / a.sample_rate) * a.sample_rate / FS, np.arange(len(y)), y).astype(np.float32)
        cache.append(y)
    log("cache_ready", n=len(cache), sec=round(mono() - s0, 2))
    echo = np.frombuffer(sh["echo"].get_obj(), np.float32)

    def play(y, tag, rid):
        n = min(len(y), len(echo))
        echo[:n] = y[:n]
        sh["tts_stop"].value = 0
        sh["play_start"].value = mono(); sh["play_len"].value = n
        t_ps = sh["play_start"].value
        log("play_start", rid=rid, tag=tag, t=t_ps, dur=round(n / FS, 3))
        while mono() < t_ps + n / FS:
            if sh["tts_stop"].value:
                sh["play_len"].value = 0
                log("play_stopped", rid=rid, tag=tag, t=mono(), played=round(mono() - t_ps, 3)); return
            time.sleep(0.005)
        sh["play_len"].value = 0
        log("play_end", rid=rid, tag=tag, t=mono())

    sh["ready"]["tts"].set(); wait_start(sh)
    while True:
        cmd = tcmd.get()
        if cmd is None:
            break
        kind, rid, sid, t_x = cmd
        if kind == "cached_ready":                    # Qwen result -> pre-synthesized template audio, play now
            t_deq = mono()
            y = cache[sid % len(cache)]; t_ready = mono()
            log("synth", rid=rid, t_enq=t_x, t_deq=t_deq, t_ready=t_ready, synth_ms=0.0, audio_s=round(len(y) / FS, 3),
                rtf=None, enq_to_ready_ms=round((t_ready - t_x) * 1000, 1), cached=True)
            play(y, "cached_template", rid)
        elif kind == "play_cached":                   # scripted barge-in trial: play at t_x
            while mono() < t_x:
                time.sleep(0.002)
            play(cache[sid % len(cache)], "cached", rid)
        else:                                         # "synth": live synthesis (Qwen result -> TTS / periodic load)
            t_deq = mono()
            s = mono(); a = tts.generate(sents[sid % len(sents)], sid=0, speed=1.0); t_ready = mono()
            dur = len(a.samples) / a.sample_rate
            log("synth", rid=rid, t_enq=t_x, t_deq=t_deq, t_ready=t_ready, synth_ms=round((t_ready - s) * 1000, 1),
                audio_s=round(dur, 3), rtf=round((t_ready - s) / dur, 4), enq_to_ready_ms=round((t_ready - t_x) * 1000, 1))
            if kind == "synth_play":
                y = np.array(a.samples, np.float32)
                if a.sample_rate != FS:
                    y = np.interp(np.arange(0, len(y) * FS / a.sample_rate) * a.sample_rate / FS, np.arange(len(y)), y).astype(np.float32)
                play(y, "live", rid)
    os._exit(0)


# ----------------------------------------------------------------------------------------------- decision
def decision_proc(cfg, sh, dec_q, odas_latest, vis_latest, qcmd, tcmd):
    set_affinity(cfg, "decision")
    out = cfg["out"]; log = JL(f"{out}/decision.jsonl")
    sc = json.load(open(cfg["scenario_json"], encoding="utf-8"))
    loop_s = sc["duration_s"]
    rnd = random.Random(cfg.get("seed", 5))
    # scripted schedule: (time_rel, action, args)
    sched = []
    qc, tc = cfg.get("qwen", {}), cfg.get("tts", {})
    for L in range(cfg["loops"]):
        for e in sc["events"]:
            st = e["start"] + L * loop_s
            if cfg["enable"].get("qwen") and qc.get("cancel_trials") and (e["kind"] == "single" or "during_qwen" in e["tags"]):
                if qc.get("cancel_all_singles") or "during_qwen" in e["tags"]:
                    sched.append((st - rnd.uniform(2.0, 5.0), "qwen_trial", e["utterance_id"] + 1000 * L))
            if cfg["enable"].get("tts") and tc.get("bargein_trials") and (e["kind"] == "single" or "during_tts" in e["tags"]):
                if tc.get("bargein_all_singles") or "during_tts" in e["tags"]:
                    sched.append((st - rnd.uniform(0.5, 2.0), "tts_trial", e["utterance_id"] + 1000 * L))
    if cfg["enable"].get("qwen") and qc.get("event_period_s"):
        t = qc["event_period_s"]
        while t < cfg["loops"] * loop_s:
            sched.append((t, "qwen_event", None)); t += qc["event_period_s"]
    if cfg["enable"].get("tts") and tc.get("period_s"):
        t = tc["period_s"]
        while t < cfg["loops"] * loop_s:
            sched.append((t, "tts_periodic", None)); t += tc["period_s"]
    sched.sort()
    json.dump([list(s) for s in sched], open(f"{out}/schedule.json", "w"))
    sh["ready"]["decision"].set(); t0 = wait_start(sh)
    si, rid, qwen_inflight, want_qwen, want_since = 0, 0, None, False, None
    last_vis_fid, speaker, vad_active = -1, None, False
    last_odas_ts = -1
    while not sh["stop"].is_set():
        now = mono()
        while si < len(sched) and t0 + sched[si][0] <= now:
            _, act, arg = sched[si]; si += 1
            if act == "qwen_trial":
                rid += 1; qwen_inflight = rid
                qcmd.put(("req", rid, qc.get("trial_prompt", "existing"), mono()))
                log("qwen_req", rid=rid, path="scripted_trial", target=arg)
            elif act == "qwen_event":
                want_qwen, want_since = True, now
                log("qwen_event_due", t_due=now)
            elif act == "tts_trial":
                rid += 1
                tcmd.put(("play_cached", rid, rnd.randrange(10), mono()))
                log("tts_trial", rid=rid, target=arg)
            elif act == "tts_periodic":
                rid += 1
                tcmd.put(("synth", rid, rnd.randrange(10), mono()))
        if want_qwen and now - want_since > 10:          # no KoELECTRA result within 10 s: fire on timer
            rid += 1; qwen_inflight = rid; want_qwen = False
            qcmd.put(("req", rid, qc.get("event_prompt", "short"), mono())); log("qwen_req", rid=rid, path="timer")
        # latest-value evidence (current speaker)
        for q_ in (vis_latest, odas_latest):
            try:
                ev = q_.get_nowait()
            except queue.Empty:
                continue
            t_rx = mono()
            if ev[0] == "vision":
                _, fid, t_cap, t_pub, tid, motion = ev
                if fid <= last_vis_fid:
                    log("stale_discard", src="vision", frame_id=fid, last=last_vis_fid); continue
                last_vis_fid = fid
                new = tid if motion > cfg.get("vision", {}).get("motion_thr", 0.02) else speaker
                log("speaker_update", src="vision", frame_id=fid, t_cap=t_cap, t_pub=t_pub, t_rx=t_rx, speaker=new,
                    changed=new != speaker, evidence_to_update_ms=round((t_rx - t_cap) * 1000, 2),
                    handoff_ms=round((t_rx - t_pub) * 1000, 2), vad_active=vad_active)
                speaker = new
            else:
                _, ts, t_audio, t_pub, ang, act_ = ev
                if ts <= last_odas_ts:
                    log("stale_discard", src="odas", ts=ts); continue
                last_odas_ts = ts
                log("speaker_update", src="odas", ts=ts, t_cap=t_audio, t_pub=t_pub, t_rx=t_rx, angle=round(ang, 1),
                    evidence_to_update_ms=round((t_rx - t_audio) * 1000, 2), handoff_ms=round((t_rx - t_pub) * 1000, 2),
                    vad_active=vad_active)
        try:
            ev = dec_q.get(timeout=0.005)
        except queue.Empty:
            continue
        t_rx = mono()
        k = ev[0]
        if k == "vad_start":
            _, utt, t_det, onset_seq, tts_on = ev; vad_active = True
            log("vad_start_rx", utt=utt, t_det=t_det, handoff_ms=round((t_rx - t_det) * 1000, 2), tts_on=tts_on)
            if qwen_inflight is not None:
                qcmd.put(("cancel", qwen_inflight, mono(), utt))
                log("qwen_cancel_req", rid=qwen_inflight, utt=utt, t_vad=t_det, vad_to_cancel_ms=round((mono() - t_det) * 1000, 2))
                qwen_inflight = None
        elif k == "vad_end":
            vad_active = False
        elif k in ("asr_partial", "asr_final"):
            _, utt, t_dec_end, t_fwd = ev
            log(k + "_rx", utt=utt, t_dec_end=t_dec_end, handoff_ms=round((t_rx - t_dec_end) * 1000, 2))
        elif k == "ke_result":
            _, utt, pred, t_final, t_pub = ev
            log("ke_rx", utt=utt, pred=pred, t_final=t_final, t_pub=t_pub, handoff_ms=round((t_rx - t_pub) * 1000, 2))
            if want_qwen:                                   # KoELECTRA (scripted ground-truth event) -> Qwen
                rid += 1; qwen_inflight = rid; want_qwen = False
                t_q = mono()
                qcmd.put(("req", rid, qc.get("event_prompt", "short"), t_q))
                log("qwen_req", rid=rid, path="ke", utt=utt, ke_to_qwen_ms=round((t_q - t_pub) * 1000, 2))
        elif k == "qwen_result":
            _, qrid, t_done, valid = ev
            if qwen_inflight == qrid:
                qwen_inflight = None
            rid += 1
            # live synthesis of the template sentence, or its pre-synthesized (cached) audio
            mode = cfg.get("tts", {}).get("qwen_result_mode", "live")
            kind = ("cached_ready" if mode == "cached" else "synth_play") if cfg["enable"].get("tts") else "none"
            tcmd.put((kind, rid, rnd.randrange(10), t_done))
            log("qwen_result_rx", rid=qrid, t_done=t_done, handoff_ms=round((t_rx - t_done) * 1000, 2), tts_rid=rid)
    os._exit(0)


# ----------------------------------------------------------------------------------------------- main
def main():
    cfg = json.load(open(sys.argv[1]))
    out = cfg["out"]; os.makedirs(out, exist_ok=True)
    log = JL(f"{out}/main.jsonl")
    log("config", cfg=cfg)
    en = cfg["enable"]
    ctx = mp.get_context("fork")
    procs_ext = {}
    mon = subprocess.Popen([sys.executable, f"{SRC}/monitor_system.py", "--out", f"{out}/system", "--exp-id", cfg["exp_id"]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    if en.get("whisper"):
        sp = cfg["whisper_socket"] = f"/tmp/whisper_{cfg['exp_id']}.sock"
        pin = cfg.get("affinity", {}).get("whisper")
        cmd = (["taskset", "-c", str(pin)] if pin else []) + [f"{ROOT}/bin/" + cfg.get("whisper_bin", "whisper_worker"),
               f"{PARENT}/models/whisper_models/ggml-base-q5_1.bin", sp, str(cfg.get("whisper_threads", 4)), str(cfg.get("partial_step_s", 1.0)),
               str(cfg.get("partial_window_s", 8.0)), str(int(cfg.get("scale_audio_ctx", True))), str(cfg.get("ctx_min", 1000))]
        procs_ext["whisper"] = subprocess.Popen(cmd, stderr=open(f"{out}/whisper_worker.log", "w"), start_new_session=True)
    if en.get("qwen"):
        port = cfg.setdefault("qwen", {}).setdefault("port", 8091)
        cmd = [os.path.expanduser("~/dev/llm/llama.cpp/build/bin/llama-server"), "-m", os.path.expanduser("~/qwen/qwen2.5-1.5b-instruct-q4_0.gguf"),
               "--port", str(port), "--host", "127.0.0.1", "-ngl", "99", "-c", "4096"]
        procs_ext["llama"] = subprocess.Popen(cmd, stdout=open(f"{out}/qwen_server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        import urllib.request
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1); break
            except Exception:
                time.sleep(1)
    sh = {"t0": ctx.Value("d", 0.0), "stop": ctx.Event(), "echo": ctx.Array("f", FS * 15),
          "play_start": ctx.Value("d", 0.0), "play_len": ctx.Value("i", 0), "tts_stop": ctx.Value("i", 0),
          "ready": {}}
    vad_q, odas_q = ctx.Queue(), (ctx.Queue(maxsize=cfg.get("odas_q_max", 100)) if en.get("odas") else None)
    ke_q, dec_q, qcmd, tcmd = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    odas_latest, vis_latest = ctx.Queue(maxsize=1), ctx.Queue(maxsize=1)
    ovw_odas, ovw_vis = ctx.Value("i", 0), ctx.Value("i", 0)
    specs = [("producer", producer, (vad_q, odas_q)), ("vad", vad_proc, (vad_q, ke_q, dec_q)),
             ("decision", decision_proc, (dec_q, odas_latest, vis_latest, qcmd, tcmd))]
    if en.get("odas"):
        specs.append(("odas", odas_proc, (odas_q, odas_latest, ovw_odas)))
    if en.get("vision"):
        specs.append(("vision", vision_proc, (vis_latest, ovw_vis)))
    if en.get("ke"):
        specs.append(("ke", ke_proc, (ke_q, dec_q)))
    if en.get("qwen"):
        specs.append(("qwen", qwen_proc, (qcmd, dec_q)))
    if en.get("tts"):
        specs.append(("tts", tts_proc, (tcmd, dec_q)))
    for n, _, _ in specs:
        sh["ready"][n] = ctx.Event()
    procs = {n: ctx.Process(target=f, args=(cfg, sh) + a, name=n) for n, f, a in specs}
    for p in procs.values():
        p.start()
    stopping = [False]

    def onsig(*_):
        stopping[0] = True
    signal.signal(signal.SIGTERM, onsig); signal.signal(signal.SIGINT, onsig)
    t_ready0 = mono()
    for n, e in sh["ready"].items():
        e.wait(timeout=600)
        log("ready", proc=n, ok=e.is_set(), after_s=round(mono() - t_ready0, 2))
    t0 = mono() + cfg.get("barrier_s", 3.0)
    sh["t0"].value = t0
    log("t0", t0=t0)
    while procs["producer"].is_alive() and not stopping[0]:
        time.sleep(0.5)
    time.sleep(cfg.get("drain_s", 8))
    sh["stop"].set()
    for q_ in (ke_q, qcmd, tcmd):
        q_.put(None)
    for n, p in procs.items():
        p.join(timeout=20)
        if p.is_alive():
            p.terminate(); p.join(5)
    for n, p in procs_ext.items():
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
    mon.terminate()
    status = {n: p.exitcode for n, p in procs.items()}
    status.update({f"{n}_ext": p.returncode for n, p in procs_ext.items()})
    log("exit", status=status, odas_overwritten=ovw_odas.value, vision_overwritten=ovw_vis.value)
    json.dump({"status": status, "odas_overwritten": ovw_odas.value, "vision_overwritten": ovw_vis.value},
              open(f"{out}/status.json", "w"))
    print(json.dumps(status))


if __name__ == "__main__":
    main()
