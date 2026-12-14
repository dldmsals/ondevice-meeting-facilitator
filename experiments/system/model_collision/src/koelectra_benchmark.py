#!/usr/bin/env python3
"""KoELECTRA-small (seq 128) classification load benchmark via TFLite (QNN HTP delegate or CPU).
Requests are generated on a fixed schedule by a producer thread into a queue, so queue wait and
backlog (request accumulation) are measured when inference cannot keep up."""
import json, os, queue, sys, threading, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from benchcommon import base_args, wait_barrier, rss_mb, Csv, Clock, log
from wordpiece import WordPiece
import tflite_qnn as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQ = 128


def main():
    ap = base_args("KoELECTRA benchmark")
    ap.add_argument("--backend", default="htp", choices=["htp", "cpu", "gpu"])
    ap.add_argument("--model", default=f"{ROOT}/models/koelectra/koelectra_small_seq128_int8.tflite")
    ap.add_argument("--inputs", default=f"{ROOT}/data/text/koelectra_inputs.json")
    ap.add_argument("--period", type=float, default=None, help="request period s (realistic 5, stress 1, stress2 0)")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    period = a.period if a.period is not None else {"realistic": 5.0, "stress": 1.0, "stress2": 0.0}[a.mode]
    items = json.load(open(a.inputs, encoding="utf-8"))["items"]
    wp = WordPiece(f"{ROOT}/models/koelectra/vocab.txt")
    m = T.Model(a.model, a.backend, threads=a.threads)
    be = T.backend_label(m)
    in_names = [i["name"] for i in m.inputs]
    log(f"koelectra backend={be} inputs={in_names} period={period}")
    out = Csv(a.out, ["item_id", "token_count", "preprocessing_ms", "queue_wait_ms", "inference_ms", "backlog",
                      "selected_backend", "process_rss_mb", "pred", "success", "error"])
    q = queue.Queue()
    t0 = wait_barrier(a.start_at); clk = Clock(t0, a.warmup, a.duration)

    def producer():
        k, nxt = 0, time.time()
        while not clk.done():
            q.put((k, time.time())); k += 1
            if period > 0:
                nxt += period; clk.sleep_until(nxt)
            else:
                while q.qsize() > 0 and not clk.done():  # closed loop: next request when the previous is taken
                    time.sleep(0.0005)
    threading.Thread(target=producer, daemon=True).start()
    n = 0
    while not clk.done() or not q.empty():
        try:
            k, enq = q.get(timeout=0.2)
        except queue.Empty:
            continue
        start = time.time(); it = items[k % len(items)]
        try:
            s0 = time.perf_counter()
            ids, mask, ntok = wp.encode(it["text"], SEQ)
            feeds = {"input_ids": np.array([ids], np.int32), "attention_mask": np.array([mask], np.int32)}
            for i, nm in enumerate(in_names):
                m.set_input(i, feeds["attention_mask" if "mask" in nm else "input_ids"])
            s1 = time.perf_counter(); m.invoke(); s2 = time.perf_counter()
            logits = m.get_output(0)
            out.row(exp_id=a.exp_id, phase=clk.phase(enq), item_id=it["id"], token_count=ntok,
                    preprocessing_ms=round((s1 - s0) * 1e3, 3), queue_wait_ms=round((start - enq) * 1e3, 3),
                    inference_ms=round((s2 - s1) * 1e3, 3), backlog=q.qsize(), selected_backend=be,
                    process_rss_mb=rss_mb() if n % 10 == 0 else "", pred=int(np.argmax(logits)), success=1, error="")
        except Exception as e:
            out.row(exp_id=a.exp_id, phase=clk.phase(enq), item_id=it["id"], selected_backend=be, success=0,
                    error=repr(e)[:200])
        n += 1
        if clk.done() and q.qsize() > 0:  # report leftover backlog and stop
            log(f"koelectra unprocessed backlog at end: {q.qsize()}")
            break
    out.close(); log("koelectra done")
    os._exit(0)  # skip QNN delegate teardown (it can crash at interpreter exit); all data is already written


if __name__ == "__main__":
    main()
