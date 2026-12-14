"""rec3_1119a: count false face detections of BlazeFace (NPU, det_npu4.py output) against the YuNet run (cam.jsonl).

1. Per frame, NPU boxes from overlapping tiles / the wrap-around pad are merged (same face: angle < 8 deg, keep the
   highest score), like E13 cam_mouth.py does for YuNet.
2. A merged NPU box that overlaps a YuNet face of the same frame (IoU >= 0.3 in 1920x1080 coordinates, same strip)
   is a match. The rest are candidates: either false detections or faces YuNet missed.
3. Candidates are grouped by angle (10 deg bins) and listed with example frames so they can be checked by eye
   (crop_dets.py cuts them out of the video).
usage: python score_facedet3.py <session> <det.jsonl> [--examples 6]"""
import argparse, collections, json


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0)); iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy; u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def merge(dets, near=8.0):
    out = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(circ(d["deg"], o["deg"]) >= near for o in out):
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("session"); ap.add_argument("det")
    ap.add_argument("--examples", type=int, default=6); ap.add_argument("--json")
    a = ap.parse_args()
    cam = [json.loads(l) for l in open(f"{a.session}/cam.jsonl", encoding="utf-8") if l.strip()]
    det = [json.loads(l) for l in open(a.det, encoding="utf-8") if l.strip()]
    assert len(cam) == len(det), (len(cam), len(det))
    raw = mer = match = 0; cand = []; yu_hit = yu_all = 0
    for fc, fd in zip(cam, det):
        raw += len(fd["dets"]); md = merge(fd["dets"]); mer += len(md)
        used = set()
        for d in md:
            best = max(((iou(d["box"], y["box"]), i) for i, y in enumerate(fc["faces"]) if y["strip"] == d["strip"]),
                       default=(0.0, -1))
            if best[0] >= 0.3:
                match += 1; used.add(best[1])
            else:
                cand.append({"k": fd["k"], **d, "best_iou": round(best[0], 2),
                             "yunet_deg": min((round(circ(d["deg"], y["deg"]), 1) for y in fc["faces"]), default=None)})
        yu_all += len(fc["faces"]); yu_hit += len(used)
    print(f"frames {len(det)} | NPU boxes raw {raw} -> merged {mer} ({mer / len(det):.2f}/frame) | YuNet faces {yu_all}")
    print(f"NPU boxes matching a YuNet face (IoU>=0.3): {match} | not matching (candidates): {len(cand)}")
    print(f"YuNet faces also found by NPU: {yu_hit}/{yu_all} ({100 * yu_hit / max(1, yu_all):.1f}%)")
    g = collections.defaultdict(list)
    for c in cand:
        g[int(c["deg"] // 10 * 10)].append(c)
    print("\ncandidates by angle (deg bin: count, frames with one, mean score, near a YuNet face within 15 deg)")
    for b in sorted(g):
        cs = g[b]; near = sum(1 for c in cs if c["yunet_deg"] is not None and c["yunet_deg"] < 15)
        print(f"  {b:3d}-{b + 9:3d}: {len(cs):5d}  frames {len({c['k'] for c in cs}):5d}  score {sum(c['score'] for c in cs) / len(cs):.2f}"
              f"  near-face {near}")
    if a.json:
        ex = {}
        for b, cs in g.items():
            step = max(1, len(cs) // a.examples)
            ex[b] = cs[::step][:a.examples]
        json.dump(ex, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("examples ->", a.json)


main()
