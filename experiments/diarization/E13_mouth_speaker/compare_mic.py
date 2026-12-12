#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1단계(마이크 방향 + 소리 크기) 판단과 카메라 입 움직임을 비교하고(E13 Q1~Q4), 융합 시제품 spk.jsonl을 만든다.

  experiments/diarization/E13_mouth_speaker/.venv/bin/python experiments/diarization/E13_mouth_speaker/compare_mic.py \
      --signals 데이터/녹화/trial01/replay/signals.jsonl --cam 실험/E13_입모양_화자/결과/trial01/cam.jsonl \
      --seats "참석자 1:33.5:6.9,참석자 2:295.2:280.9" --video 데이터/녹화/trial01/replay \
      --out 실험/E13_입모양_화자/결과/trial01

1단계는 보드 코드(app/input/board_live.py)의 Diarizer를 그대로 가져다 돌린다.
정답이 없으므로 "마이크가 확실한 칸"을 임시 정답(은 라벨)으로 쓴다 — 정의는 실험/E13 README §2 (실험 전에 적음).

출력 (--out)
  compare.json      Q1~Q4 수치, 고른 입 기준값, 융합 전후 비교
  spk.jsonl         융합 시제품 결과 (문서/14 §4-4), 20ms마다
  hyp_1단계.rttm, hyp_2단계.rttm   같은 결과를 RTTM으로 (2차 녹화 평가용)
  사례/NN_종류.jpg + 사례.json   1단계와 카메라가 다른 순간의 얼굴 조각 (소리 정보 없이 그림만 — 눈으로 판정용)
"""
import argparse, bisect, collections, importlib.util, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SEAT_TOL = 25.0         # 얼굴 각도 ↔ 자리 카메라 각도 허용 (board_live Diarizer의 tol과 같음)
SURE_DB = 6.0           # 은 라벨: 기준(바닥 + margin)보다 이만큼 더 커야
SURE_WIN = 1.0          # 은 라벨: 직전 이 초 동안 다른 자리·미등록 방향 라벨이 없어야
CAM_STALE = 0.3         # 융합: 이보다 오래된 카메라 프레임은 안 쓴다


BOARD_LIVE = os.path.join(ROOT, '코드', '데모', 'board_live.py')


def load_diarizer():
    spec = importlib.util.spec_from_file_location('board_live', BOARD_LIVE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.Diarizer


def circ(a, b):
    return abs((a - b + 180) % 360 - 180)


def auc(pos, neg):
    """Mann-Whitney AUC (같은 값은 반)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind='mergesort')
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                                  # 같은 값은 평균 순위
        idx = allv == v
        if idx.sum() > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run_stage1(signals, seats, margin):
    Diarizer = load_diarizer()
    dz = Diarizer(len(seats), margin)
    dz.seat_doa = [s['chip'] for s in seats]
    T, DB, FL, RAW, CUR = [], [], [], [], []
    for line in open(signals):
        r = json.loads(line)
        t = r['t_ms'] / 1000
        cur = dz.push(t, r['db'], r['doa'])
        T.append(t); DB.append(r['db']); FL.append(dz.floor); RAW.append(dz.win[-1]); CUR.append(cur)
    return np.array(T), np.array(DB), np.array(FL), RAW, CUR, dz.margin


def load_cam(path, seats):
    F = [json.loads(l) for l in open(path)]
    n, K = len(F), len(seats)
    tv = np.array([f['t_ms'] / 1000 for f in F])
    keys = ('mouth', 'open', 'jaw', 'yaw', 'deg')
    A = {k: np.full((n, K), np.nan) for k in keys}
    box = [[None] * K for _ in range(n)]
    for i, f in enumerate(F):
        for k, s in enumerate(seats):
            best = min(f['faces'], key=lambda x: circ(x['deg'], s['cam']), default=None)
            if best is None or circ(best['deg'], s['cam']) > SEAT_TOL:
                continue
            for key in keys:
                if best.get(key) is not None:
                    A[key][i, k] = best[key]
            box[i][k] = (best['box'], best['strip'], best['deg'])
    return tv, A, box


def motion(series_t, series_v, win=0.6, min_n=3):
    """지난 win초 표준편차 (cam_mouth.py의 mouth와 같은 방식, 다른 값에 적용해 보기용)."""
    out = np.full(len(series_v), np.nan)
    for i in range(len(series_v)):
        m = (series_t > series_t[i] - win + 1e-6) & (series_t <= series_t[i]) & ~np.isnan(series_v)
        if m.sum() >= min_n and not np.isnan(series_v[i]):
            out[i] = np.std(series_v[m])
    return out


def silver(T, DB, FL, RAW, CUR, margin):
    """은 라벨: 칸마다 말하는 자리 k, -2 = 확실한 무음, None = 모름."""
    n = len(T)
    lab = [None] * n
    lo = 0
    for i in range(n):
        while T[i] - T[lo] >= SURE_WIN:
            lo += 1
        raws = RAW[lo:i + 1]
        if CUR[i] is not None and CUR[i] >= 0 and DB[i] >= FL[i] + margin + SURE_DB \
                and all(r is None or r == CUR[i] for r in raws):
            lab[i] = CUR[i]
        elif all(r is None for r in raws) and all(DB[j] < FL[j] + margin for j in range(lo, i + 1)):
            lab[i] = -2
    return lab


def events(flags, tv, min_frames=1):
    """연속된 True 프레임 묶음 → [(시작, 끝)] (한 프레임 빈틈은 이어 붙임)."""
    ev, s, last = [], None, None
    for i, f in enumerate(flags):
        if f:
            if s is None:
                s = i
            elif i - last > 2:
                ev.append((s, last)); s = i
            last = i
    if s is not None:
        ev.append((s, last))
    return [e for e in ev if e[1] - e[0] + 1 >= min_frames]


def write_rttm(path, sess, T, labels, seat_no):
    """labels[i] = 그 칸에 말하는 자리 index 목록. 자리별로 이어진 칸을 구간으로."""
    out = []
    for k, no in enumerate(seat_no):
        s = None
        for i in range(len(T) + 1):
            on = i < len(T) and k in labels[i]
            if on and s is None:
                s = i
            elif not on and s is not None:
                a, b = T[s] - 0.02, T[i - 1]
                out.append((a, b - a, no)); s = None
    out.sort()
    with open(path, 'w') as f:
        for a, d, no in out:
            f.write(f'SPEAKER {sess} 1 {a - T[0] + 0.02:.3f} {d:.3f} <NA> <NA> seat{no} <NA> <NA>\n')


def montage(video_dir, cam_box, seats, ev_list, out_dir):
    """사례마다 얼굴 조각을 시간순으로 (행 = 자리, 열 = 프레임). 소리 정보는 넣지 않는다."""
    import cv2
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'app', 'input'))   # cam_mouth.py는 저장소 app/input/
    from cam_mouth import Panorama, crop, mjpeg_frames
    need = sorted({i for e in ev_list for i in e['cols']})
    want, frames = set(need), {}
    for k, jpg in enumerate(mjpeg_frames(os.path.join(video_dir, 'video.mjpeg'))):
        if k in want:
            frames[k] = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if k > need[-1]:
            break
    pano = Panorama(*next(iter(frames.values())).shape[:2])
    os.makedirs(out_dir, exist_ok=True)
    last_box = {}
    for e in ev_list:
        rows = []
        for k in range(len(seats)):
            cells = []
            for i in e['cols']:
                b = cam_box[i][k] or last_box.get(k)
                if cam_box[i][k]:
                    last_box[k] = cam_box[i][k]
                cell = np.zeros((112, 112, 3), np.uint8)
                if b is not None and i in frames:
                    (x, y, w, h), strip, deg = b
                    ext = pano.make(frames[i])
                    xp = deg / 360 * pano.pw
                    if xp < pano.pad / 2:
                        xp += pano.pw                      # 0° 이음매: 덧붙인 쪽에서 온전한 얼굴을 자른다
                    wpx, hpx = w * pano.s, h * pano.s
                    yp = y * pano.s - (pano.b0 if strip else 0)
                    c = crop(ext, xp - wpx / 2, yp, wpx, hpx)
                    cell = cv2.resize(c[48:208, 48:208], (112, 112))     # 가운데(얼굴 부분)만 크게
                if i in e['core']:
                    cv2.rectangle(cell, (0, 0), (111, 111), (0, 200, 255), 2)
                cells.append(cell)
            row = np.hstack(cells)
            label = np.full((112, 70, 3), 255, np.uint8)
            cv2.putText(label, f'seat{seats[k]["no"]}', (4, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
            rows.append(np.hstack([label, row]))
        cv2.imwrite(os.path.join(out_dir, f'{e["n"]:02d}_{e["type"]}.jpg'), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--signals', required=True)
    ap.add_argument('--cam', required=True)
    ap.add_argument('--seats', required=True, help='"이름:칩각도:카메라각도,..." (데모 README 재생 명령과 같은 형식)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--video', help='재생 폴더 — 주면 사례 그림을 만든다')
    ap.add_argument('--lag-ms', type=float, default=50.0, help='영상이 소리보다 늦게 찍히는 시간 (문서/14 §9)')
    ap.add_argument('--margin', type=float, default=12.0)
    ap.add_argument('--session', default='trial01')
    ap.add_argument('--board-live', help='board_live.py 경로 (기본: app/input/board_live.py)')
    ap.add_argument('--max-cases', type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    seats = []
    for s in a.seats.split(','):
        name, chip, cam = s.rsplit(':', 2)
        seats.append({'name': name, 'chip': float(chip), 'cam': float(cam)})
    for no, k in enumerate(sorted(range(len(seats)), key=lambda k: seats[k]['cam']), 1):
        seats[k]['no'] = no                                     # 문서/14 §3: 카메라 각도 작은 순서로 1부터
    K = len(seats)

    if a.board_live:
        global BOARD_LIVE
        BOARD_LIVE = a.board_live
    T, DB, FL, RAW, CUR, margin = run_stage1(a.signals, seats, a.margin)
    tv, A, box = load_cam(a.cam, seats)
    lag = a.lag_ms / 1000
    ta = tv - lag
    ok = (ta >= T[0]) & (ta <= T[-1])
    tick = np.clip(np.searchsorted(T, ta), 0, len(T) - 1)
    LAB = silver(T, DB, FL, RAW, CUR, margin)
    flab = [LAB[tick[i]] if ok[i] else None for i in range(len(tv))]
    M, O, J = A['mouth'], A['open'], A['jaw']
    R = {'session': a.session, 'lag_ms': a.lag_ms, 'frames': int(ok.sum()), 'seats': seats,
         'stage1_ticks': len(T), 'margin_db': margin}

    # ---------- Q1 검출률 ----------
    R['Q1'] = {}
    for k in range(K):
        fr = ok
        R['Q1'][f'seat{seats[k]["no"]}'] = {
            'face_%': round(100 * float((~np.isnan(A['deg'][fr, k])).mean()), 1),
            'mouth_%': round(100 * float((~np.isnan(M[fr, k])).mean()), 1),
            'mouth_%_when_speaking': round(100 * float(np.mean([not np.isnan(M[i, k]) for i in range(len(tv)) if flab[i] == k] or [np.nan])), 1)}

    # ---------- Q2 짝 비교와 AUC ----------
    tvv = tv
    alt = {'mouth(미리 정한 점수)': M,
           'open(입 벌림, 움직임 아님)': O,
           'jaw 움직임(jawOpen 0.6초 표준편차)': np.stack([motion(tvv, J[:, k]) for k in range(K)], 1),
           'open 움직임 1.0초 창': np.stack([motion(tvv, O[:, k], 1.0, 4) for k in range(K)], 1)}
    R['Q2'] = {}
    sp_idx = [i for i in range(len(tv)) if flab[i] is not None and flab[i] >= 0]
    sil_idx = [i for i in range(len(tv)) if flab[i] == -2]
    R['silver_frames'] = {'speaking': len(sp_idx), 'silent': len(sil_idx),
                          **{f'seat{seats[k]["no"]}_speaking': sum(flab[i] == k for i in sp_idx) for k in range(K)}}
    for name, S in alt.items():
        res = {}
        wins = collections.defaultdict(list)
        for i in sp_idx:
            k = flab[i]
            for j in range(K):
                if j != k and not np.isnan(S[i, k]) and not np.isnan(S[i, j]):
                    wins[k].append(1.0 if S[i, k] > S[i, j] else 0.5 if S[i, k] == S[i, j] else 0.0)
        allw = [w for v in wins.values() for w in v]
        res['짝비교_%'] = round(100 * float(np.mean(allw)), 1) if allw else None
        res['짝비교_n'] = len(allw)
        for k in range(K):
            res[f'짝비교_seat{seats[k]["no"]}말할때_%'] = round(100 * float(np.mean(wins[k])), 1) if wins[k] else None
            pos = [S[i, k] for i in sp_idx if flab[i] == k and not np.isnan(S[i, k])]
            neg = [S[i, k] for i in sp_idx + sil_idx if flab[i] != k and not np.isnan(S[i, k])]
            negl = [S[i, k] for i in sp_idx if flab[i] != k and not np.isnan(S[i, k])]
            res[f'AUC_seat{seats[k]["no"]}(말함 vs 들음+무음)'] = None if auc(pos, neg) is None else round(auc(pos, neg), 3)
            res[f'AUC_seat{seats[k]["no"]}(말함 vs 들음)'] = None if auc(pos, negl) is None else round(auc(pos, negl), 3)
        R['Q2'][name] = res

    # 발언 단위: 1단계가 1초 넘게 한 사람으로 이어 정한 구간마다 평균 mouth 비교
    turns, s = [], None
    for i in range(len(T) + 1):
        c = CUR[i] if i < len(T) else None
        if s is not None and (c != CUR[s]):
            if T[i - 1] - T[s] >= 1.0 and CUR[s] >= 0:
                turns.append((T[s], T[i - 1], CUR[s]))
            s = None
        if s is None and c is not None and c >= 0:
            s = i
    tw = []
    for t0, t1, k in turns:
        fi = [i for i in range(len(tv)) if t0 <= ta[i] <= t1]
        mk = np.nanmean(M[fi, k]) if fi and not np.all(np.isnan(M[fi, k])) else np.nan
        mo = [np.nanmean(M[fi, j]) for j in range(K) if j != k and fi and not np.all(np.isnan(M[fi, j]))]
        if not np.isnan(mk) and mo:
            tw.append(1.0 if mk > max(mo) else 0.0)
    R['Q2_발언단위'] = {'발언_n(1단계 1초 이상)': len(turns), '비교가능_n': len(tw),
                     '말한사람_mouth평균이_더큼_%': round(100 * float(np.mean(tw)), 1) if tw else None}

    # ---------- 입 기준값 (개발용: trial01 은 라벨에서 고름) ----------
    pos = [M[i, flab[i]] for i in sp_idx if not np.isnan(M[i, flab[i]])]
    neg = [M[i, k] for i in sp_idx + sil_idx for k in range(K) if flab[i] != k and not np.isnan(M[i, k])]
    best = max(((th, (np.mean(np.array(pos) >= th) + np.mean(np.array(neg) < th)) / 2) for th in np.arange(0.05, 1.0001, 0.05)),
               key=lambda x: x[1])
    th = float(round(best[0], 2))
    R['threshold'] = {'theta': th, 'balanced_acc_%': round(100 * best[1], 1),
                      'TPR_%': round(100 * float(np.mean(np.array(pos) >= th)), 1),
                      'TNR_%': round(100 * float(np.mean(np.array(neg) < th)), 1), 'n_pos': len(pos), 'n_neg': len(neg)}

    # ---------- Q3 시간 어긋남 ----------
    R['Q3'] = {}
    for name, S in (('open', O), ('mouth', M)):
        lags = list(range(-500, 501, 10))
        rk = {}
        for k in range(K):
            act = np.array([max(0.0, DB[i] - FL[i] - margin) if RAW[i] == k else 0.0 for i in range(len(T))])
            act = np.convolve(act, np.ones(10) / 10, mode='same')                   # 200ms로 고르게
            v = S[:, k]; m = ok & ~np.isnan(v)
            cs = []
            for L in lags:
                x = np.interp(tv[m] - L / 1000, T, act)
                cs.append(float(np.corrcoef(v[m], x)[0, 1]))
            j = int(np.nanargmax(cs))
            rk[f'seat{seats[k]["no"]}'] = {'peak_lag_ms': int(lags[j]), 'peak_r': round(cs[j], 3),
                                           'r_at_50ms': round(cs[lags.index(50)], 3), 'r_at_0ms': round(cs[lags.index(0)], 3)}
        R['Q3'][name] = rk

    # ---------- Q4 1단계와 카메라가 다른 순간 ----------
    mov = ~np.isnan(M) & (M >= th)
    stl = ~np.isnan(M) & (M < th)
    def cur_at(i):
        return CUR[tick[i]] if ok[i] else None
    def loud_recent(i):
        j = tick[i]; lo = bisect.bisect_left(T, T[j] - 0.3)
        return any(DB[x] >= FL[x] + margin for x in range(lo, j + 1))
    types = {
        '불일치': [ok[i] and cur_at(i) is not None and cur_at(i) >= 0 and mov[i].sum() == 1 and not mov[i, cur_at(i)]
                and stl[i, cur_at(i)] for i in range(len(tv))],
        '카메라겹침': [ok[i] and loud_recent(i) and mov[i].sum() >= 2 for i in range(len(tv))],
        '미등록방향': [ok[i] and cur_at(i) == -1 for i in range(len(tv))],
        '말소리_입정지': [ok[i] and cur_at(i) is not None and cur_at(i) >= 0 and stl[i, cur_at(i)] and mov[i].sum() == 0
                    for i in range(len(tv))]}
    R['Q4'] = {}
    cases = []
    fps = 1 / np.median(np.diff(tv))
    for name, fl in types.items():
        ev = events(fl, tv, 1)
        ev2 = [e for e in ev if e[1] - e[0] + 1 >= 2]
        cam_says = collections.Counter()
        for i in range(len(tv)):
            if fl[i]:
                cam_says[','.join(f'seat{seats[k]["no"]}' for k in range(K) if mov[i, k]) or '없음'] += 1
        R['Q4'][name] = {'프레임': int(sum(fl)), '초': round(sum(fl) / fps, 1), '묶음': len(ev), '2프레임이상_묶음': len(ev2),
                         '카메라가_움직인다고_본_자리(프레임)': dict(cam_says)}
        if name in ('불일치', '카메라겹침', '미등록방향'):
            for e in sorted(ev2 if name != '미등록방향' else ev, key=lambda e: -(e[1] - e[0]))[:{'불일치': 10, '카메라겹침': 6, '미등록방향': 4}[name]]:
                cases.append((name, e))
    # 1단계 자체 통계
    n_t = len(T)
    R['stage1'] = {'무음_%': round(100 * sum(c is None for c in CUR) / n_t, 1),
                   '미등록_%': round(100 * sum(c == -1 for c in CUR) / n_t, 1),
                   **{f'seat{seats[k]["no"]}_%': round(100 * sum(c == k for c in CUR) / n_t, 1) for k in range(K)}}

    # ---------- 융합 시제품 → spk.jsonl ----------
    fidx = np.searchsorted(ta, T, side='right') - 1                 # 그 칸 이전의 가장 최근 프레임 (지난 것만)
    def cam_moving(i):
        f = fidx[i]
        if f < 0 or T[i] - ta[f] > CAM_STALE:
            return None
        return [k for k in range(K) if mov[f, k]], [k for k in range(K) if stl[f, k]]
    out1, outA, outB, outC = [], [], [], []
    with open(os.path.join(a.out, 'spk.jsonl'), 'w') as fo:
        for i in range(len(T)):
            c = CUR[i]
            cm = cam_moving(i)
            mv = cm[0] if cm else []
            s1 = ('무음', []) if c is None else ('불명', []) if c == -1 else ('확정', [c])
            if c is None:
                sA = ('무음', [])
            elif c == -1:
                sA = ('확정', mv) if len(mv) == 1 else ('겹침', mv) if len(mv) >= 2 else ('불명', [])
            else:
                sA = ('겹침', mv) if len(mv) >= 2 and c in mv else ('확정', [c])
            sB = ('확정', mv) if (c is not None and c >= 0 and len(mv) == 1 and mv[0] != c) else sA
            sC = sA if c == -1 else s1                     # C: 카메라는 1단계가 미등록 방향일 때만 (겹침 표시 없음)
            out1.append(s1); outA.append(sA); outB.append(sB); outC.append(sC)
            src = 'mic' if cm is None else 'mic+cam'
            fo.write(json.dumps({'t_ms': int(round(T[i] * 1000)), 'status': sA[0],
                                 'seats': [seats[k]['no'] for k in sA[1]], 'conf': None, 'src': src}, ensure_ascii=False) + '\n')
    def dist(o):
        c = collections.Counter(s for s, _ in o)
        return {k: round(100 * v / len(o), 2) for k, v in c.items()}
    R['fusion'] = {'1단계': dist(out1), '2단계A(마이크 우선)': dist(outA), '2단계B(다르면 카메라)': dist(outB), '2단계C(불명일 때만 카메라)': dist(outC),
                   'A가_1단계와_다른_칸_%': round(100 * sum(x != y for x, y in zip(out1, outA)) / len(T), 2),
                   'B가_1단계와_다른_칸_%': round(100 * sum(x != y for x, y in zip(out1, outB)) / len(T), 2),
                   'C가_1단계와_다른_칸_%': round(100 * sum(x != y for x, y in zip(out1, outC)) / len(T), 2),
                   '카메라_없음_칸_%(얼굴프레임 0.3초 넘게 지남)': round(100 * sum(cam_moving(i) is None for i in range(len(T))) / len(T), 2)}
    write_rttm(os.path.join(a.out, 'hyp_1단계.rttm'), a.session, T, [s[1] for s in out1], [s['no'] for s in seats])
    write_rttm(os.path.join(a.out, 'hyp_2단계.rttm'), a.session, T, [s[1] for s in outA], [s['no'] for s in seats])

    # ---------- 사례 그림 ----------
    ev_list = []
    for n, (name, (s, e)) in enumerate(cases, 1):
        cols = list(range(max(0, s - 4), min(len(tv), e + 5)))
        if len(cols) > 16:
            cols = sorted(set(np.linspace(cols[0], cols[-1], 16).astype(int)) | set(range(s, min(e + 1, s + 4))))[:16]
        core = set(range(s, e + 1))
        ev_list.append({'n': n, 'type': name, 'cols': cols, 'core': core,
                        't_ms': [int(tv[s] * 1000), int(tv[e] * 1000)], 'sec_from_start': round(float(tv[s] - T[0]), 1),
                        'stage1': [None if not ok[i] else CUR[tick[i]] for i in cols],
                        'db_over_floor': [None if not ok[i] else round(float(DB[tick[i]] - FL[tick[i]]), 1) for i in cols],
                        'mouth': [[None if np.isnan(M[i, k]) else round(float(M[i, k]), 2) for k in range(K)] for i in cols]})
    if a.video and ev_list:
        montage(a.video, box, seats, ev_list, os.path.join(a.out, '사례'))
    for e in ev_list:
        e['core'] = sorted(e['core'])
        e['stage1'] = [None if x is None else ('미등록' if x == -1 else f'seat{seats[x]["no"]}') for x in e['stage1']]
    json.dump(ev_list, open(os.path.join(a.out, '사례.json'), 'w'), ensure_ascii=False, indent=1, default=int)
    json.dump(R, open(os.path.join(a.out, 'compare.json'), 'w'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(R, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
