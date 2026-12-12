#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XVF3800 칩에서 방향·말소리 값을 20ms마다 읽어 JSONL로 쓴다 (문서/14 §4-1).

  doa_logger.py <출력.jsonl> [--period-ms 20] [--duration 초]

읽는 방법은 Seeed reSpeaker_XVF3800_USB_4MIC_ARRAY/python_control/xvf_host.py를 따른다.
vendor 제어 요청, wValue = 0x80 | cmdid, wIndex = resid, 길이 = 개수 × 크기 + 1(상태 바이트).
"""
import argparse, collections, json, math, signal, struct, sys, time
import usb.core

VID, PID = 0x2886, 0x001A
CTRL_IN_VENDOR_DEVICE = 0xC0
STATUS_OK, STATUS_RETRY = 0, 64

# 이름: (resid, cmdid, 개수, struct 한 칸)
PARAMS = {
    'DOA_VALUE':                   (20, 18, 2, 'H'),  # [방향 0~359°, 말소리 1/0]
    'AUDIO_MGR_SELECTED_AZIMUTHS': (35, 11, 2, 'f'),  # 라디안 [처리된 방향, 자동 선택 빔]. 말소리 없으면 NaN
    'AEC_SPENERGY_VALUES':         (33, 80, 4, 'f'),  # 빔별 말소리 에너지. 0보다 크면 말소리
}

def read(dev, name):
    resid, cmdid, n, f = PARAMS[name]
    length = n * struct.calcsize(f) + 1
    for _ in range(100):
        r = dev.ctrl_transfer(CTRL_IN_VENDOR_DEVICE, 0, 0x80 | cmdid, resid, length, 1000)
        if r[0] == STATUS_OK:
            return struct.unpack('<' + f * n, bytes(r[1:length]))
        if r[0] != STATUS_RETRY:
            raise RuntimeError(f'{name}: 상태 코드 {r[0]}')
        time.sleep(0.001)
    raise RuntimeError(f'{name}: 재시도 100회 초과')

def clean(x):
    return None if math.isnan(x) else round(x, 4)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--period-ms', type=float, default=20)
    ap.add_argument('--duration', type=float, default=0, help='초. 0이면 멈출 때까지')
    a = ap.parse_args()

    dev = usb.core.find(idVendor=VID, idProduct=PID)
    if dev is None:
        sys.exit('[doa] XVF3800을 찾지 못했다')

    stop = False
    def on_signal(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    period = a.period_ms / 1000
    t_end = time.monotonic() + a.duration if a.duration else None
    nxt, prev, late, gaps = time.monotonic(), None, 0, []
    errors, streak = collections.Counter(), 0
    with open(a.out, 'w', encoding='utf-8', buffering=1) as fo:
        while not stop and (t_end is None or time.monotonic() < t_end):
            t_ms = time.time_ns() // 1_000_000          # 문서/14 §2: 보드 UTC 벽시계, epoch ms
            # USB 오류로 죽으면 그 뒤 방향 기록이 통째로 사라진다. 오류가 난 칸만 비우고 계속 돈다.
            # (test03: 녹음이 끝나며 소리 전송이 멈추는 순간 제어 요청이 I/O 오류를 받았다)
            vals = {}
            for name in PARAMS:
                try:
                    vals[name] = read(dev, name)
                except (usb.core.USBError, RuntimeError) as e:
                    errors[f'{name}: {e}'[:80]] += 1
            if 'DOA_VALUE' in vals:
                streak = 0
                doa, speech = vals['DOA_VALUE']
                sel = vals.get('AUDIO_MGR_SELECTED_AZIMUTHS')
                spe = vals.get('AEC_SPENERGY_VALUES')
                fo.write(json.dumps({'t_ms': t_ms, 'doa': doa, 'speech': speech,
                                     'sel_az': [clean(x) for x in sel] if sel else [None, None],
                                     'spenergy': [clean(x) for x in spe] if spe else [None] * 4}) + '\n')
                if prev is not None:
                    gaps.append(t_ms - prev)
                prev = t_ms
            else:
                streak += 1
                if streak % 50 == 0:                     # 1초 넘게 계속 실패하면 장치를 다시 찾는다
                    dev = usb.core.find(idVendor=VID, idProduct=PID) or dev
            nxt += period
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:                                        # 밀리면 따라잡지 않고 다음 주기부터 다시 맞춘다
                late += 1
                nxt = time.monotonic()
    if gaps:
        gaps.sort()
        print(f'[doa] {len(gaps) + 1}줄 · 간격 중위 {gaps[len(gaps) // 2]}ms · 최대 {gaps[-1]}ms · 늦음 {late}회'
              f' · USB 오류 {sum(errors.values())}회', file=sys.stderr)
    for k, v in errors.most_common(5):
        print(f'[doa]   오류 {v}회 — {k}', file=sys.stderr)

if __name__ == '__main__':
    main()
