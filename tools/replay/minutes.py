#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""보드가 받아쓴 발언으로 참가자별 회의록을 만든다. 받아쓰기는 보드가 이미 했으니 여기서는 묶기만 한다 (몇 초).

  python3 tools/replay/minutes.py 세션ID --host <보드 IPv6>    보드에서 가져와 만든다
  python3 tools/replay/minutes.py 세션ID                        이미 가져온 것으로 만든다

입력 (보드 ~/meeting_ai/데모/세션/세션ID/ → 맥 데이터/데모/세션ID/)
  utts.jsonl   발언마다 {spk, start_ms, end_ms, text} — board_live.py가 받아쓴 것. {"ev":"reset"} 줄이 있으면 그 뒤만 쓴다
  seats.json   이름, 자리, 발언 시간
  diar.jsonl   20ms마다 화자 (길이 계산에만 쓴다)
출력
  회의록.md    발언 시간, 시간순 기록, 참가자별 발언, 만든 방법과 한계
"""
import argparse, json, os, subprocess, sys
from datetime import datetime, timedelta, timezone

CTRL = os.path.expanduser('~/.ssh/cm-rubik')
KST = timezone(timedelta(hours=9))
ROOT = '데이터/데모'


def fetch(sid, host, root=ROOT):
    d = os.path.join(root, sid)
    os.makedirs(d, exist_ok=True)
    for f in ('utts.jsonl', 'seats.json', 'diar.jsonl'):
        subprocess.run(['scp', '-q', '-o', f'ControlPath={CTRL}',
                        f'ubuntu@[{host}]:meeting_ai/데모/세션/{sid}/{f}', os.path.join(d, f)],
                       check=(f != 'diar.jsonl'), timeout=60)
    return d


def mmss(s):
    s = max(0, s)
    return f'{int(s // 60):02d}:{int(s % 60):02d}'


def build(d):
    seats = json.load(open(os.path.join(d, 'seats.json'), encoding='utf-8'))
    names = seats['names']
    rows = [json.loads(l) for l in open(os.path.join(d, 'utts.jsonl'), encoding='utf-8') if l.strip()]
    cut = max((i for i, r in enumerate(rows) if r.get('ev') == 'reset'), default=-1)
    # 받아쓰기 둘이 동시에 돌아 끝난 순서대로 쌓이므로, 말한 시각 순으로 다시 놓는다
    utts = sorted((r for r in rows[cut + 1:] if r.get('ev') == 'utt' and 0 <= r['spk'] < len(names)),
                  key=lambda u: u['start_ms'])
    t0 = rows[cut]['t_ms'] if cut >= 0 else (utts[0]['start_ms'] if utts else 0)
    t_end = max((u['end_ms'] for u in utts), default=t0)
    dp = os.path.join(d, 'diar.jsonl')
    if os.path.exists(dp):
        with open(dp) as f:
            for line in f:
                pass
        try:
            t_end = max(t_end, json.loads(line)['t_ms'])
        except (ValueError, KeyError, NameError):
            pass
    talk = seats.get('total_s') or [0] * len(names)
    tot = sum(talk) or 1
    when = datetime.fromtimestamp(t0 / 1000, KST)
    rel = lambda ms: (ms - t0) / 1000

    L = [f'# 회의록 — {when:%Y-%m-%d %H:%M}', '',
         f'- 길이 {mmss((t_end - t0) / 1000)} · 참석 {len(names)}명 ({", ".join(names)}) · 발언 {len(utts)}개', '',
         '## 발언 시간', '', '| 참석자 | 말한 시간 | 비율 | 발언 수 |', '|---|---|---|---|']
    for i, n in enumerate(names):
        L.append(f'| {n} | {mmss(talk[i])} | {talk[i] / tot * 100:.0f}% | {sum(1 for u in utts if u["spk"] == i)} |')
    L += ['', '## 참석자별 발언', '']
    for i, n in enumerate(names):
        L += [f'### {n}', '']
        L += [f'- [{mmss(rel(u["start_ms"]))}] {u["text"]}' for u in utts if u['spk'] == i] or ['- (발언 없음)']
        L.append('')
    L += ['## 시간순 기록', '']
    L += [f'**[{mmss(rel(u["start_ms"]))}] {names[u["spk"]]}** {u["text"]}  ' for u in utts]
    L += ['', '## 만든 방법과 한계', '',
          f'- **모든 처리를 보드(RUBIK Pi 3)에서 했다.** 화자는 마이크 방향(XVF3800 칩)과 소리 크기로 정했고(1단계), '
          + ('받아쓰기는 SenseVoice-small(int8, sherpa-onnx)로 했다' if seats.get('stt') == 'sensevoice' else
             f'받아쓰기는 whisper.cpp {seats.get("model", "base")} 모델로 했다'
             + (f'(발언 길이 + {seats["ac_margin"]:g}초만 분석, `-ac`)' if seats.get('ac_margin') else ''))
          + '. 원본 소리는 저장하지 않았다.',
          '- 화자가 바뀌거나 0.8초 넘게 말이 끊기면 발언 하나로 끊어 받아썼다. 8초가 넘으면 나눴다.',
          '- 두 사람이 겹쳐 말하면 소리가 큰 한 사람에게 붙는다. 1초 미만의 맞장구나 아주 작은 소리는 받아쓰지 않았다(발언 시간에는 들어간다).',
          '- base 모델의 한국어 글자 오류는 팀원 측정으로 약 9.6%다. 이름이나 낱말이 틀리게 적힌 곳이 있을 수 있다.', '']
    out = os.path.join(d, '회의록.md')
    open(out, 'w', encoding='utf-8').write('\n'.join(L))
    return out, len(utts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sid')
    ap.add_argument('--host', help='보드 IPv6. 주면 보드에서 가져온다')
    ap.add_argument('--root', default=ROOT)
    a = ap.parse_args()
    d = fetch(a.sid, a.host, a.root) if a.host else os.path.join(a.root, a.sid)
    out, n = build(d)
    print(f'회의록: {out}  (발언 {n}개)')


if __name__ == '__main__':
    main()
