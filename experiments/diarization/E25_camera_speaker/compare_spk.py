# -*- coding: utf-8 -*-
"""같은 녹음의 두 화자 판정(예: 실시간 마이크만 vs 다시 돌린 카메라+마이크)을 발언 시각으로 맞대 비교 (11-30 E25).

  python3 experiments/diarization/E25_camera_speaker/compare_spk.py <기준 utts.jsonl> <새 board_live 출력 jsonl> [--names 참석자A,참석자B]
새 출력의 발언마다 기준에서 시간이 가장 많이 겹치는 발언의 화자와 비교하고, 신호 줄의 cam(카메라로 정함)·ov(겹침) 비율도 센다.
"""
import argparse, collections, json


def load_utts(p):
    return [u for u in (json.loads(l) for l in open(p, encoding='utf-8') if l.startswith('{')) if u.get('ev') == 'utt']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('base'); ap.add_argument('new'); ap.add_argument('--names', default='')
    a = ap.parse_args()
    names = a.names.split(',') if a.names else []
    nm = lambda s: names[s] if 0 <= s < len(names) else f'spk{s}'
    B, N = load_utts(a.base), load_utts(a.new)
    sig = [json.loads(l) for l in open(a.new, encoding='utf-8') if l.startswith('{"t_ms"')]
    sp = [s for s in sig if s.get('spk') is not None and s['spk'] >= 0]
    print(f"말소리 칸 {len(sp)} · 카메라로 정한 칸 {sum(1 for s in sig if s.get('cam'))} · 겹침 칸 {sum(1 for s in sig if s.get('ov'))}")
    same = diff = 0
    rows = []
    for u in N:
        ov = [(min(u['end_ms'], b['end_ms']) - max(u['start_ms'], b['start_ms']), b) for b in B]
        ov = [x for x in ov if x[0] > 0]
        if not ov:
            continue
        b = max(ov, key=lambda x: x[0])[1]
        cam = sum(1 for s in sig if u['start_ms'] <= s['t_ms'] <= u['end_ms'] and s.get('cam'))
        tot = sum(1 for s in sig if u['start_ms'] <= s['t_ms'] <= u['end_ms'] and s.get('spk') is not None and s['spk'] >= 0)
        if b['spk'] == u['spk']:
            same += 1
        else:
            diff += 1
        rows.append((u, b, cam, tot))
    print(f'발언 {same + diff}개: 같음 {same} · 바뀜 {diff}')
    for u, b, cam, tot in rows:
        flag = '  ' if b['spk'] == u['spk'] else '★ '
        print(f"{flag}{nm(b['spk']):4s}→{nm(u['spk']):4s} 카메라 {cam:3d}/{tot:3d}칸  {u['text'][:44]}")


if __name__ == '__main__':
    main()
