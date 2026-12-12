# -*- coding: utf-8 -*-
"""E35 (12-06): 말겹침·말 끊기 정답 라벨 세트 만들기.

  python3 experiments/diarization/E35_overlap_labels/make_label_set.py ~/겹침라벨_1205            (원자료/<이름>/ 아래에 보드에서 가져온 파일)
만드는 것 (모두 같은 폴더, 맥 전용 — iCloud 폴더 밖):
  <이름>.wav   audio.pcm 2채널 16kHz 그대로
  data.js      녹음마다 시스템 화자 막대(runs), 후보(events), 진행 보조 목소리 구간(tts), 앞뒤 받아쓰기
  index.html   라벨 페이지(experiments/diarization/E35_overlap_labels/label_tool.html 복사)
그리고 프로젝트 쪽 실험/E35_말겹침_정답/후보수.json 에 숫자만(받아쓰기 없음).

후보 = 시스템 화자 판단(diar.jsonl, 20ms마다 spk)에서 화자가 바뀐 곳.
  - 같은 사람 말 사이 JOIN_S 이하 끊김(무음·미등록 방향 -1)은 이어 붙인다.
  - A→B→A에서 B가 SHORT_S 미만이고 BACK_S 안에 A가 돌아오면 '짧게'(맞장구·짧은 끼어듦 후보) 하나로 묶는다.
  - 나머지 바뀜은 '넘김' 후보. 판정기 추측은 넣지 않는다(사람이 보지 않게).
"""
import json, os, shutil, sys, wave

NAMES = ['2-02', '1126b', 'rec3']
TITLES = {'2-02': '2-02 (12-01 실시간 회의, 2명, 가정)', '1126b': '1126b (11-26 시연, 3명, 학생)', 'rec3': 'rec3 (11-19 대본 회의, 3명)'}
JOIN_S, SHORT_S, BACK_S = 0.3, 1.5, 0.5
PRE_S, POST_S, MAX_WIN = 4.0, 3.0, 14.0
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))


def load(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.startswith('{')]


def runs_of(diar, t0):
    runs = []                                            # [spk, 시작초, 끝초]
    for r in diar:
        sp = r.get('spk')
        if sp is None or sp < 0:
            continue
        t = (r['t_ms'] - t0) / 1000
        if runs and runs[-1][0] == sp and t - runs[-1][2] <= JOIN_S + 0.03:
            runs[-1][2] = t + 0.02
        else:
            runs.append([sp, t, t + 0.02])
    return runs


def events_of(runs):
    ev, i = [], 1
    while i < len(runs):
        a, b = runs[i - 1], runs[i]
        if a[0] == b[0]:                                  # 같은 사람이 쉬었다 다시 — 바뀜 아님
            i += 1
            continue
        nxt = runs[i + 1] if i + 1 < len(runs) else None
        if nxt and nxt[0] == a[0] and b[2] - b[1] < SHORT_S and nxt[1] - b[2] <= BACK_S:
            ev.append({'kind': '짧게', 't': b[1], 'end': b[2], 'a': a[0], 'b': b[0], 'gap': b[1] - a[2]})
            i += 2
        else:
            ev.append({'kind': '넘김', 't': b[1], 'end': b[2], 'a': a[0], 'b': b[0], 'gap': b[1] - a[2]})
            i += 1
    return ev


def text_near(utts, spk, t, before):
    if before:                                            # A가 t 직전에 한 말
        c = [u for u in utts if u['spk'] == spk and u['s'] < t + 0.3 and u['e'] > t - 8]
        return max(c, key=lambda u: u['s'])['text'] if c else ''
    c = [u for u in utts if u['spk'] == spk and u['e'] > t - 0.3 and u['s'] < t + 4]
    return min(c, key=lambda u: u['s'])['text'] if c else ''


def main():
    out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/겹침라벨_1205')
    src = os.path.join(out, '원자료')
    recs, counts = [], {}
    for nm in NAMES:
        d = os.path.join(src, nm)
        a = json.load(open(os.path.join(d, 'audio.json')))
        t0 = a['start_ms']
        pcm = open(os.path.join(d, 'audio.pcm'), 'rb').read()
        dur = len(pcm) / (a['rate'] * a['channels'] * 2)
        with wave.open(os.path.join(out, f'{nm}.wav'), 'wb') as w:
            w.setnchannels(a['channels']); w.setsampwidth(2); w.setframerate(a['rate']); w.writeframes(pcm)
        seats = json.load(open(os.path.join(d, 'seats.json')))
        names = seats.get('names') or [f'참석자 {i + 1}' for i in range(len(seats.get('seat_doa', [])))]
        runs = runs_of(load(os.path.join(d, 'diar.jsonl')), t0)
        utts = [{'spk': u['spk'], 's': (u['start_ms'] - t0) / 1000, 'e': (u['end_ms'] - t0) / 1000, 'text': u.get('text', '')}
                for u in load(os.path.join(d, 'utts.jsonl')) if u.get('ev') == 'utt' and u.get('spk') is not None]
        tts = [[(e['play_wall_ms'] - t0) / 1000, (e['play_wall_ms'] - t0) / 1000 + e.get('dur_s', 0)]
               for e in load(os.path.join(d, 'fac.jsonl')) if e.get('ev') == 'fac_tts' and e.get('play_wall_ms')]
        evs = events_of(runs)
        for k, e in enumerate(evs, 1):
            e['id'] = f'{nm}-{k:03d}'
            e['a_text'] = text_near(utts, e['a'], e['t'], True)
            e['b_text'] = text_near(utts, e['b'], e['t'], False)
            s = max(0.0, e['t'] - PRE_S)
            e['win'] = [round(s, 2), round(min(dur, s + MAX_WIN, max(e['t'] + POST_S, e['end'] + 2.0)), 2)]
            e['tts'] = any(x[0] - 1 <= e['t'] <= x[1] + 1 for x in tts)
            for key in ('t', 'end', 'gap'):
                e[key] = round(e[key], 2)
        recs.append({'name': nm, 'title': TITLES[nm], 'wav': f'{nm}.wav', 'dur': round(dur, 2), 'names': names,
                     'runs': [[r[0], round(r[1], 2), round(r[2], 2)] for r in runs], 'tts': [[round(x, 2) for x in t] for t in tts],
                     'events': evs})
        counts[nm] = {'길이_초': round(dur, 1), '사람': len(names), '말소리_막대': len(runs),
                      '후보': len(evs), '넘김': sum(e['kind'] == '넘김' for e in evs), '짧게': sum(e['kind'] == '짧게' for e in evs),
                      '진행보조_목소리_근처': sum(e['tts'] for e in evs)}
        print(nm, counts[nm])
    js = json.dumps({'version': 'E35 v1 (12-06)', 'recordings': recs}, ensure_ascii=False).replace('<', '\\u003c')
    open(os.path.join(out, 'data.js'), 'w', encoding='utf-8').write('window.E35 = ' + js + ';\n')
    shutil.copy(os.path.join(HERE, 'label_tool.html'), os.path.join(out, 'index.html'))
    os.makedirs(os.path.join(out, '라벨'), exist_ok=True)
    p = os.path.join(PROJ, '실험', 'E35_말겹침_정답', '후보수.json')
    json.dump({'설정': {'JOIN_S': JOIN_S, 'SHORT_S': SHORT_S, 'BACK_S': BACK_S}, '녹음': counts}, open(p, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('→', out, '·', p)


if __name__ == '__main__':
    main()
