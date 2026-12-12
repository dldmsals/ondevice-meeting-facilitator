# -*- coding: utf-8 -*-
"""말하기 직전 검사와 "말하는 때" 기준 채점 (11-24, 사용자: 호출 뒤 약 10초 있다가 개입한다).

실행 흐름:  분류기 '무관' 30초 → 호출(Qwen은 여기까지 본다) → Qwen 답(보드 중위 8.5초, D-108) → 말 끊김 틈 → 말함
말하기 직전 취소 (Qwen이 return이라도):
  1. 되돌림   — 호출 뒤 들어온 턴에 사람이 먼저 되돌리는 말("얘기가 샜네", "다시 돌아와서", "그건 이따 하고")
  2. 회의 끝  — 회의 시작부터 지금까지 마무리 말("오늘은 여기까지", "수고하셨습니다")이 나왔으면 그 뒤로는 끼어들지 않는다
     (생성 회의 400건에서 이 말의 97%가 회의 마지막 10%에 나옴)

  python3 app/intervention/speak_gate.py <pred.jsonl> [--gold dev_ext] [--lat 10] [--reviewed]
     pred: 보드/서버 출력(id, raw). --reviewed: ③ 검토 덧씌우기(실험/E15_Qwen_v01/검토_결과_1124.json)
채점("말하는 때" 기준 정답): 호출 때 정답이 return 이고, 말하기 전 창에 사람의 되돌림이 없고, 회의가 끝나지 않았으면 "말해야 함".
  → 되돌림·회의 끝 규칙은 정답 정의와 검사가 같은 정규식이라, 이 부분은 검사가 맞게 나오는 게 당연하다. 보는 것은
    (가) 몇 개가 바뀌나 (나) Qwen 판단 + 검사를 합친 최종 "말함"이 얼마나 맞나 (다) 실제 설정(30초 이상) 시점만 따로.
턴 시각은 생성 회의라 글자 수로 어림(글자/6.5 + 0.6초, build_qwen_points.turn_sec).
"""
import argparse, io, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'data_pipeline', 'labeling')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'training', 'qwen_lora')); sys.path.insert(0, HERE)

REDIRECT = re.compile(r'(얘기|이야기)가? ?(또 )?샜|돌아가(자|죠|요|ㄹ게|서|볼까)|돌아와서|다시 (본론|안건)|본론으로|그(건|거는|얘기는) (나중에|이따|따로)|얘기는 (그만|이따|나중에)')
CLOSING = re.compile(r'오늘(은| 회의는)? ?(여기까지|이만)|수고(하셨|했어|하셨어|많으셨)|회의 ?(마치|끝내|마무리하)겠|(다들|모두) ?(고생|수고)')


def text(u):
    return u.split(': ', 1)[-1]


def gate(after_call, upto_call):
    """after_call: 호출 뒤 말하기 전까지 들어온 턴들, upto_call: 회의 시작~호출 턴. 취소 이유 또는 None."""
    if any(CLOSING.search(text(u)) for u in upto_call + after_call):
        return '회의 끝'
    if any(REDIRECT.search(text(u)) for u in after_call):
        return '되돌림'
    return None


def window_after(turns, t, lat):
    import build_qwen_points as B
    secs = [B.turn_sec(u) for u in turns]
    acc, out, k = 0.0, [], t
    while k < len(turns) and acc + secs[k] <= lat:
        acc += secs[k]; out.append(turns[k]); k += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pred', nargs='+')
    ap.add_argument('--gold', default='dev_ext')
    ap.add_argument('--lat', type=float, default=10.0)
    ap.add_argument('--reviewed', action='store_true')
    a = ap.parse_args()
    import collect_segments as cs
    gold = {json.loads(l)['id']: json.loads(l) for l in io.open(f'데이터/qwen_v01/{a.gold}.jsonl', encoding='utf-8')}
    rev = {}
    if a.reviewed:
        rev = {x['id']: x for x in json.load(io.open('실험/E15_Qwen_v01/검토_결과_1124.json', encoding='utf-8'))['items']}
    cache = {}
    for path in a.pred:
        pred = {json.loads(l)['id']: json.loads(l) for l in io.open(path, encoding='utf-8')}
        res = {'전체': collections.Counter(), '30초 이상': collections.Counter()}
        why = collections.Counter()
        for i, g in gold.items():
            if i not in pred:
                continue
            conv, t = g['conv'], g['turn']
            if conv not in cache:
                info, _, _, _ = cs.read(f'데이터/라벨링_구간/{conv}.md'); cache[conv] = info['turns']
            T = cache[conv]
            after, upto = window_after(T, t, a.lat), T[:t]
            g_ret = g['gold']['act'] == 'return'
            if i in rev:
                x = rev[i]
                if x['speak'] == '괜찮음':
                    continue                                                # 해도 되고 안 해도 됨 — 셈에서 뺌
                g_ret = x['read'] == 'offtopic' and x['speak'] != '방해'
            reason = gate(after, upto)
            gold_speak = g_ret and reason is None
            try:
                q_ret = json.loads(pred[i]['raw']).get('act') == 'return'
            except Exception:
                q_ret = False
            sys_speak = q_ret and reason is None
            if q_ret and reason:
                why[reason] += 1
            for k in res:
                if k == '30초 이상' and g['dur_s'] < 30:
                    continue
                c = res[k]
                c['pos' if gold_speak else 'neg'] += 1
                c['hit' if (gold_speak and sys_speak) else ('fa' if (sys_speak and not gold_speak) else 'x')] += 1
                c['q_fa'] += q_ret and not g_ret
                c['q_neg'] += not g_ret
        print(f'\n== {os.path.basename(path)} · 말하기까지 {a.lat:.0f}초 · 검토 덧씌우기 {a.reviewed}')
        print(f'  Qwen이 return인데 말하기 전 취소: ' + (', '.join(f'{k} {v}' for k, v in why.items()) or '없음'))
        for k, c in res.items():
            print(f"  [{k}] 말해야 할 때 말함 {c['hit']}/{c['pos']} ({c['hit'] / max(1, c['pos']):.0%}) · "
                  f"말하지 말아야 할 때 말함 {c['fa']}/{c['neg']} ({c['fa'] / max(1, c['neg']):.0%})"
                  f"  (검사 전 Qwen만: 오개입 {c['q_fa']}/{c['q_neg']})")


if __name__ == '__main__':
    main()
