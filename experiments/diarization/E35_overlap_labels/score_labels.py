# -*- coding: utf-8 -*-
"""E35 (12-06): 말겹침 라벨 집계 — 라벨 페이지에서 내보낸 JSON을 읽어 분류별 수와 E35 README §2 판단 규칙을 낸다.

  python3 experiments/diarization/E35_overlap_labels/score_labels.py ~/겹침라벨_1205 [라벨 JSON ...]     (JSON을 안 주면 <폴더>/라벨/*.json 전부)
라벨 다는 사람마다 가장 늦게 내보낸 파일 하나만 쓴다. 두 사람이면 같은 후보끼리 κ(끼어들기 4·5 vs 아님, 8분류)도 낸다.
받아쓰기는 출력하지 않는다(숫자만) — 결과를 README에 옮겨도 된다.
"""
import collections, glob, json, os, sys

LAB = {1: '정상 넘김', 2: '맞장구', 3: '같이 웃음·동시', 4: '끼어들기(겹쳐서)', 5: '끼어들기(쉰 틈)', 6: '시도(못 가져감)', 7: '화자 판단 틀림', 8: '모르겠음'}
OV = {'q': '들림', 'w': '안 들림', 'e': '모름'}
NAT = {'a': '가로채기', 's': '돕기'}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    d = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/겹침라벨_1205')
    files = sys.argv[2:] or sorted(glob.glob(os.path.join(d, '라벨', '*.json')))
    data = json.loads(open(os.path.join(d, 'data.js'), encoding='utf-8').read().split('=', 1)[1].rstrip().rstrip(';'))
    kind = {e['id']: e['kind'] for r in data['recordings'] for e in r['events']}
    sysn = {r['name']: len(r['events']) for r in data['recordings']}
    by = {}
    for f in files:
        o = json.load(open(f, encoding='utf-8'))
        if o.get('labeler') and (o['labeler'] not in by or o['exported_at'] > by[o['labeler']]['exported_at']):
            by[o['labeler']] = o
    if not by:
        print('라벨 파일 없음:', os.path.join(d, '라벨'))
        return
    for who, o in by.items():
        print(f'\n## {who} ({o["exported_at"][:16]})')
        tot = collections.Counter(); intr = collections.Counter(); sys_lab = collections.Counter(); human = collections.Counter()
        print('\n| 녹음 | 시스템 후보 | 다 닮 | 사람이 더함 | ' + ' | '.join(LAB.values()) + ' |\n|---|---|---|---|' + '---|' * len(LAB))
        for nm, rr in o['recordings'].items():
            L = rr.get('labels', {})
            done = {k: v for k, v in L.items() if v.get('label')}
            c = collections.Counter(v['label'] for v in done.values())
            tot.update(c)
            for k, v in done.items():
                if k in kind:
                    sys_lab[(kind[k], v['label'])] += 1
                else:
                    human[v['label']] += 1
                if v['label'] in (4, 5, 6):
                    intr[(v['label'], v.get('ov'), v.get('nat'))] += 1
            print(f"| {nm} | {sysn.get(nm, '?')} | {sum(1 for k in done if k in kind)} | {len(rr.get('added', []))} | "
                  + ' | '.join(str(c.get(k, 0)) for k in LAB) + ' |')
        print('| 합계 | ' + str(sum(sysn.values())) + ' | | | ' + ' | '.join(str(tot.get(k, 0)) for k in LAB) + ' |')
        print('\n시스템 후보 종류 × 라벨:')
        for kd in ('넘김', '짧게'):
            print(f'  {kd}: ' + ', '.join(f'{LAB[k]} {sys_lab[(kd, k)]}' for k in LAB if sys_lab[(kd, k)]))
        print('  사람이 더한 곳: ' + (', '.join(f'{LAB[k]} {n}' for k, n in sorted(human.items())) or '없음'))
        print('\n끼어들기(4·5·6) 자세히 — 소리 겹침 · 성격:')
        for (lb, ov, nat), n in sorted(intr.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2]))):
            print(f'  {LAB[lb]} · 겹침 {OV.get(ov, "?")} · {NAT.get(nat, "?")}: {n}')
        # 판단 규칙 (README §2)
        n45, n5 = tot[4] + tot[5], tot[5]
        nsys = sum(n for (kd, _), n in sys_lab.items()); n7 = sum(n for (kd, lb), n in sys_lab.items() if lb == 7)
        print('\n판단 규칙:')
        print(f'  끼어들기(4·5) {n45}건 → ' + ('10건 미만: 지시 녹음·다른 녹음을 먼저 더한다' if n45 < 10 else '10건 이상: 정밀도 잴 수 있음'))
        if n45:
            print(f'  그중 쉰 틈(5) {n5}/{n45} = {n5 / n45:.0%} → ' + ('절반 이상: "앞사람 말 끝남" 판단 먼저, 빔 에너지 기록은 뒤로' if n5 * 2 >= n45 else '겹친 것이 절반 넘음: 빔 에너지·방향 기록(2단계) 먼저'))
        if nsys:
            print(f'  시스템 후보 중 화자 판단 틀림(7) {n7}/{nsys} = {n7 / nsys:.0%} → ' + ('30% 이상: 화자 판단부터 고친다' if n7 / nsys >= 0.3 else '30% 미만'))
        ovs = collections.Counter(v.get('ov') for rr in o['recordings'].values() for v in rr.get('labels', {}).values() if v.get('label'))
        print('  소리 겹침: ' + ', '.join(f'{OV.get(k, "?")} {n}' for k, n in ovs.items()))
    if len(by) >= 2:
        a, b = list(by)[:2]
        A = {k: v for rr in by[a]['recordings'].values() for k, v in rr.get('labels', {}).items() if v.get('label') and k in kind}
        B = {k: v for rr in by[b]['recordings'].values() for k, v in rr.get('labels', {}).items() if v.get('label') and k in kind}
        both = sorted(set(A) & set(B))
        k2 = kappa([(A[k]['label'] in (4, 5), B[k]['label'] in (4, 5)) for k in both])
        k8 = kappa([(A[k]['label'], B[k]['label']) for k in both])
        print(f'\n## 두 사람 일치 ({a} · {b}, 같은 시스템 후보 {len(both)}개)')
        if k2 is not None:
            print(f'  κ 끼어들기(4·5) vs 아님 = {k2:.2f} → ' + ('0.6 이상: 정답으로 쓴다' if k2 >= 0.6 else '0.6 미만: 기준을 고쳐 다시 단다'))
            print(f'  κ 8분류 = {k8:.2f}')


if __name__ == '__main__':
    main()
