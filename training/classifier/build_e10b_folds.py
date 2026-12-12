# -*- coding: utf-8 -*-
"""E10 2차 교차 예측 데이터 — 학습 회의마다 "그 회의를 보지 않은" 분류기의 턴별 관련 확률을 얻으려고 5묶음으로 나눈다.

  python3 training/classifier/build_e10b_folds.py

왜: Qwen 호출 시점(분류기 후보)을 학습 회의에서 뽑을 때, 그 회의로 학습한 분류기(D-103)를 쓰면 실제보다 너무 잘 맞혀
    헛호출(안건 안·진행)이 거의 안 나온다. 회의 단위 5묶음으로 나눠, 묶음 k의 회의는 나머지 4묶음으로 학습한 모델이 예측한다.
대상: D-103 분류기와 같은 학습 풀 486건(test 갈래 겹침 69건 제외). 설정은 D-103과 같다(W4, 2에폭).
출력: 데이터/e10b_folds/F{k}/{train,valid,dev_in}.jsonl  — dev_in = 묶음 k 회의의 모든 턴(라벨 없음, 예측 대상)
      데이터/e10b_folds/_folds.json
"""
import io, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_e10b as B

OUT = '데이터/e10b_folds'
K = 5
SEED = 20261120
WIN = 4


def main():
    info = json.load(io.open(f'{B.OUT}/_정보.json', encoding='utf-8'))
    pool = sorted(set(f[:-3] for f in os.listdir(B.LLM_DIR) if f.startswith('SDSC') and f.endswith('.md'))
                  - set(info['dropped_test_area']))
    rnd = random.Random(SEED)
    order = pool[:]; rnd.shuffle(order)
    fold = {c: i % K for i, c in enumerate(order)}
    rows = {c: B.rows_of(f'{B.LLM_DIR}/{c}.md', WIN, 'train') for c in pool}
    os.makedirs(OUT, exist_ok=True)
    for k in range(K):
        d = f'{OUT}/F{k}'
        os.makedirs(d, exist_ok=True)
        others = [c for c in pool if fold[c] != k]
        va_m = set(random.Random(SEED + k).sample(others, round(len(others) * B.VALID_FRAC)))
        tr = [r for c in others if c not in va_m for r in rows[c]]
        va = [r for c in others if c in va_m for r in rows[c]]
        te = [r for c in pool if fold[c] == k for r in rows[c]]
        B.dump(f'{d}/train.jsonl', tr, ['id', 'agenda', 'window', 'label'])
        B.dump(f'{d}/valid.jsonl', va, ['id', 'agenda', 'window', 'label'])
        B.dump(f'{d}/dev_in.jsonl', te, ['id', 'agenda', 'window'])
        print(f'F{k}: 학습 {len(tr):,} · 확인 {len(va):,} · 예측 대상 {len(te):,} ({sum(fold[c] == k for c in pool)}회의)')
    json.dump({'k': K, 'seed': SEED, 'win': WIN, 'pool': len(pool), 'fold': fold},
              io.open(f'{OUT}/_folds.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
