# -*- coding: utf-8 -*-
"""STT 잡음 흉내 (11-24) — 깨끗한 생성 회의 대화에 받아쓰기 오류를 섞어, Qwen·분류기가 오타가 있어도 같은 답을 내도록 학습·평가한다.

근거: 3명 녹화 rec3_1119a의 SenseVoice 결과를 정답 대본과 맞대 본 오류(회의 부분 글자 오류율 10.1%, 진행기록 11-24).
  · 비슷한 소리로 바뀜   닭꼬치→다 코치, 제안→제한, 조교님→주은님, 막혀요→박혀요, 굽는→굶는
  · 소리 나는 대로       (받침이 다음 'ㅇ' 자리로 넘어감) 했어요→해써요
  · 띄어쓰기·빠짐        닭꼬치랑캔, 재료 구매→재료구, 한 개에→한 개
  · 더듬음 반복          목요 목요일, 열 열한시, 수고하하셨어요
  · 발언 경계            두 사람 말이 한 줄로, 문장 끝이 다음 사람 줄로 넘어감(46발언→40줄), 화자 표시 틀림
  · 이상한 글자          네对
안건 목록은 사람이 입력하므로 건드리지 않는다. 라벨은 깨끗한 원문 기준 그대로 쓴다.

  python3 data_pipeline/noise/stt_noise.py calib                          세기(level)별 실제 글자 오류율을 재서 보여 준다
  python3 data_pipeline/noise/stt_noise.py demo [--level 0.10]            예시
  python3 data_pipeline/noise/stt_noise.py qwen <in.jsonl> <out.jsonl> --cer 0.10 --seed 1   Qwen 입력([최근 대화] 아래만)
    (--cer 0.05/0.10/0.15 = 목표 글자 오류율, level 0.07/0.14/0.21로 바꿔 씀. rec3 실측 10.1%)
  python3 data_pipeline/noise/stt_noise.py cls  <in.jsonl> <out.jsonl> --cer 0.10 --seed 1 [--frac 0.5]   분류기 창('window'), --frac은 일부만
"""
import io, json, random, re, sys

CHO = list('ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ')
JUNG = list('ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ')
JONG = [''] + list('ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ')
CHO_SIM = [set('ㄱㄲㅋ'), set('ㄷㄸㅌ'), set('ㅂㅃㅍ'), set('ㅈㅉㅊ'), set('ㅅㅆ'), set('ㄴㄹ'), set('ㅁㅂ'), set('ㅇㅎ')]
JUNG_SIM = [set('ㅐㅔ'), set('ㅒㅖ'), set('ㅓㅗ'), set('ㅕㅛ'), set('ㅙㅚㅞ'), set('ㅢㅣㅡ'), set('ㅜㅡ'), set('ㅘㅏ'), set('ㅝㅓ')]
JONG_SIM = [set(['', 'ㄴ', 'ㅇ', 'ㅁ']), set(['', 'ㄱ', 'ㄷ', 'ㅂ']), set(['', 'ㄹ']), set(['ㅅ', 'ㅆ', 'ㄷ'])]
LIAISON = {j: j for j in 'ㄱㄲㄴㄷㄹㅁㅂㅅㅆㅈㅊㅋㅌㅍ'}       # 받침 → 다음 첫소리 (ㅇ 자리로)
REAL_WORD, SYL = 3.0, 0.12        # 낱말당 실제 단어 바꾸기 계수 · 글자당 자모 오타 계수 — 바뀜 오류의 절반 이상이 실제 단어(11-24, rec3처럼)
CER_LEVEL = {0.10: 0.175}            # 목표 글자 오류율 → level (calib 학습 대화 70개: 0.17→9.7%, 0.18→10.7%). 사용자 11-24: 10%로 간다
JUNK = ['对', '的', '嗯', '呃', 'ん', 'の']
FILLER = ['어', '음', '아', '그', '응']


def split_syl(c):
    o = ord(c) - 0xAC00
    if not 0 <= o < 11172:
        return None
    return o // 588, (o % 588) // 28, o % 28


def join_syl(a, b, c):
    return chr(0xAC00 + a * 588 + b * 28 + c)


def similar(x, groups, rng):
    for g in groups:
        if x in g and len(g) > 1:
            return rng.choice(sorted(g - {x}))
    return x


def syl_noise(word, p, rng):
    """한 낱말 안 글자 바꾸기 + 소리 나는 대로."""
    s = list(word)
    for i, c in enumerate(s):
        t = split_syl(c)
        if not t or rng.random() >= p:
            continue
        a, b, j = t
        r = rng.random()
        if r < 0.35:
            a = CHO.index(similar(CHO[a], CHO_SIM, rng))
        elif r < 0.65:
            b = JUNG.index(similar(JUNG[b], JUNG_SIM, rng))
        elif r < 0.85:
            j = JONG.index(similar(JONG[j], JONG_SIM, rng))
        else:                                              # 받침을 다음 'ㅇ' 첫소리로 넘김
            nt = split_syl(s[i + 1]) if i + 1 < len(s) else None
            if nt and nt[0] == CHO.index('ㅇ') and JONG[j] in LIAISON:
                s[i + 1] = join_syl(CHO.index(LIAISON[JONG[j]]), nt[1], nt[2]); j = 0
            else:
                j = JONG.index(similar(JONG[j], JONG_SIM, rng))
        s[i] = join_syl(a, b, j)
    return ''.join(s)


VOCAB_FILE = '데이터/qwen_v03/_stt_vocab.json'
_VOCAB = None


def vocab():
    """생성 회의(본생성+사교보충, 라벨링 dev/test 36건 제외)의 띄어쓰기 단위 한글 낱말 중 2번 이상 나온 것."""
    global _VOCAB
    if _VOCAB is None:
        import glob, os, collections
        if os.path.exists(VOCAB_FILE):
            _VOCAB = set(json.load(io.open(VOCAB_FILE, encoding='utf-8')))
        else:
            held = {m['conv'] for m in json.load(io.open('데이터/라벨링_구간/_표본.json', encoding='utf-8'))['meetings']}
            c = collections.Counter()
            for f in glob.glob('데이터/생성회의/본생성/SDSC*.txt') + glob.glob('데이터/생성회의/사교보충/SDSC*.txt'):
                if os.path.basename(f)[:-4] in held:
                    continue
                t = io.open(f, encoding='utf-8').read().split('[회의록]', 1)[-1]
                for l in t.split('\n'):
                    for w in l.split(': ', 1)[-1].split():
                        w = re.sub(r'[^가-힣]', '', w)
                        if 2 <= len(w) <= 6:
                            c[w] += 1
            _VOCAB = {w for w, n in c.items() if n >= 2}
            os.makedirs(os.path.dirname(VOCAB_FILE), exist_ok=True)
            json.dump(sorted(_VOCAB), io.open(VOCAB_FILE, 'w', encoding='utf-8'), ensure_ascii=False)
    return _VOCAB


def real_word_swap(w, rng):
    """비슷한 소리(자모 하나)로 바꾼 것 중 실제로 쓰이는 낱말이 있으면 그것으로 (막혀요→박혀요). 없으면 None."""
    core = re.match(r'^([가-힣]+)(.*)$', w)
    if not core or len(core[1]) < 2:
        return None
    body, tail = core[1], core[2]
    V = vocab(); cands = []
    for i, ch in enumerate(body):
        t = split_syl(ch)
        if not t:
            continue
        a, b, j = t
        alts = [(x, b, j) for g in CHO_SIM if CHO[a] in g for x in (CHO.index(y) for y in g if y != CHO[a])]
        alts += [(a, x, j) for g in JUNG_SIM if JUNG[b] in g for x in (JUNG.index(y) for y in g if y != JUNG[b])]
        alts += [(a, b, x) for g in JONG_SIM if JONG[j] in g for x in (JONG.index(y) for y in g if y != JONG[j])]
        for aa, bb, jj in alts:
            nw = body[:i] + join_syl(aa, bb, jj) + body[i + 1:]
            if nw in V and nw != body:
                cands.append(nw)
    if cands:
        return rng.choice(sorted(set(cands))) + tail
    for j in JOSA_SWAP:                                                    # 조사를 떼고 다시 (비용이→비용 → …+이)
        if body.endswith(j) and len(body) - len(j) >= 2:
            r = real_word_swap(body[:-len(j)], rng)
            if r:
                return r + j + tail
    return None


JOSA_SWAP = ('에서', '까지', '부터', '으로', '이랑', '하고', '처럼', '은', '는', '이', '가', '을', '를', '도', '로', '에', '와', '과', '만', '요')


def text_noise(text, level, rng):
    words = text.split(' ')
    out = []
    for w in words:
        if not w:
            continue
        r = rng.random()
        if r < level * 0.20 and len(w) <= 2 and len(words) > 3:           # 짧은 낱말 빠짐
            continue
        if r < level * 0.35 and len(w) >= 3:                               # 끝 글자 잘림 (재료 구매→재료구)
            w = w[:-1]
        if rng.random() < level * REAL_WORD:                                # 실제 단어로 바뀜 (rec3 오류 대부분이 이쪽)
            w = real_word_swap(w, rng) or w
        w = syl_noise(w, level * SYL, rng)
        r2 = rng.random()
        if r2 < level * 0.08 and len(w) >= 2:                              # 더듬음: 앞부분 반복
            k = 1 if len(w) <= 3 else 2
            w = w[:k] + ' ' + w
        elif r2 < level * 0.12 and len(w) >= 3:                            # 글자 하나 겹침 (수고하하셨어요)
            k = rng.randrange(1, len(w) - 1)
            w = w[:k] + w[k] + w[k:]
        if out and rng.random() < level * 0.5:                             # 띄어쓰기 붙음
            out[-1] = out[-1] + w
        elif len(w) >= 4 and rng.random() < level * 0.15:                  # 낱말 안 띄어쓰기
            k = rng.randrange(2, len(w) - 1); out += [w[:k], w[k:]]
        else:
            out.append(w)
    t = ' '.join(out)
    t = re.sub(r'[,.!?~]', lambda m: m[0] if rng.random() > level * 2 else '', t)   # 문장부호 흔들림
    if rng.random() < level * 0.05:
        t = t + rng.choice(JUNK)
    if rng.random() < level * 0.15:
        t = rng.choice(FILLER) + ' ' + t
    return t


def turns_noise(lines, level, rng, speakers=None):
    """'A: 텍스트' 줄 목록 → 잡음 줄 목록. 마지막 줄(부른 턴)은 남는다."""
    sp, tx = [], []
    for l in lines:
        if ': ' in l:
            a, b = l.split(': ', 1)
        else:
            a, b = '?', l
        sp.append(a); tx.append(b)
    speakers = speakers or sorted(set(sp))
    i = 0
    while i < len(tx) - 1:                                                 # 발언 경계
        r = rng.random()
        if r < level * 0.9:                                                # 다음 사람 말이 이 줄로 합쳐짐
            tx[i] = tx[i] + ' ' + tx[i + 1]; del tx[i + 1]; del sp[i + 1]; continue
        if r < level * 1.6:                                                # 이 줄 끝 1~2낱말이 다음 줄 앞으로
            ws = tx[i].split(' ')
            if len(ws) >= 4:
                k = rng.choice([1, 2])
                tx[i], tx[i + 1] = ' '.join(ws[:-k]), ' '.join(ws[-k:]) + ' ' + tx[i + 1]
        i += 1
    for i in range(len(sp)):                                               # 화자 표시 틀림
        if len(speakers) > 1 and rng.random() < level * 0.8:
            sp[i] = rng.choice([s for s in speakers if s != sp[i]])
    return [f'{a}: {text_noise(b, level, rng)}' for a, b in zip(sp, tx)]


def noisy_var(var, level, rng):
    head, talk = var.split('[최근 대화]\n', 1)
    return head + '[최근 대화]\n' + '\n'.join(turns_noise(talk.split('\n'), level, rng))


# ---------- 글자 오류율 (띄어쓰기·문장부호 뺌) ----------
def cer(ref, hyp):
    n = lambda s: re.sub(r'[\s\.,\?!~·]', '', s)
    a, b = n(ref), n(hyp)
    prev = list(range(len(b) + 1))
    for x in range(1, len(a) + 1):
        cur = [x] + [0] * len(b)
        for y in range(1, len(b) + 1):
            cur[y] = min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (a[x - 1] != b[y - 1]))
        prev = cur
    return prev[-1] / max(1, len(a))


def sample_talks(k=60, seed=0):
    rows = [json.loads(l) for l in io.open('데이터/qwen_v01/train_v02.jsonl', encoding='utf-8')]
    rng = random.Random(seed)
    return [r['var'].split('[최근 대화]\n', 1)[1].split('\n') for r in rng.sample(rows, k)]


def strip_sp(lines):
    return ' '.join(l.split(': ', 1)[-1] for l in lines)


def cmd_calib():
    talks = sample_talks()
    for lv in (0.05, 0.10, 0.15, 0.20):
        rng = random.Random(1)
        v = [cer(strip_sp(t), strip_sp(turns_noise(t, lv, rng))) for t in talks]
        print(f'level {lv:.2f} → 글자 오류율 평균 {sum(v) / len(v):.1%}')


def cmd_demo(level):
    t = sample_talks(1, seed=3)[0]
    print('— 원문'); print('\n'.join(t))
    print(f'— 잡음 level {level}'); print('\n'.join(turns_noise(t, level, random.Random(7))))


def cmd_file(kind, src, dst, level, seed, frac=1.0):
    rng = random.Random(seed)
    n = m = 0
    with io.open(dst, 'w', encoding='utf-8') as f:
        for l in io.open(src, encoding='utf-8'):
            r = json.loads(l)
            if rng.random() >= frac:                                       # --frac: 일부만 잡음 (학습 섞기용)
                r['noise'] = 0.0
                f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1; continue
            m += 1
            if kind == 'qwen':
                if 'var' in r:
                    r['var'] = noisy_var(r['var'], level, rng)
                else:                                                      # 보드 입력 {id, system, user}
                    r['user'] = noisy_var(r['user'], level, rng)
            else:
                r['window'] = '\n'.join(turns_noise(r['window'].split('\n'), level, rng))
            r['noise'] = level
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
    print(f'{n}개 → {dst} (잡음 {m}개 · level {level}, seed {seed})')


def main():
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    if '--cer' in a:                                   # --cer 0.10 → level 0.14
        a += ['--level', str(CER_LEVEL[opt('--cer', 0.10)])]
    if a[0] == 'calib':
        cmd_calib()
    elif a[0] == 'demo':
        cmd_demo(opt('--level', 0.10))
    elif a[0] in ('qwen', 'cls'):
        cmd_file(a[0], a[1], a[2], opt('--level', 0.10), opt('--seed', 1), opt('--frac', 1.0))


if __name__ == '__main__':
    main()
