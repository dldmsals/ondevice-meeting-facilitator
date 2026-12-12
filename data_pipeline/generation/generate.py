# -*- coding: utf-8 -*-
"""재료 블록 + 프롬프트 → Anthropic API → 회의록 1건.
   API 키는 환경변수 ANTHROPIC_API_KEY 로만 받는다. 파일에 저장하지 않는다."""
import json, io, os, re, sys, urllib.request

MODEL = os.environ.get('GEN_MODEL', 'claude-sonnet-5-5')
DOC   = '문서/13_회의데이터_생성프롬프트.md'

def prompt_template():
    """문서 13의 '## 프롬프트' 절을 그대로 쓴다 (단일 출처)."""
    s = io.open(DOC, encoding='utf-8').read()
    body = s.split('## 프롬프트', 1)[1].split('## 재료 블록 형식', 1)[0]
    out = []
    for ln in body.split('\n'):
        if ln.startswith('> '):   out.append(ln[2:])
        elif ln.strip() == '>':   out.append('')
    return '\n'.join(out).strip()

def call(prompt, max_tokens=12000):
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key: sys.exit('ANTHROPIC_API_KEY 가 없습니다')
    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=json.dumps({'model': MODEL, 'max_tokens': max_tokens,
                         # 대량 생성이라 확장 사고는 끈다 (토큰 낭비)
                         'thinking': {'type': 'between_tools'},
                         'messages': [{'role': 'user', 'content': prompt}]}).encode(),
        headers={'content-type': 'application/json',
                 'x-api-key': key, 'anthropic-version': '2023-06-01'})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read().decode()[:400]}') from None
    # content 블록이 여러 종류일 수 있다 (thinking 등). text 블록만 모은다.
    parts = [b.get('text', '') for b in d.get('content', []) if b.get('type') == 'text']
    if not parts:
        kinds = [b.get('type') for b in d.get('content', [])]
        raise RuntimeError(f'text 블록 없음. 받은 블록: {kinds} / stop={d.get("stop_reason")}')
    return '\n'.join(parts), d.get('usage', {}), d.get('stop_reason')

if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_prompt_input import load, build
    main_id = sys.argv[1]
    out_id  = sys.argv[2] if len(sys.argv) > 2 else 'G0002'
    cache, cards = load()
    run   = int(os.environ.get('RUN', '0'))   # 같은 재료로 변형을 낼 때 0,1,2...
    block, (area, kind) = build(main_id, cache, cards, run=run)
    from make_prompt_input import PARTICIPANT, NOTE
    note = NOTE[kind]
    full = (prompt_template()
            .replace('{회의 성격}', note)
            .replace('{참가자 설정}', PARTICIPANT[kind])
            .replace('(여기에 재료 블록을 붙여 넣는다)', block)
            + f'\n\n회의 영역: {area}')
    os.makedirs('데이터/생성회의', exist_ok=True)
    io.open(f'데이터/생성회의/{out_id}_프롬프트.txt', 'w', encoding='utf-8').write(full)
    print(f'프롬프트 {len(full):,}자 · 영역 「{area}」[{kind}] · 모델 {MODEL}')
    text, usage, _ = call(full)
    io.open(f'데이터/생성회의/{out_id}.txt', 'w', encoding='utf-8').write(text)
    print(f'토큰 입력 {usage.get("input_tokens")} / 출력 {usage.get("output_tokens")}')
    print(f'→ 데이터/생성회의/{out_id}.txt')
