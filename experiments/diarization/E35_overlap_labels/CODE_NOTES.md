# 말겹침·말 끊기 (E35)

실험: [실험/E35_말겹침_정답/](../../실험/E35_말겹침_정답/README.md). 맥에서만 돈다. 보드는 원본을 읽어 오기만 한다.

```
보드 세션(audio.pcm · diar.jsonl · utts.jsonl · signals.jsonl · fac.jsonl)
   └ tar로 맥 ~/겹침라벨_1205/원자료/<이름>/ 에 (iCloud 폴더 밖 — 녹음은 보드·맥에만)
make_label_set.py ──▶ ~/겹침라벨_1205/{<이름>.wav, data.js, index.html}   + 실험/E35_말겹침_정답/후보수.json(숫자만)
사람: index.html(= label_tool.html)에서 라벨 → 내보내기 JSON → ~/겹침라벨_1205/라벨/
score_labels.py ──▶ 분류별 수 · 끼어들기 겹침/성격 · E35 §2 판단 규칙 · 두 사람이면 κ
```

## 쓰는 법

```bash
python3 experiments/diarization/E35_overlap_labels/make_label_set.py ~/겹침라벨_1205      # WAV·후보·페이지 다시 만들기 (라벨은 브라우저에 있어 안 지워짐)
open -a "Google Chrome" ~/겹침라벨_1205/index.html       # 파일로 열기 (권장)
python3 experiments/diarization/E35_overlap_labels/score_labels.py ~/겹침라벨_1205        # 라벨/ 안 JSON 집계
```

- 미리보기 서버로 열 때는 `.claude/launch.json`의 `e35-label`(127.0.0.1:8835). 파이썬 서버가 범위 요청을 못 받으므로 페이지가 소리를 통째로 받아 쓴다(처음 몇 초 "소리 불러오는 중…").
- 라벨은 브라우저 localStorage(`e35:<이름>:<녹음>`)에 자동 저장된다. 다른 브라우저로 옮길 때는 내보내기 → 불러오기.
- **라벨과 `data.js`(받아쓰기 포함)는 맥 전용**이다. 보드나 Qwen 프롬프트에 넣지 않는다.

## 후보 뽑는 규칙 (`make_label_set.py`)

| 값 | 뜻 |
|---|---|
| `JOIN_S` 0.3초 | 같은 사람 말 사이 이만큼 이하 끊김(무음·미등록 방향)은 이어 붙인다 |
| `SHORT_S` 1.5초 · `BACK_S` 0.5초 | A→B→A에서 B가 1.5초 미만이고 0.5초 안에 A가 돌아오면 "짧게" 후보 하나 |
| 구간 | 바뀐 곳 4초 앞 ~ 3초 뒤(짧게는 B 끝 + 2초), 최대 14초 |

판정기 추측은 페이지에 넣지 않는다. 사람이 보는 것은 시스템 화자 막대와 앞뒤 받아쓰기뿐이다.
