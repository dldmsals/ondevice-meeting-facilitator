# data_pipeline — 데이터 만들기

| 폴더 | 무엇 |
|---|---|
| `generation/` | 일상 대화 말뭉치 → 재료 카드 → LLM으로 3~5인 회의 합성 (561건 + 사교 보충) |
| `labeling/` | 사람 구간 라벨 묶음 · 웹 라벨링 페이지 · LLM 구간 라벨링 · 라벨 모으기 |
| `noise/` | 받아쓰기 잡음 넣기 (학습 데이터가 실제 받아쓰기 글에도 버티게) |

- 원본 말뭉치(국립국어원 · AI Hub)와 만든 데이터는 재배포할 수 없어 저장소에 넣지 않는다. 코드만 있다.
- 스크립트의 데이터 경로(`데이터/…`)는 원래 맥 프로젝트 폴더 기준이다. 그 폴더 맨 위에서 실행한다.
- 말겹침 정답(E35) · 결정 정답 검토(E38)처럼 한 실험에서만 쓴 라벨 도구는 `experiments/`에 둔다.

## generation/

| 파일 | 하는 일 |
|---|---|
| `build_cache.py` | 말뭉치를 한 번 훑어 재료용 캐시 만들기 |
| `make_material.py` | 대화 1건 → 회의 생성용 재료 카드 |
| `make_prompt_input.py` | 재료 카드(본 안건) + 다른 분야 대화(딴 얘기) → 프롬프트 재료 블록 |
| `generate.py` | 재료 블록 + 프롬프트 → Anthropic API → 회의 1건 |
| `pilot.py` | 재료 N개로 시험 생성 + 품질 점검 |
| `run_all.py` | 561건 본생성 (멈춰도 이어서) |
| `run_social.py` | 사교 보충 회의 생성 (D-095) |

API 키는 환경변수 `ANTHROPIC_API_KEY`로만 받는다. 파일에 적지 않는다.

## labeling/

| 파일 | 하는 일 |
|---|---|
| `make_label_pack.py` · `make_segment_pack.py` | 사람 라벨링 묶음 (1차 · 구간 방식 v1.2) |
| `make_label_web.py` · `web/template.html` | 묶음으로 웹 라벨링 페이지 만들기 (결과 `web/label.html`은 회의 글이 들어가 git에 안 올림) |
| `pull_web_labels.py` | 웹 페이지에서 받은 라벨을 묶음 파일로 옮겨 쓰기 |
| `collect_labels.py` · `collect_segments.py` | 라벨 읽기 → 구간 목록 · 매 턴 창 데이터 (학습 코드 · 서비스 검사가 같이 씀) |
| `llm_label.py` | LLM 구간 라벨링 (사람 라벨 = 평가, LLM 라벨 = 학습, D-073) |
| `wf_salvage.py` | 라벨링 에이전트가 파일 대신 글로 답한 경우 꺼내 쓰기 |

## noise/

| 파일 | 하는 일 |
|---|---|
| `stt_noise.py` | 깨끗한 생성 회의에 받아쓰기 오류를 섞어 분류기 · Qwen 학습 · 평가 (D-109) |
