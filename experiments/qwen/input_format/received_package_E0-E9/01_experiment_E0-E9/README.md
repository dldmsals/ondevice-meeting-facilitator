# Qwen 프롬프트/문맥 길이/개입 게이트 실험 패키지

**이 패키지는 테스트 데이터를 생성하고, 이미 실행 중인 Qwen `llama-server`에 요청을 보내는 것만 수행한다.** 기존 보드의 Qwen 모델과 runtime 파일을 삭제·수정·교체하지 않는다. 보드에서 실행한 새 측정 결과는 아직 없다.

## 파일
- `EXPERIMENT_PLAN.md`: 실험 설계, 라벨 판단 기준, 평가 지표, 각 결정의 근거
- `synthetic_cases.jsonl`: 가상 회의 72개, 골드 라벨 포함
- `pilot_cases.jsonl`: 12개 smoke test (도메인 및 4유형 대표)
- `dev_cases.jsonl`: 개발용 48개
- `holdout_cases.jsonl`: 최종 확인용 24개, 개발셋과 시나리오 패턴 분리
- `gate_sequences.jsonl`: 독립적인 게이트 정책 검증용 24개 발화 시퀀스
- `run_qwen_tests.py`: Python 표준 라이브러리만 사용, 보드의 실행 중인 Qwen 서버에 HTTP 요청
- `stateful_sequences.jsonl` 및 `run_stateful_tests.py`: 실제 Qwen 결과로 현재 안건 상태를 갱신하는 다중 턴 실험(정답 상태 강제/closed-loop 비교)
- `summarize_results.py`: 유형별 정확도, Macro-F1, ON→OFF 오탐, P50/P95 지연 자동 요약
- `gate_simulator.py`: 정답 분류를 가정한 개입 규칙 시뮬레이션
- `gate_policy_results.csv`: 현재 시뮬레이션 규칙의 예시 출력(실측 성능 아님)
- `build_fixtures.py`: 테스트 데이터 재생성(원래 데이터 파일을 덮어쓰니 수정 내용 있을 때 주의)

## 먼저 해야 할 일
1. 기존 Qwen llama-server가 실행 중인지 확인한다. HTTP 포트는 환경마다 다르므로 `--endpoint`를 실제 설정에 맞춘다.
2. 보드의 별도 실험 디렉터리로 이 패키지를 복사한다. **기존 Qwen 경로나 runtime은 수정하지 않는다.**
3. 처음에는 **12개 pilot만 실행**하여 결과 파일의 `pred_type`, `error`, `valid_json`, `schema_valid`, `wall_ms`, `predicted_n`을 점검한다.
4. 문제가 없으면 `dev_cases.jsonl`로 한 번에 한 변수만 바꾸는 실험을 수행한다. 파라미터 조합이 많으면 총 호출 건수가 크게 증가하므로 꼭 실험군을 선택해서 실행한다.
5. 프롬프트를 확정한 다음에만 `holdout_cases.jsonl`를 검증용으로 사용한다.

## 실행 예시
실제 서버가 8080 포트일 때:

```bash
# 12개 x 1 형식 x 1 윈도, 4분류 후보
python3 run_qwen_tests.py \
  --dataset pilot_cases.jsonl --limit 0 \
  --mode four --task semantic \
  --formats compact --windows 3 --agenda-styles title_only \
  --time-styles none --response-styles json_object \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --out pilot.csv

# 입력 형식 3종만 비교: 48개 x 3 = 144회 요청
python3 run_qwen_tests.py \
  --dataset dev_cases.jsonl --limit 0 \
  --formats compact,verbose,json --windows 3 \
  --mode four --task semantic \
  --agenda-styles title_only --time-styles none \
  --out format_compare.csv

# 문맥 길이 5종만 비교: 48개 x 5 = 240회 요청
python3 run_qwen_tests.py \
  --dataset dev_cases.jsonl --limit 0 \
  --formats compact --windows 1,3,5,8,adaptive \
  --mode four --task semantic \
  --agenda-styles title_only --time-styles none \
  --out context_compare.csv

# 기존 설계대로 세 분류만 시험: ON_AGENDA는 구조상 예측 불가함을 별도 분석
python3 run_qwen_tests.py --dataset dev_cases.jsonl --limit 0 \
  --mode three --task semantic --formats compact --windows 3 \
  --time-styles none --out three_class_compare.csv

# 시각 전달 방식 비교 (각 시각 조건에서 출력 key 동일: intervene 포함)
python3 run_qwen_tests.py --dataset dev_cases.jsonl --limit 0 \
  --mode four --task combined --time-styles elapsed,boolean,raw \
  --formats compact --windows 3 --out time_compare.csv

# 쿨다운/2턴 확인/2턴+20초 확인 정책 검증 (Qwen 호출 X)
python3 gate_simulator.py

# Qwen 예측을 사용한 안건 상태 갱신: 6개 연속 회의 시퀀스
python3 run_stateful_tests.py --policy closed_loop --out stateful_closed.csv
python3 run_stateful_tests.py --policy teacher_forced --out stateful_teacher.csv

# 모든 비교 실험 CSV의 한눈에 보는 요약
python3 summarize_results.py context_compare.csv --by window
python3 summarize_results.py format_compare.csv --by format
```

`--response-styles json_schema`를 사용할 때는 **현재 보드에 설치된 llama.cpp 빌드의 `response_format` 지원 형태**를 먼저 확인한다. HTTP 200 응답만으로 JSON schema 강제를 증명할 수 없다. `json_object` 모드에서도 자체 JSON 필드 검증이 필수다.

## 기록과 유의점
- `*_compare.csv` 파일은 실제 실행 이후에만 생성된다. 요청이 실패하면 `error` 열을 확인한다.
- `ON_AGENDA` 포함 4분류의 모든 분류 정확도와 3분류의 지원되는 세 클래스만의 정확도를 **분리**해서 비교한다.
- JSON 라벨 및 상태가 잘못돼도 즉시 개입하지 않도록 실제 게이트 구현에서 fail-safe를 설계한다.
- `wall_ms`는 네트워크+큐잉+서버 추론 포함, `prompt_ms` 등은 서버가 제공하는 내부 메트릭(있는 경우).
- 인공 정답은 연구자가 정한 기준이며 **실제 회의 평가 정확도를 보장하지 않는다**.
