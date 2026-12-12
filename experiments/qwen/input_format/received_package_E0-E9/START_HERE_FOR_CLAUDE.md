# Claude 전달용 — Qwen 입력 최적화 실험 자료 구분

## 중요: 파일 세트를 섞지 말 것

- `01_experiment_E0-E9/`에는 기존 E0~E9 실험 계획, `run_qwen_tests.py`, 보조 스크립트, 구형 72개 사례(`pilot_cases.jsonl`, `dev_cases.jsonl`, `holdout_cases.jsonl`)가 포함되어 있다. **이 기존 runner는 구형 72개 사례의 JSON 구조를 기대한다.**
- `02_blind_dataset_240/`에는 신형 독립 블라인드 데이터 `qwen_input_dev.jsonl`(160개), `qwen_input_test.jsonl`(80개) 및 정확히 짝을 이루는 정답 CSV, 연속 회의·정답, 팀원 블라인드 검수 파일이 포함되어 있다.
- 이 통합 ZIP에 들어 있는 모든 정답 CSV는 `02_blind_dataset_240/`의 입력과 같은 생성본이다. 다른 경로에서 가져온 동명·유사 파일과 바꿔 쓰지 않는다.
- 별도 제공된 `qwen_answer_key_dev(1).txt`는 이 신형 240개 데이터의 `qwen_answer_key_dev.csv`와 **sample_id는 같지만 160개 중 113개에서 gold_label이 다르므로 사용하면 안 된다.**

## 실제 사용

1. Qwen에 전달할 텍스트는 항상 요청 파이프라인이 `qwen_input_*.jsonl`에서 필요한 필드만 선별하여 만들어야 한다. 전체 JSONL 파일 자체를 Qwen 프롬프트에 복사할 필요는 없다. 정답 필드는 입력에 없다.
2. 비교/튜닝은 DEV만. 최종 TEST는 설계·프롬프트·규칙 고정 뒤 한 번 실행.
3. Qwen 출력 후 채점에만 해당 split의 `qwen_answer_key_*.csv`를 `sample_id`로 조인. `gold_label`: SHIFT↔AGENDA_SHIFT, OFF↔OFF_AGENDA, SOCIAL↔SOCIAL, CURRENT↔ON_AGENDA.
4. 구형 `run_qwen_tests.py`는 신형 데이터 구조와 호환되지 않는다. 새 240개 사례에 적용하려면 어댑터/파서를 추가해야 한다. 필드 예: `turns[:-1]→history`, `turns[-1]→current_turn`, `seconds_since_last_intervention→elapsed_sec`, `agenda_list[].agenda_id→agenda_list[].id`. 3/4분류, 포맷, 윈도 후보 등 비교 조건과 평가 기준은 E0~E9 계획을 따를 것.
5. 연속 회의 상태 추적은 `meeting_full_*.json`으로 실행. `_key.csv`는 정답으로만 사용하고 Qwen에 입력하지 않는다. `meeting_id`가 같다는 이유로 독립 판단 샘플을 연속 회의라고 가정하지 않는다.
6. 실제 KoELECTRA 미학습으로 `classifier_output`은 시뮬레이션이다. Qwen 실제 추론 정확도와 latency는 RUBIK Pi에서 실행 전엔 알 수 없다.
7. 기존 Qwen 모델과 llama-server 실행 파일 및 설정을 삭제/교체/수정하지 않는다.

## 데이터 무결성

- 신형 DEV: 160건 (M01~M06); SHIFT 48/OFF 40/SOCIAL 40/CURRENT 32.
- 신형 TEST: 80건 (M07~M10); SHIFT 24/OFF 20/SOCIAL 20/CURRENT 16.
- 각 사례는 15턴(최종 판단 대상 턴 포함), 마지막 턴의 `classifier_output=1`.
- 입력/정답은 DEV 및 TEST 각각 `sample_id` 전수 일치 검증됨.

실험 참고 문서는 `01_experiment_E0-E9/EXPERIMENT_PLAN.md`, 새 데이터 형식 설명은 `02_blind_dataset_240/CLAUDE_DATA_HANDOFF.md`를 우선 확인.
