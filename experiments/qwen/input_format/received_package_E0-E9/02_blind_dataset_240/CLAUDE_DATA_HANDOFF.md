# Claude에게 전달할 메시지 — Qwen 실험용 합성 회의 데이터 사용 설명

네가 앞서 설계한 Q1~Q6 실험에 사용할 **합성 회의 데이터**를 전달한다. **실험 자체는 이미 설계했으므로 새로운 실험 계획을 세우지 말고**, 파일의 역할을 정확히 구분하여 기존 실험에서 사용해 줘.

## 1. 가장 중요한 보안/평가 구분

- **Qwen에 입력해도 되는 파일:** `qwen_input_dev.jsonl`(형식 선택 단계), `qwen_input_test.jsonl`(최종 검증 단계), Q6용 `meeting_full_M01.json`, `meeting_full_M02.json`, `meeting_full_M07.json`, `meeting_full_M08.json`.
- **Qwen에게 절대 보내면 안 되는 정답 파일:** `qwen_answer_key_dev.csv`, `qwen_answer_key_test.csv`, `meeting_full_M01_key.csv`, `meeting_full_M02_key.csv`, `meeting_full_M07_key.csv`, `meeting_full_M08_key.csv`.
- 정답 파일은 **추론이 완료된 뒤 로컬 채점 코드에서만** 사용한다. `gold_label`, `gold_agenda_id`, `change_start_turn_id`, `min_context_turns`, `rationale`, `difficulty_tags` 등 정답 관련 정보를 프롬프트, few-shot 예시, 모델 캐시의 예시 텍스트, 모델 입력 로깅 등에 섞지 않는다.
- `human_review_30_blind.csv`는 정답이 비어 있는 사람 검수용 표이며 Qwen 입력이 아니다. `dataset_summary.json`은 제작·검증 내역이다.

## 2. 데이터 규모와 dev/test 사용 순서

- 10개 분야/회의 맥락, 총 240개 **독립 판단 창**: dev 160개(M01~M06), test 80개(M07~M10). 회의 도메인은 분리했지만 **동일 meeting_id의 판단 창들이 하나의 시간적으로 연결된 원본 회의에서 연속 추출된 것은 아니다**. 서로 다른 분기 시나리오를 같은 회의 안건에 대하여 만든 것이다. 10개 완전한 회의 녹취록이라고 해석하지 말 것.
- 클래스: dev SHIFT 48 / OFF 40 / SOCIAL 40 / CURRENT 32; test SHIFT 24 / OFF 20 / SOCIAL 20 / CURRENT 16.
- `turns_since_change`: CURRENT를 제외한 각 분할에서 1~8턴이 **균등 분포**한다(dev 각 16개, test 각 8개).
- **dev 입력으로만** Q1~Q5의 형식, N, 게이트 등을 고른다. `test` 정답은 최종 확정 전 참고하거나 반복 튜닝에 사용하지 말 것. Q6에서는 M01/M02를 개발용, M07/M08을 최종 점검용으로 구분한다.
- JSONL은 한 줄에 한 사례다. `sample_id`를 기준으로 입력과 정답 행을 나중에 연결한다.

## 3. JSONL 입력 필드

| 필드 | 의미 |
|---|---|
| `sample_id` | 예: `D001`(개발), `T001`(평가). 채점 조인용 식별자 |
| `meeting_id` | M01~M10: 공유 안건/도메인 식별자 |
| `agenda_list` | `agenda_id`, `title`, `keywords`(3개), `description`(한 문장). Q2의 제목/키워드/설명 비교에 사용 |
| `current_agenda_id` | 해당 가상 판단 시점에서 시스템이 보유하고 있다고 가정한 현재 안건 |
| `trigger_time_sec` | 마지막 발언 종료 시각, 회의 시작 기준 초 |
| `seconds_since_last_intervention` | 직전 개입 후 경과 초. 쿨다운 관련 입력 비교에 사용 |
| `turns` | 각 표본 **15턴**: 이전 14턴 + 마지막 판단 대상 1턴. 각 발언은 `turn_id`, `speaker`, `start_sec`, `end_sec`, `text`, `classifier_output`을 포함 |

**모델에 모든 필드를 그대로 직렬화하여 보낼 필요는 없다.** Q1~Q5 조건에 따라 필요한 정보만 투영해서 짧게 보내되, *같은 `sample_id`를 비교하는 실험 조건마다 원본 발언 내용과 안건 의미는 동일하게 유지*한다.

- 마지막 턴 `turns[-1]`이 **현재 판단할 발언**이며 모든 사례에서 `classifier_output=1`이다.
- CURRENT도 마지막 출력이 1이다. 이는 KoELECTRA의 **오탐**을 의도적으로 모의한 것이다. CURRENT를 SHIFT/OFF/SOCIAL 중 하나로 강제하면 오개입 위험이 생길 수 있다.
- `classifier_output` 0/1은 **모의 신호이며 실제 학습된 KoELECTRA 출력이 아니다**. 이상적 기준 추적값을 넣었고, 네가 설계한 지연(1~2턴)·오류(10~20%) 버전은 이 값에서 별도 시뮬레이션한다. 라벨 자체를 직접 조회해서 입력을 수정하지 않는다.
- `start_sec`와 `end_sec`는 ASR final을 가정한 연속적 발언 시각이다. 각 판단 창 안에서 미래 턴은 없다. 60초/120초 윈도는 **마지막 발언 종료 시각**을 기준으로 고른다.
- N턴 비교 시 관례를 명시한다. 이 파일은 **과거 14턴 + 현재 1턴**이므로 '현재 포함 12턴'과 '과거 12턴 + 현재'를 모두 재구성할 수 있다. 모든 비교 조건에서 같은 정의를 사용한다.

## 4. 정답 CSV 필드 (로컬 채점 전용)

`qwen_answer_key_{dev|test}.csv`에는 각 `sample_id`의 `gold_label`(SHIFT/OFF/SOCIAL/CURRENT), SHIFT 목표 `gold_agenda_id`, 실제 변화 시작 위치 `change_start_turn_id`, 변화 후 턴 수 `turns_since_change`, `min_context_turns`, `evidence_turn_ids`(세미콜론 구분), `difficulty_tags`, `ambiguous`, `gold_intervene_cooldown120`, `rationale`가 있다.

- SHIFT만 `gold_agenda_id`가 채워진다. CURRENT는 주제가 바뀌지 않으므로 변화 시작/경과 턴이 빈칸이다.
- `gold_intervene_cooldown120`은 **OFF이고 경과 시간이 120초 이상인 경우만 1**인 단순 시간 게이트 정답이다. '연속 2턴 이탈', 20초 지속 등 추가 게이트의 정답은 아니다.
- `min_context_turns`는 합성 과정에서 **마지막 의미 앵커의 위치**를 기준으로 만든 **작성자의 초기 추정**이다. 독립적인 사람이 실제로 측정하여 확인한 최소 문맥 길이가 아니다. 정확도의 확정적 상한/하한이나 모델의 성공 보증으로 간주하지 말고, 판단 차이와 사람 검수 대상을 분석하기 위한 보조 메타데이터로 사용해라.
- `ambiguous=1` 및 오래 전 앵커/대명사 기반 사례는 별도로 집계해라. 복잡한 사례는 사람이 라벨을 다르게 볼 수 있으므로 사람 검수를 권장한다.
- `human_review_30_blind.csv`에는 dev 입력 중 30개 sample_id와 비어 있는 검수 칸만 있다. 검수자에게 **입력 JSONL의 해당 사례만** 보여 주고, 정답 CSV는 보이지 말아라. 제2 라벨러가 입력한 값은 모델 예측과 별도로 비교하면 된다.

## 5. Q6 연속 회의용 파일

- `meeting_full_M01.json` + `meeting_full_M01_key.csv` : dev 시퀀스
- `meeting_full_M02.json` + `meeting_full_M02_key.csv` : dev 시퀀스
- `meeting_full_M07.json` + `meeting_full_M07_key.csv` : test 시퀀스
- `meeting_full_M08.json` + `meeting_full_M08_key.csv` : test 시퀀스

각 JSON은 65개 발언의 **한 개 연결된 회의**이며 `initial_agenda_id`부터 시작한다. 정답 CSV의 `gold_state`는 `AGENDA`(이 경우 `gold_agenda_id` 존재) / `OFF` / `SOCIAL`이다. `turn_id`로 조인한다. 연속 회의 중 안건 변화, 짧은/긴 사교 대화, 다른 업무 이탈과 복귀가 모두 들어 있다.

**연속 회의의 `classifier_output`은 독립 판단 창의 모의 출력과 정의가 조금 다르다.** 안건 전환이 확정되는 첫 발언에서는 1을 내고, 시스템의 현재 안건이 정답대로 갱신되었다고 가정한 뒤 이어지는 같은 안건 발언에는 0을 준다. OFF/SOCIAL 동안은 1이다. 따라서 Q6에서는 실제 Qwen 안건 갱신 성공/실패에 따라 분류기 입력 상태가 달라질 수 있으므로 `classifier_output`을 참고 시나리오로 보고, 완전한 폐회로 분류기 시뮬레이션 결과로 과신하지 않는다.

## 6. 이 데이터의 용도와 해석 한계

- 모든 발언은 **사람이 직접 녹음한 회의가 아니라 작성된 합성 텍스트**다. 문장 일부는 표현 조합으로 만들어졌으므로 실제 회의보다 부자연스럽거나 반복적일 수 있다.
- 이 파일은 **입력 형식끼리의 상대 비교, 파이프라인 응답 지연 비교, 오류 유형 분석을 위한 통제된 벤치마크**다. 실제 회의 정확도나 일반화 성능을 보여 주는 자료는 아니다.
- test를 반복 사용하여 프롬프트를 수정하면 홀드아웃의 의미가 없어지므로 최종 검증에 한정한다.
- 이번 인수인계 요청은 **데이터 설명과 사용 구분만**이다. 별도의 실험 재설계나 구현 계획을 새로 제안하지 않아도 된다.
