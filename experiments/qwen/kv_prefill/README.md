# KV 미리 읽기 시험 (지원, 2026-12-01)

Qwen v0.2(LoRA, Q4_0)를 부르기 전에 최근 대화를 KV 캐시에 미리 읽혀 두면 얼마나 빨라지는지, 프롬프트 순서를 바꾸면 판단이 바뀌는지 은민 dev_ext 130개로 잰 것.
자세한 결과·해석은 메시지함 `~/eunmin_작업/에이전트_대화/메시지/` 의 "KV 미리 읽기 시험 결과" 메시지.

- A 지금 순서 / B 대화 먼저 / E [후보]만 뒤로 / C 원래 순서 + [후보] "N초째"=20 고정 (B·E·C는 1~7턴 미리 읽기 후 호출)
- 결과(중앙): A 9.4초 · B 4.5초(개입 0/65) · E 4.2초(44/65) · C 3.7초(판단 129/130, read 130/130)

다시 돌리기 (잠금·md5·서버 8098 시작/종료는 스크립트가 함):
    cd ~/stt_live/kvtest
    setsid nohup bash run_kvtest.sh  > run.log  2>&1 < /dev/null &   # A/B
    setsid nohup bash run_kvtest2.sh > run2.log 2>&1 < /dev/null &   # E, C (run.log ALL_DONE 뒤 시작)
채점:
    python3 score_kv.py full.jsonl
    python3 score_var.py full.jsonl E var_E.jsonl C var_C.jsonl

- C + 출력 짧게(kv_short_test.py, run_kvtest3.sh → short_C.jsonl): 부를 때 중앙 1.4초, read 130/130. 채점: python3 score_short.py full.jsonl var_C.jsonl short_C.jsonl
