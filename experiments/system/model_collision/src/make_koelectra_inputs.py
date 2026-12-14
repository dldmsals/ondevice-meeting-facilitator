#!/usr/bin/env python3
"""Generate 100 synthetic meeting snippets (25 per class) for the KoELECTRA load test.
Each item is agenda + 3-5 recent utterances so that it is roughly 64-128 KoELECTRA tokens.
Labels are only for bookkeeping; the classification head is untrained (load test only)."""
import json, random, sys

random.seed(7)
AGENDA = "모바일 앱 v2.0 출시 일정 확정"
CUR = ["QA 회귀 테스트가 목요일까지 끝나면 화요일 출시는 가능할 것 같습니다",
       "iOS 심사 제출을 수요일 오전으로 당기면 일정에 여유가 생깁니다",
       "결제 모듈 버그 세 건이 남아 있어서 그것부터 정리해야 합니다",
       "출시 체크리스트 중에 아직 서명 안 된 항목이 두 개 있어요",
       "안드로이드 빌드는 이미 스토어에 올릴 준비가 끝났습니다",
       "출시 당일 모니터링 담당자를 누구로 할지 정해야 할 것 같아요",
       "롤백 계획도 문서로 정리해서 공유해 두는 게 좋겠습니다",
       "화요일 오전 열 시에 단계적 배포를 시작하는 걸로 하죠"]
REL = ["그런데 출시 후에 고객센터 문의가 늘어날 텐데 대응 인력은 충분한가요",
       "이번 버전 릴리즈 노트 문구는 마케팅팀이랑 같이 검토해야 할 것 같아요",
       "지난번 v1.5 출시 때 서버 부하 문제가 있었는데 이번에도 대비해야겠죠",
       "출시 이후 첫 주 지표를 어떤 기준으로 볼지도 미리 정해 두면 좋겠어요",
       "앱 아이콘 변경 건은 출시랑 같이 나갈지 다음 업데이트로 미룰지 정해야 합니다",
       "베타 테스터 피드백 중에 온보딩 화면이 길다는 의견이 많았어요"]
NEW = ["다음 분기 채용 계획도 이번 회의에서 같이 이야기해 보면 어떨까요",
       "사무실 이전 일정이 확정됐다는데 그것도 안건으로 올려야 할 것 같습니다",
       "내년 예산안 초안을 이번 주까지 제출해야 한다고 재무팀에서 연락이 왔어요",
       "신규 파트너사 계약 조건 검토도 급한데 따로 시간을 잡을까요",
       "보안 감사 결과가 나왔는데 조치 항목이 꽤 많아서 논의가 필요합니다",
       "고객 데이터 보관 정책을 바꿔야 한다는 법무팀 의견이 있었어요"]
OFF = ["어제 축구 경기 보셨어요 마지막에 역전골 들어간 거 진짜 대단했어요",
       "점심 메뉴 뭐로 할까요 근처에 새로 생긴 국밥집 괜찮다던데요",
       "주말에 날씨가 좋다고 해서 등산이나 가 볼까 생각 중이에요",
       "요즘 넷플릭스에서 보는 드라마가 있는데 결말이 너무 궁금해요",
       "회의실 에어컨이 너무 세서 좀 추운데 온도 좀 올려도 될까요",
       "우리 집 고양이가 요즘 밥을 잘 안 먹어서 병원에 가 봐야 할 것 같아요",
       "다음 달 연휴에 제주도 가려고 하는데 숙소 추천해 주실 분 있나요"]
SPK = ["A", "B", "C", "D"]


def item(label, pool, n_main):
    # earlier turns are on the current agenda, the last n_main turns come from the class pool
    if pool is CUR:
        utts = random.sample(CUR, 5)
    else:
        utts = random.sample(CUR, 5 - n_main) + random.sample(pool, n_main)
    turns = " ".join(f"[{random.choice(SPK)}] {u}." for u in utts)
    return {"label": label, "text": f"[안건] {AGENDA} [대화] {turns}"}


def main():
    out = []
    for label, pool in (("CURRENT_AGENDA", CUR), ("RELATED_BRANCH", REL), ("NEW_AGENDA", NEW), ("OFF_TOPIC", OFF)):
        for i in range(25):
            it = item(label, pool, 3)
            it["id"] = f"{label[:3]}_{i + 1:02d}"
            out.append(it)
    json.dump({"note": "synthetic test inputs for inference load only; labels not used by the untrained head",
               "classes": ["CURRENT_AGENDA", "RELATED_BRANCH", "NEW_AGENDA", "OFF_TOPIC"], "items": out},
              open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(out), "items")


if __name__ == "__main__":
    main()
