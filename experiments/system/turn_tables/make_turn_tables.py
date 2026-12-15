# -*- coding: utf-8 -*-
"""Per-turn table (classifier / Qwen / speaker) for each recorded meeting, from the pipeline outputs (read only).
Inputs: scratchpad/eun/*.jsonl (event lines copied from the board). Output: 장치확인/턴별결과/*.txt, *.csv"""
import csv, datetime, json, os

E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eun")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
TAU = 0.30

READ = {"agenda": "현재 안건", "other": "다른 안건", "task": "할 일", "social": "잡담", "offtopic": "이탈", "proc": "진행 말"}
ACT = {"leave": "그냥 둠", "return": "안건으로 돌리기", "switch": "안건 전환"}

MEETINGS = [
    dict(key="rec3_1119a", title="rec3_1119a — 3인 축제 부스 (스크립트 1)", date="2026-11-19 13:52 KST",
         base="rec3_E21.jsonl", base_utts=None, cam="rec3_cam_lag.jsonl", t0=1795063946229,
         names={0: "C", 1: "A", 2: "B"},
         seats="자리 109°=C, 303°=A, 334°=B (스크립트 화자). 카메라: C 122°, A 309°, B 356°",
         run="E21 (11-26, board_live.py 녹음 재생 + facilitator.py, 무관이 기준 시간 이어지면 Qwen). 회의 시작 04:53:39 UTC 이전 발화는 진행 판단 안 함",
         camrun="E25 2차 (11-30, 카메라 0.8초 늦음 보정판, rec3_cam_lag.jsonl)"),
    dict(key="live_1126a", title="live_1126a — 3인 MT 회의 (스크립트 2로 추정), 영상 없음", date="2026-11-26 01:49 KST",
         base="a_live_fac.jsonl", base_utts="a_live_utts.jsonl", cam=None, t0=1795625379575,
         names={0: "참석자1", 1: "참석자2", 2: "참석자3"},
         seats="참석자1 36°, 참석자2 297°, 참석자3 215° (스크립트 A/B/C와의 대응은 기록 없음)",
         run="회의 당시 실시간 실행 (board_live.py + facilitator.py, 무관이 기준 시간 이어지면 Qwen)",
         camrun="없음 (이 녹음은 영상이 없다)"),
    dict(key="live_1126b", title="live_1126b — 3인 MT 회의 (스크립트 2로 추정)", date="2026-11-26 02:13 KST",
         base="b_live_fac.jsonl", base_utts="b_live_utts.jsonl", cam=None, t0=1795626830855,
         names={0: "참석자1", 1: "참석자2", 2: "참석자3"},
         seats="참석자1 31°, 참석자2 280°, 참석자3 218° (스크립트 A/B/C와의 대응은 기록 없음)",
         run="회의 당시 실시간 실행 (board_live.py + facilitator.py, 무관이 기준 시간 이어지면 Qwen, 스피커로 실제 말함)",
         camrun="없음 (영상은 있지만 카메라 화자 분리를 돌린 적 없음)"),
    dict(key="free_goodmeeting_1130", title="free_goodmeeting_1130 — 2인 자유 회의 '좋은 회의'", date="2026-11-30 00:37 KST",
         base="gm_live_fac.jsonl", base_utts="gm_live_utts.jsonl", cam="gm_cam_lag.jsonl", t0=1795966639756,
         names={0: "참석자 A", 1: "참석자 B"},
         seats="마이크 등록 각도 참석자 A 95.9°, 참석자 B 93.4° (거의 같아 마이크만으로는 구분 어려움). 카메라: 참석자 A 134°, 참석자 B 49°",
         run="회의 당시 실시간 실행 (board_live.py + facilitator.py)",
         camrun="E25 2차 (11-30, 카메라 0.8초 늦음 보정판, goodmeeting_cam_lag.jsonl)"),
]


def load(name):
    out = []
    for l in open(os.path.join(E, name), encoding="utf-8"):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass
    return out


def who(spk, names):
    if spk is None:
        return "?"
    if spk == -1:
        return "미등록 방향"
    return names.get(spk, f"spk{spk}")


def mmss(ms, t0):
    s = max(0, (ms - t0) / 1000)
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def cam_speaker(u, cam, names):
    if cam is None:
        return None
    ov = {}
    for c in cam:
        o = min(u["end_ms"], c["end_ms"]) - max(u["start_ms"], c["start_ms"])
        if o > 0:
            ov[c.get("spk")] = ov.get(c.get("spk"), 0) + o
    if not ov:
        return "-"
    dur = max(1, u["end_ms"] - u["start_ms"])
    top = sorted(ov.items(), key=lambda x: -x[1])
    lab = who(top[0][0], names)
    if len(top) > 1 and top[1][1] >= 0.3 * dur:
        lab += "+" + who(top[1][0], names)
    return lab


def build(m):
    ev = load(m["base"])
    utts = load(m["base_utts"]) if m["base_utts"] else [e for e in ev if e.get("ev") == "utt"]
    utts = [u for u in utts if u.get("ev", "utt") == "utt"]
    cam = [e for e in load(m["cam"]) if e.get("ev") == "utt"] if m["cam"] else None
    agendas = next(e["agendas"] for e in ev if e.get("ev") == "fac_ready")
    cls = {e["end_ms"]: e for e in ev if e.get("ev") == "fac_cls"}
    echo = {e["text"] for e in ev if e.get("ev") == "fac_echo"}
    calls = [e for e in ev if e.get("ev") == "fac_call"]
    says = {e["call_end_ms"]: e["text"] for e in ev if e.get("ev") == "fac_say"}
    # processed turns (those the facilitator saw), in order
    proc = [i for i, u in enumerate(utts) if u["end_ms"] in cls]
    tts = [e for e in ev if e.get("ev") == "fac_tts"]
    events = []      # (board ms, line) placed in time order between turns
    qw = {}          # turn index -> list of (call no, read label)
    callat = {}      # turn index -> call info
    for n, c in enumerate(calls, 1):
        k = next((j for j, i in enumerate(proc) if utts[i]["end_ms"] == c["call_end_ms"]), None)
        if k is None:
            continue
        try:
            raw = json.loads(c["raw"])
        except ValueError:
            raw = {}
        rd = READ.get(raw.get("read"), str(raw.get("read")))
        if raw.get("read") == "other" and raw.get("agenda"):
            rd = f"다른 안건(안건{raw['agenda']})"
        win = proc[max(0, k - 7):k + 1]
        for i in win:
            qw.setdefault(i, []).append((n, rd))
        dec = c.get("decision", "")
        dk = ("개입함" if dec == "speak" else "개입 안 함" if dec == "leave" else
              f"안건 {dec.split('→')[1]}로 전환" if dec.startswith("switch") else dec.replace("참음", "참음: 이탈 확신 부족"))
        say = says.get(c["call_end_ms"]) or c.get("say")
        ready = c["call_end_ms"] + (c.get("qwen_ms") or 0)
        play = next((t for t in tts if t["text"] == say and not t.get("_used")), None) if say else None
        if play:
            play["_used"] = True
        callat[proc[k]] = dict(n=n, first=win[0], last=proc[k], read=rd, act=ACT.get(raw.get("act"), raw.get("act")),
                               p=c.get("p_offtopic"), q=c.get("qwen_ms"), dec=dk, run=c.get("dur_s"),
                               say=say, again=c.get("again"), call=c["call_end_ms"], ready=ready, play=play)
        events.append((ready, f"    ◀ Qwen 호출 #{n} 판단 나옴 [{mmss(ready, m['t0'])}] (호출 후 {(ready - c['call_end_ms']) / 1000:.1f}초): {rd}, {ACT.get(raw.get('act'), raw.get('act'))} → {dk}"))
        if say and play:
            ps, pe = play["play_wall_ms"], play["play_wall_ms"] + play["dur_s"] * 1000
            events.append((ps, f"    🔊 실제 음성 #{n} [{mmss(ps, m['t0'])}~{mmss(pe, m['t0'])}] (호출 후 {(ps - c['call_end_ms']) / 1000:.1f}초에 시작, "
                               f"판단 나온 뒤 말이 끊기길 {play.get('waited_s', 0):.1f}초 기다림, {play['dur_s']:.1f}초 동안): \"{say}\""))
        elif say:
            events.append((ready + 1, f"    🔊 개입 멘트 #{n} [{mmss(ready, m['t0'])}쯤] (이 실행은 TTS를 안 켜서 실제 소리 없음, 판단 나온 시각 기준): \"{say}\""))
    num = {i: j + 1 for j, i in enumerate(range(len(utts)))}

    lines, rows = [], []
    lines += [f"# {m['title']}", f"녹음: {m['date']}   시각 [mm:ss]은 녹음 시작부터",
              f"안건: " + " / ".join(f"{i}. {a}" for i, a in enumerate(agendas, 1)),
              f"진행 판단 실행: {m['run']}",
              f"화자 자리: {m['seats']}",
              f"카메라 화자 분리: {m['camrun']}", ""]
    lines += ["읽는 법",
              "- 분류기: 1 = 현재 안건과 무관(관련도 < 0.70), 0 = 관련. 괄호는 현재 안건 기준 관련도. 분류기는 이 턴 포함 최근 4턴을 같이 본다.",
              "- Qwen: 턴마다 부르지 않는다. 분류기 '무관'이 기준 시간(20~30초, ▶ 줄에 실제 초) 이어질 때만 한 번 불러 최근 8턴을 묶어서 하나로 판단한다.",
              "  그래서 Qwen 칸은 '그 호출이 읽은 8턴'에만 그 판단을 적었다(#번호 = 몇 번째 호출). 나머지는 '-'(호출 안 함).",
              "  ▶ 줄 = Qwen을 부른 시점(그 턴이 끝난 직후). 결과는 바로 나오지 않는다.",
              "  ◀ 줄 = Qwen 판단이 실제로 나온 시점(호출 + Qwen 계산 시간). 시간 순서대로 그 사이 턴들 뒤에 넣었다.",
              "  🔊 줄 = 스피커로 실제 말한 시점과 길이(판단이 나온 뒤 사람 말이 끊기길 기다렸다 말한다). TTS를 끈 재생 실험은 판단 나온 시각에 멘트만 적었다.",
              "  시각은 보드 시계 기준이라 1초 안팎 오차가 있을 수 있다.",
              "- 화자 분리: '마이크' = 이 실행에서 정한 화자(마이크 방향 DOA만).",
              "  '마이크+카메라' = 카메라 입 움직임까지 쓴 별도 재생 실행의 화자. 그 실행은 발화를 조금 다르게 잘라서, 이 턴과 시간이 겹치는 쪽 화자를 적었다(두 사람이 30% 이상 겹치면 A+B).",
              "- '회의 시작 전' = 진행 판단을 켜기 전 발화, '스피커 소리' = 시스템이 말한 소리를 다시 받아쓴 것(판단 안 함).",
              "- ──── 안건 N ──── 줄 = 시스템이 현재 안건을 바꾼 곳.", ""]
    cur_prev = None
    events.sort()
    for i, u in enumerate(utts):
        while events and events[0][0] < u["start_ms"]:
            lines.append(events.pop(0)[1])
        c = cls.get(u["end_ms"])
        text = u["text"].strip()
        if c and c["cur"] != cur_prev:
            lines.append(f"──── 안건 {c['cur']} 「{agendas[c['cur'] - 1]}」 ────")
            cur_prev = c["cur"]
        if c:
            off = int(1 - c["p_rel"] > TAU)
            cl = f"{off} (관련 {c['p_rel']:.2f})"
        elif text[:40] in echo:
            off, cl = "", "- (스피커 소리)"
        else:
            off, cl = "", "- (회의 시작 전)" if not proc or i < proc[0] else "- (판단 안 함)"
        q = " / ".join(f"{rd} (#{n})" for n, rd in qw.get(i, [])) or "-"
        mic = who(u.get("spk"), m["names"])
        cs = cam_speaker(u, cam, m["names"])
        spk = f"마이크 {mic}" + (f" / 마이크+카메라 {cs}" if cs is not None else "")
        lines.append(f"{num[i]}. [{mmss(u['start_ms'], m['t0'])}] {text or '(빈 발화)'} - 분류기: {cl}, Qwen: {q}, 화자 분리: {spk}")
        if i in callat:
            a = callat[i]
            s = (f"    ▶ Qwen 호출 #{a['n']}{' (같은 덩어리 다시 묻기)' if a['again'] else ''} [{mmss(a['call'], m['t0'])}, 이 턴 끝난 직후]: "
                 f"{num[a['first']]}~{num[a['last']]}번 읽음 (무관 {a['run']:.0f}초째). 결과는 {a['q'] / 1000:.1f}초 뒤 ◀ 줄 "
                 f"(이탈 확률 {a['p']:.2f})")
            lines.append(s)
        a = callat.get(i)
        rows.append({"번호": num[i], "시각": mmss(u["start_ms"], m["t0"]), "발화": text,
                     "분류기(1=이탈)": off, "관련도": f"{c['p_rel']:.3f}" if c else "", "현재 안건": c["cur"] if c else "",
                     "Qwen": q, "Qwen 호출(이 턴 뒤)": (f"#{a['n']} {a['read']} → {a['dec']}" if a else ""),
                     "Qwen 판단 나온 시각": mmss(a["ready"], m["t0"]) if a else "",
                     "음성 시작 시각": (mmss(a["play"]["play_wall_ms"], m["t0"]) if a and a["play"] else ("TTS 끔" if a and a["say"] else "")),
                     "개입 멘트": (a["say"] or "") if a else "",
                     "화자(마이크)": mic, "화자(마이크+카메라)": cs if cs is not None else "없음",
                     "정답 분류기": "", "정답 Qwen": "", "정답 화자": "", "메모": ""})
    lines += [e[1] for e in events]
    nsay = sum(1 for a in callat.values() if a["say"])
    lines.insert(6, f"요약: 발화 {len(utts)}개, 분류기 판단 {len(proc)}개 (이탈 {sum(1 for i in proc if 1 - cls[utts[i]['end_ms']]['p_rel'] > TAU)}개), "
                    f"Qwen 호출 {len(calls)}번, 개입 {nsay}번")
    open(os.path.join(OUT, f"{m['key']}_턴별.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, f"{m['key']}_턴별.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(m["key"], len(utts), "turns,", len(proc), "cls,", len(calls), "calls,", nsay, "say")


for m in MEETINGS:
    build(m)
