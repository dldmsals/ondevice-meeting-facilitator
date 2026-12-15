<div align="center">

# 딴소리 잡는 회의 비서

**On-device meeting facilitator that notices off-topic drift and nudges the group back to the agenda**

회의 테이블 위 보드 한 대가 대화를 들으며 안건에서 벗어났는지 판단하고,<br/>
꼭 필요한 순간에만 짧게 한마디 해서 회의를 안건으로 되돌린다.

![Device](https://img.shields.io/badge/device-RUBIK_Pi_3-1f6feb)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5--1.5B_LoRA-8250df)
![Classifier](https://img.shields.io/badge/classifier-klue%2Froberta--base-2ea043)
![STT](https://img.shields.io/badge/STT-SenseVoice--small-d29922)
![Course](https://img.shields.io/badge/Yonsei-SW_Project_2026--2-0f2a5c)

</div>

<table>
  <tr>
    <td align="center"><img src="docs/05_presentation/screenshots/3_자리등록.png" width="190" alt="자리 등록"/><br/><sub>자리 등록 · 화자 확인</sub></td>
    <td align="center"><img src="docs/05_presentation/screenshots/4_회의중.png" width="190" alt="회의 중"/><br/><sub>회의 중 · 진행 보조 개입</sub></td>
    <td align="center"><img src="docs/05_presentation/screenshots/6_회의중_발언비율.png" width="190" alt="발언 비율"/><br/><sub>결정 후보 · 발언 비율</sub></td>
    <td align="center"><img src="docs/05_presentation/screenshots/5_회의끝요약.png" width="190" alt="회의 끝 요약"/><br/><sub>회의 끝 요약</sub></td>
  </tr>
</table>
<p align="center"><sub>휴대폰 브라우저 화면 (가짜 회의 데이터로 찍음)</sub></p>

## 주요 기능

- **안건 이탈 감지** — 모든 발언을 안건 관련도 분류기가 보고, 딴 얘기가 이어지면 LLM이 한 번 더 확인한다.
- **조심스러운 개입** — LED로 먼저 알리고, 그래도 이어지면 말이 끝난 틈에 한 문장만 말한다. 문장은 정해진 틀에 안건 제목을 넣어 만든다.
- **안건 전환 인식** — 다음 안건으로 넘어가자는 말을 알아듣고 현재 안건을 바꾼다.
- **화자 분리** — 마이크 어레이의 소리 방향에 360° 카메라의 입 움직임을 더해 누가 말하는지 정한다.
- **휴대폰 화면** — 앱 설치 없이 같은 와이파이에서 접속해 발언 비율, 결정 후보 카드, 회의록 · 녹음 받기를 쓴다.
- **온디바이스** — 받아쓰기 · 분류 · 판단이 모두 보드 안에서 돈다. 회의 소리와 받아쓴 글은 보드 밖으로 나가지 않으며, 밖으로 나가는 것은 진행 보조가 말할 정해진 문장(TTS)뿐이다.

## 시스템 구조

```mermaid
flowchart LR
  A["마이크 · 카메라"] --> B["화자 분리"]
  B --> C["받아쓰기<br/>SenseVoice · CPU"]
  C --> D["분류기<br/>klue/roberta · NPU<br/>모든 발언"]
  D -- "딴 얘기 이어짐" --> E["LED 먼저"]
  D -- "기준 초 넘음" --> F["Qwen2.5-1.5B LoRA<br/>GPU · 가끔만"]
  F -- "확신 높음" --> G["말 끝 틈에<br/>한 문장 TTS"]
  D -- "다른 안건 확실" --> H["안건 바꿈"]
  C --> I["휴대폰 화면<br/>발언 비율 · 결정 후보 · 회의록"]
```

**두 단계 판단.** 가벼운 분류기(NPU)가 모든 발언을 보고, 무거운 LLM(GPU)은 딴 얘기가 기준 시간을 넘었을 때만 부른다. 보드 한 대에 받아쓰기 · 화자 분리 · 분류기 · LLM을 함께 올리기 위해 CPU · GPU · NPU에 일을 나눴다.

## 주요 결과

| 항목 | 결과 | 실험 |
|---|---|---|
| 두 단계 판단 (분류기 → Qwen) | 분류기만 쓸 때보다 잘못된 개입 **14 → 1**, 잡은 이탈 구간은 16/21로 같음 | E47 |
| LLM 호출 수 | 모든 발언에 Qwen을 부르면 1,261번(보드 계산 약 47분) → 두 단계로 **38번** | E47 |
| 분류기 NPU 이식 | int8 변환 F1 0.477 → 어텐션 마스크 값을 고쳐 **0.885**, 창당 **14.7ms** (CPU ONNX 62ms) | E19 |
| Qwen 판단 지연 | KV 미리 읽기 + 1토큰 답으로 **0.54초** (p90 0.70초) | E32 · E47 |

E47은 사람이 라벨을 단 회의 16개(1,261발언, 어림 130분)를 같은 잣대로 비교한 결과다. 실험 번호는 [진행 기록](docs/progress_log.md)에서 찾을 수 있다.

## 하드웨어

| 부품 | 역할 |
|---|---|
| RUBIK Pi 3 (Qualcomm QCS6490, 8GB) | CPU: 받아쓰기 · 서버 / GPU: Qwen 판단 / NPU: 분류기 · 얼굴 찾기 |
| reSpeaker XVF3800 4마이크 어레이 | 소리 방향 · 잡음 줄인 소리 · LED 고리 |
| 360° 웹캠 | 얼굴 위치 · 입 움직임 (화자 분리 보조) |
| 스피커 | 진행 보조 목소리 |
| 휴대폰 · 노트북 | 브라우저로 접속 (앱 설치 없음) |

## 저장소 구조

```text
.
├── app/            보드에서 도는 서비스 — 입력 · 이탈 판단 · 개입 · 기록 · 웹 화면 · 배포
├── training/       분류기 · Qwen LoRA 학습, 학습 서버(Slurm) 스크립트
├── data_pipeline/  합성 회의 생성 · LLM 라벨링 · 받아쓰기 잡음 넣기
├── experiments/    받아쓰기 · 화자 분리 · Qwen · 시스템 실험
├── tools/          녹화 · 재생 시험 · 설문 · 분석 도구
└── docs/           설계 문서 · 결정 기록 · 진행 기록 · 발표 자료
```

폴더마다 README가 있다. 서비스 코드는 [`app/README.md`](app/README.md)부터 보면 된다.

## 실행

모델 파일은 저장소에 없고 보드에만 있다(목록: [`app/README.md`](app/README.md#보드에만-있는-것-저장소에-없음)).

```bash
# 보드 없이 화면 · 서버 시험 — 저장된 세션 기록을 실제 시간처럼 흘린다 (모델 안 씀)
python3 app/server/meet_server.py --fake <세션 폴더> --fake-speed 4 --host 127.0.0.1 --root <빈 폴더>

# 보드에 배포
bash app/deploy/connect_board.sh    # 같은 네트워크에서 보드 주소 찾기
bash app/deploy/deploy_service.sh   # 회의 중이면 올리지 않음
```

## 데이터와 개인정보

학습용 회의는 국립국어원 일상 대화 요약 말뭉치를 재료로 LLM(Claude Sonnet)이 대본을 써서 만들었고(561편), 학습 라벨도 LLM이 붙인 뒤 사람이 단 라벨로 검증했다. 다음은 저장소에 넣지 않는다.

- 회의 녹음 · 녹화 · 받아쓰기 원문, 사람이 단 정답 라벨, 설문 응답
- 국립국어원 · AI Hub 원본과 그것으로 만든 합성 회의 (재배포 금지)
- 모델 파일 (GGUF · ONNX · TFLite · 체크포인트)
- API 키 · 서비스 PIN · 설정 파일

[`.gitignore`](.gitignore)가 데이터 파일을 기본으로 막고, 숫자만 든 결과 파일만 골라 연다.

## 문서

- [설계 문서 목록](docs/README.md) — 요구사항 · 파이프라인 설계 · 임계값 근거 · 라벨링 지침
- [결정 기록](docs/decisions.md) — 결정마다 이유 · 버린 대안
- [진행 기록](docs/progress_log.md) — 9월 기획부터 12월 발표까지
- [최종 발표 대본](docs/05_presentation/22_최종발표_대본.md)

## 사용한 모델 · 도구

[klue/roberta-base](https://huggingface.co/klue/roberta-base) ·
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) ·
[llama.cpp](https://github.com/ggml-org/llama.cpp) ·
[SenseVoice](https://github.com/FunAudioLLM/SenseVoice) ·
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) ·
[Smart Turn](https://github.com/pipecat-ai/smart-turn) ·
YuNet · MediaPipe Face Landmarker · Typecast TTS

## 팀

연세대학교 2026-2학기 SW 프로젝트 — [@dldmsals](https://github.com/dldmsals) · [@jiwon491173](https://github.com/jiwon491173)
