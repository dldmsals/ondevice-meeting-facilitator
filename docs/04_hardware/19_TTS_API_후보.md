# 19. 진행 보조 목소리 — TTS API 후보 (2026-12-01)

배경: 보드 Qwen3-TTS 0.6B는 VITS보다 자연스럽지만 느리고(RTF 3.7, 문장 하나 20~30초) 말투가 처진다(들어 보니 "좀 느리고 약간 슬퍼 보임", E29).
그래서 TTS만 API로 부르는 쪽으로 후보를 찾았다.

## 정한 방향 (팀 확인)
- **일반 모드 = API, 기밀 모드·인터넷 없음·API 실패 = 보드 VITS** (D-007 "판단기 위치는 세션 모드로 사람이 정함"과 같은 기준).
- 밖으로 나가는 것은 **진행 보조가 말할 문장 글자뿐**(안건 제목·중간 정리 결정 문구 포함). 회의 소리·영상은 그대로 보드 밖으로 안 나간다.
- 소리 내기·말 꺼낼 때(D-119 Smart Turn)는 그대로 보드. API에서는 소리 파일만 받는다.
- 회의 시작 때 틀 문장을 미리 받아 두고(안건 3개 약 25문장), 회의 중 새 문장(중간 정리 결정 등)만 그때 받는다.
- API 키는 팀원이 직접 만들어 보드 파일에 넣는다(코드 · 저장소에는 키 값을 두지 않음).

## 후보
쓰는 양: 회의 하나에 약 30문장 × 30자 ≈ 1,000자 → 어느 쪽이든 비용은 거의 0(아래 값은 확인 필요, 발표 시점 기준).

| | **Google Gemini-TTS** (Cloud Text-to-Speech) | **네이버 CLOVA Voice** (NCP) | **Alibaba Qwen3-TTS API** (Model Studio) |
|---|---|---|---|
| 한국어 | ko-KR **GA** | 한국어 특화 화자 다수 | Qwen3-TTS는 한국어 지원(API 화자 목록 확인 필요) |
| 말투 조절 | **글로 지시**("밝고 또렷한 회의 진행자처럼, 조금 빠르게") — 슬프다·느리다를 바로 고칠 수 있음 | 속도·높낮이·음량·감정(일부 화자) 값으로 | flash는 글 뜻에 맞춰 자동, instruct 판은 지시 가능(한국어 지시 확인 필요) |
| 가격 | 토큰 과금(오디오 출력 100만 토큰당 약 $9~20, 1초 = 25토큰). 같은 계정의 Chirp 3 HD 목소리는 100만 자당 $30, 월 100만 자 무료 | 종량제 + **서비스 만들면 호출 없어도 기본 요금** | 1만 자당 $0.1 |
| 데이터 | Google Cloud 약관(고객 데이터 학습 안 씀, 확인 필요) — 같은 모델을 AI Studio 무료 키로 쓰면 입력이 제품 개선에 쓰일 수 있어 피한다 | **국내 데이터센터** — 학교·국내 회의 설명이 가장 쉬움 | 싱가포르 리전 |
| 준비 | GCP 계정 + 결제 수단 + API 키 | NCP 계정 + 결제 수단 + 애플리케이션 등록(키 ID·시크릿) | Alibaba Cloud 계정 + Model Studio 키 |
| 한 줄 평 | 말투 문제를 가장 직접 푼다 | 한국어 자연스러움·국내 데이터 | 마음에 든 Qwen 목소리 그대로, 싸다 |

- 빼는 것: **OpenAI gpt-4o-mini-tts**(글 지시 가능하지만 2027-01-06 종료 예정, 후속은 Realtime API 전용).

## 들어 보는 법
1. 키 없이: 각 서비스 웹 데모(Google AI Studio의 음성 생성, CLOVA Voice 상품 페이지 데모, Qwen3-TTS 데모)에 E29 문장("잠깐 얘기가 샜네요. 메뉴랑 가격 얘기로 돌아가 볼까요?" 등)을 넣어 듣기.
2. 키를 만든 뒤: 보드에서 같은 6문장을 후보마다 합성해 E29 소리와 나란히 비교(스크립트는 팀 확인 후 작성).

## 출처
- Google: [Gemini-TTS 문서](https://cloud.google.com/text-to-speech/docs/gemini-tts) · [가격](https://cloud.google.com/text-to-speech/pricing)
- 네이버: [CLOVA Voice 개요](https://guide.ncloud-docs.com/docs/clovavoice-overview) · [스펙](https://guide.ncloud-docs.com/docs/clovavoice-spec) · [상품 페이지](https://www.ncloud.com/product/aiService/clovaVoice)
- Alibaba: [qwen3-tts-flash](https://www.alibabacloud.com/help/en/model-studio/qwen3-tts-flash) · [qwen3-tts-instruct-flash](https://www.alibabacloud.com/help/en/model-studio/qwen3-tts-instruct-flash)
- OpenAI: [Text to speech 가이드(종료 예정 안내)](https://developers.openai.com/api/docs/guides/text-to-speech)

## 고름: Google Gemini TTS (12-01, 먼저 Gemini-TTS로 해 보기로)
- Cloud TTS의 Gemini-TTS는 인증이 gcloud 토큰·서비스 계정이라 보드에 라이브러리가 더 필요하다 → **Gemini API(AI Studio 키)**의 `gemini-3.8-flash-tts`로 간다
  (Interactions API `POST /v1beta/interactions`, 헤더 `x-goog-api-key`, 한국어 지원, 말투 = `speech_metadata.style`, 응답 24kHz wav).
- 가격(유료): 텍스트 입력 100만 토큰 $0.50 · 오디오 출력 100만 토큰 $9.00(2026-12-31까지, 2027-01-01부터 $1.00·$18.00). 소리 1초 ≈ 25토큰 → 회의 하나(소리 약 150초) 약 $0.03.
  **무료 등급은 보낸 내용을 Google 제품 개선에 쓴다, 유료 등급은 안 쓴다** → 결제를 등록한 프로젝트의 키를 쓴다. 출처: [AI Studio 음성 생성](https://aistudio.google.com/docs/speech-generation) · [가격](https://aistudio.google.com/docs/pricing)
- 스크립트 `tts_api.py`(보드 `~/eunmin_작업/데모/`, 표준 라이브러리만): `check`(키 파일 있는지만, 값은 안 찍음) · `try`(E29 6문장 × 목소리 Kore·Aoede·Leda·Puck, 말투 "밝고 또렷한 진행자, 슬프지 않게, 빠른 보통 속도").
- 키 자리: 보드 `~/eunmin_작업/.secrets/gemini_api_key`(권한 600) — 팀원이 직접 넣는다.


## 12-04 다시 찾음: 한국어가 더 자연스러운 쪽 (Gemini보다 더 자연스러운 한국어 → Supertonic 판 → TTS만 API로, D-123)
나가는 것은 틀 문장 + 안건 제목뿐(D-123). 회의 시작 전에 약 27문장(안건 3개)을 미리 받으므로 API 속도는 상관없고, 받은 뒤엔 인터넷이 끊겨도 된다. 자연스러움은 팀이 직접 들어 보고 정한다.

| | 타입캐스트 (네오사피엔스) | Supertone API (Sona) | 네이버 CLOVA Voice | ElevenLabs v3 |
|---|---|---|---|---|
| 왜 후보 | 한국어 비교 글에서 가장 자주 꼽힘(단, 비교 글 대부분이 타입캐스트 블로그) | Supertonic을 만든 회사의 상용 모델. 최고 품질 `sona_speech_2`(한국어 포함) | 한국어 특화 화자, 국내 데이터센터 | 블라인드 청취 순위 상위(영어 위주), 한국어는 회사 주장뿐 |
| API 비용 | 무료 월 15,000크레딧(1자 = 1크레딧, 무료는 상업 이용 불가·출처 표기), Lite 월 $15 | 공식 가격표 못 찾음(제3자 글은 월 $2.99부터, 확인 필요) | 종량제 + 호출 없어도 기본 요금(위 표) | 1,000자당 약 $0.10(제3자 글) |
| 확인할 것 | API 약관의 입력 글 학습·보관 조항 못 찾음 | 가격·약관 | 가격 | v3는 속도 조절 없음 |

- 회의 하나에 약 1,000자라 어느 쪽이든 비용은 작다. 기밀 모드·인터넷 없음 대비는 VITS 대신 미리 만들어 둔 Supertonic(보드 로컬)도 가능.
- 출처: [타입캐스트 API](https://typecast.ai/developers/api/) · [타입캐스트 자연스러움 비교(자사 글)](https://typecast.ai/kr/learn/tts-natural-pronunciation-comparison-2026/) · [타입캐스트 API 약관](https://help.typecast.ai/en/articles/11872662-typecast-api-terms-of-use) · [Supertone API 모델](https://docs.supertoneapi.com/en/docs/core-concepts/models) · [Supertone Play](https://supertone.ca/en/play) · [ElevenLabs 한국어](https://elevenlabs.io/text-to-speech/korean) · [TTS 도구 비교(셀바스)](https://www.selvasvoice.ai/blog/ai-voice-tts-tools-comparison) · [Best TTS API 2026](https://haass.io/blog/best-tts-api-2026)

## 12-04 Typecast로 구현 (Typecast API 문서 기준)
- 문서(llms.txt, API 명세)대로: `https://api.typecast.ai`, 헤더 `X-API-KEY`, 모델 **`ssfm-v31`**(2026-10, 권장), `language: "kor"`. `POST /v1/text-to-speech` → wav(16비트 모노 44.1kHz). 목소리 ID는 `GET /v3/voices?model=ssfm-v31`(목록에 지원 언어 칸이 없어 한국어 발음은 들어 봐야 앎), 설명 글로 추천은 `GET /v1/voices/recommendations?query=…`(최대 10개). 남은 크레딧 `GET /v1/users/me/subscription`.
- 말투: `prompt`는 **preset만**(`normal`·`happy`·`toneup`·`tonedown` 등 + 세기 0~2). Smart Emotion은 앞뒤 문맥(`previous_text`·`next_text`)을 보내야 하는데 그 문맥이 회의 내용이라 D-123에 어긋나 안 쓴다. 속도 `audio_tempo` 0.5~2, 크기 `target_lufs`(-16). SSML·발음 사전은 없다.
- 키: 웹 요금제와 API 요금제는 따로(웹 구독이 있어도 API 요금제 필요). 키는 계정당 하나. 팀원이 studio.typecast.ai/developers/api에서 만들어 보드 `~/eunmin_작업/.secrets/typecast_api_key`(600)에 직접 넣는다.
- 구현: `app/intervention/tts_typecast.py`(표준 라이브러리만 — 공식 SDK `typecast-python`은 보드 서비스 venv에 설치가 필요해 안 씀), `tools/survey/make_clips.py --voice typecast:…`. 보드에서 키 없이 부르면 HTTP 401(연결 확인, 0.15초).
- 문서가 연동 코드에 권하는 것 두 가지는 넣지 않았다: ① 요청마다 `User-Agent: … typecast-integration/1 (…)` 보내기(Typecast가 연동 경로를 집계), ② Typecast 팀 인터뷰 제안.
- 출처: [llms.txt](https://typecast.ai/docs/llms.txt) · [Text To Speech](https://typecast.ai/docs/api-reference/text-to-speech/text-to-speech) · [List Voices](https://typecast.ai/docs/api-reference/voices/list-voices) · [Recommend Voices](https://typecast.ai/docs/api-reference/voices/recommend-voices) · [API 가격](https://typecast.ai/pricing/api/)

