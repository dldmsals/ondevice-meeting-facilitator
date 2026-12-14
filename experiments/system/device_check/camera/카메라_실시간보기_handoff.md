# RUBIK Pi 카메라 실시간 화면을 노트북에 띄우는 방법

보드에 연결된 360 카메라 화면을 내 노트북 창에서 실시간으로 보는 방법입니다. 이 문서와 함께 `cam_view.py` 파일을 받아 주세요.

## 1. 준비물

| 항목 | 내용 |
|---|---|
| 같은 네트워크 | 노트북과 보드가 **같은 휴대폰 핫스팟**에 연결되어 있어야 합니다. 학교 Wi-Fi에서는 SSH가 막혀 안 됩니다 |
| 보드 정보 | IP `172.20.10.3`(2026-11-12 기준, 바뀔 수 있음), 계정 `ubuntu`, 비밀번호는 따로 전달받기 |
| PuTTY | `plink.exe`가 `C:\Program Files\PuTTY\`에 있어야 합니다. 없으면 https://www.putty.org 에서 설치 |
| Python 패키지 | `pip install opencv-python numpy` |
| 스크립트 | `cam_view.py` (이 문서와 같이 전달) |

보드에는 따로 설치할 것이 없습니다. 보드에 이미 있는 `ffmpeg`를 씁니다.

## 2. 실행

터미널(PowerShell 또는 VS Code 터미널)에서 실행합니다.
```bash
python cam_view.py
```
1. `board password:`가 나오면 보드 비밀번호를 입력합니다. 입력해도 화면에 글자가 보이지 않는 게 정상입니다.
2. 몇 초 뒤 **"RUBIK Pi camera (172.20.10.3)"** 창이 뜹니다. 창이 안 보이면 작업 표시줄에서 Python 창을 찾아보세요.
3. 끌 때는 창에서 `q`나 `Esc`를 누릅니다.

**옵션**
| 옵션 | 용도 | 예 |
|---|---|---|
| `--ip` | 보드 IP가 바뀌었을 때 | `python cam_view.py --ip 172.20.10.4` |
| `--width`, `--fps` | 화질과 프레임 수 조절. 작을수록 덜 끊김 | `python cam_view.py --width 640 --fps 10` |
| `--test 5` | 창 없이 5초 동안 연결만 확인 | 정상이면 `frames 54 in 5.0s (10.8 fps)`처럼 출력 |

비밀번호를 매번 입력하기 싫으면 환경 변수 `RUBIK_PW`에 넣고 실행할 수 있습니다. 비밀번호를 파일에 저장하지는 마세요.

## 3. 동작 방식

```text
[보드]                                         [노트북]
카메라 → ffmpeg가 JPEG 사진으로 변환 ──SSH 연결──▶ Python이 사진을 받아 → OpenCV 창에 계속 표시
```
1. 노트북이 `plink`로 보드에 SSH 접속해서 `ffmpeg`를 실행합니다. `ffmpeg`는 카메라 영상(1280x720)을 가로 960px, 초당 15장의 JPEG 사진으로 바꿔 계속 출력합니다.
2. 그 출력이 SSH 연결을 타고 노트북으로 옵니다. **보드에서 포트를 열지 않습니다.**
3. 노트북의 `cam_view.py`가 들어오는 데이터에서 JPEG 시작 표시(`FF D8`)와 끝 표시(`FF D9`)를 찾아 사진을 한 장씩 잘라 OpenCV 창에 띄웁니다.
4. 창을 닫으면 SSH가 끊기고, 보드의 `ffmpeg`도 함께 종료됩니다.

보드에서 실제로 실행되는 명령은 아래와 같습니다.
```bash
ffmpeg -f v4l2 -input_format mjpeg -video_size 1280x720 \
  -i /dev/v4l/by-id/usb-Magic_Control_Technology_Corp._j5create_360_Meeting_Webcam_V1.00.31-video-index0 \
  -vf scale=960:-2 -r 15 -c:v mjpeg -q:v 6 -f mjpeg -
```

## 4. 카메라 정보

- **장치:** j5create 360 Meeting Webcam
- **화면 구성:** 360° 카메라라 회의실 전체를 위아래 두 줄로 나눠서 보여 줍니다.
- **해상도:** MJPG·H264는 1920x1080, 1280x720, 640x480을 지원합니다. 640x360은 이 방식에서 시작되지 않았습니다.
- **장치 경로:** `/dev/video0`처럼 번호로 쓰지 말고 위의 `/dev/v4l/by-id/...` 고정 경로를 쓰세요. 재부팅할 때마다 번호가 바뀝니다(video2에서 video0으로 바뀐 적이 있습니다).

## 5. 문제가 생겼을 때

| 증상 | 원인 | 해결 |
|---|---|---|
| `Connection timed out` | 노트북과 보드가 다른 네트워크에 있음. 보드가 학교 Wi-Fi로 자동으로 옮겨 가는 일이 있음 | 둘 다 같은 핫스팟에 연결하고, 보드 IP를 다시 확인(보드에서 `hostname -I`) |
| `Operation already in progress` | 다른 프로그램이 카메라를 쓰고 있음 (녹화 스크립트, 다른 사람의 화면 보기 등) | 그 프로그램을 끈 뒤 다시 실행. 카메라는 한 번에 한 프로그램만 쓸 수 있습니다 |
| 창이 검은 화면 | 카메라가 켜진 직후 1초 정도는 화면이 안 나옴 | 몇 초 기다리기 |
| 화면이 늦게 따라옴 | 핫스팟 무선 구간과 보드에서 다시 압축하는 시간 | `--width 640 --fps 10`으로 줄이기. 원본 그대로 보내는 방식은 오히려 더 느렸음 |
| `FATAL ERROR: ... host key` | 다른 기기에 접속했을 수 있음 | IP를 다시 확인. 보드 host key는 `SHA256:NpVzpnVQASom9fCv/8BA8eShW+jUwF8q2Q94kHLClCk` |

## 6. 주의할 점

- **녹화와 동시에 쓰지 마세요.** 녹화 스크립트(`~/eunmin_작업/record_session.sh`)도 같은 카메라를 쓰므로, 화면을 보는 동안에는 녹화가 시작되지 않습니다.
- **사람 얼굴이 찍힙니다.** 화면을 캡처해서 공유할 때 주의해 주세요.
- **확인용 화면입니다.** 실제 시스템의 얼굴 인식은 보드 안에서 카메라를 바로 읽기 때문에, 이 화면의 전송 지연과는 상관없습니다.
- **macOS·Linux:** `cam_view.py`는 Windows용 `plink.exe` 경로를 씁니다. 다른 OS에서 쓰려면 스크립트의 `plink` 호출을 `ssh ubuntu@<IP> "<ffmpeg 명령>"`으로 바꿔야 합니다.
