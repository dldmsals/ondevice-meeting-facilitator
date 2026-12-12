# -*- coding: utf-8 -*-
"""XVF3800 마이크 LED 고리(12개)로 진행 보조의 조용한 신호 (12-01, 사용자 "원래 LED로 개입하려던 걸 저 마이크로 하자").

9월 설계(문서/03 L1 조용한 신호·S-04 녹음 표시, 문서/05 "틈이 안 오면 LED로 알리고 더 기다림", 문서/06 `led` 모드)를 지금 진행 보조에 맞춘 것:
  listen  평소 — 칩 기본 그대로(바탕 짙은 파랑, 말하는 사람 방향 초록). 듣고 있다는 표시
  wait    할 말이 생김(문장 준비 ~ 재생 전) — 주황 숨쉬기. 손 드는 것과 같다
  speak   말하는 동안 — 보라 한 색(화면 진행 보조 글 색과 같은 계열)
  nudge   Qwen이 '이탈 같지만 확신 부족(참음)' — 말하지 않고 주황 숨쉬기만 잠깐
  off     끔
명령은 Seeed reSpeaker_XVF3800_USB_4MIC_ARRAY/python_control/xvf_host.py의 GPO_SERVICER(resid 20): LED_EFFECT 12 · LED_BRIGHTNESS 13 ·
LED_SPEED 15 · LED_COLOR 16 · LED_DOA_COLOR 17(방향 표시 모드의 바탕색·방향색). 쓰기 = vendor OUT, wValue = cmdid, wIndex = resid.
칩 설정은 바꿔도 저장하지 않으므로(SAVE_CONFIGURATION 안 씀) 전원을 다시 켜면 원래대로. 끝날 때 처음 읽은 값으로 되돌린다.

  python3 mic_led.py show            지금 LED 설정 읽기
  python3 mic_led.py test [초]       listen → wait → speak → nudge → 원래대로 차례로 보여 주기(각 상태 [초]초)
"""
import queue, struct, sys, threading, time

VID, PID = 0x2886, 0x001A
P = {  # 이름: (resid, cmdid, 개수, 형식)
    'LED_EFFECT': (20, 12, 1, 'B'), 'LED_BRIGHTNESS': (20, 13, 1, 'B'), 'LED_SPEED': (20, 15, 1, 'B'),
    'LED_COLOR': (20, 16, 1, 'I'), 'LED_DOA_COLOR': (20, 17, 2, 'I'),
}
OFF, BREATH, SINGLE, DOA = 0, 1, 3, 4
AMBER, PURPLE = 0xFF7000, 0xA020F0
DOA_BASE, DOA_FG = 0x002040, 0x00C066            # 칩 기본값(12-01 보드에서 읽음): 바탕 짙은 파랑 · 말하는 방향 초록
STATES = {
    'listen': [('LED_DOA_COLOR', [DOA_BASE, DOA_FG]), ('LED_EFFECT', [DOA])],   # = 칩 기본 동작
    'wait':   [('LED_COLOR', [AMBER]), ('LED_EFFECT', [BREATH])],
    'speak':  [('LED_COLOR', [PURPLE]), ('LED_EFFECT', [SINGLE])],
    'nudge':  [('LED_COLOR', [AMBER]), ('LED_EFFECT', [BREATH])],
    'off':    [('LED_EFFECT', [OFF])],
}


def read(dev, name):
    resid, cmdid, n, f = P[name]
    length = n * struct.calcsize(f) + 1
    for _ in range(100):
        r = dev.ctrl_transfer(0xC0, 0, 0x80 | cmdid, resid, length, 1000)
        if r[0] == 0:
            return list(struct.unpack('<' + f * n, bytes(r[1:length])))
        if r[0] != 64:
            raise RuntimeError(f'{name}: 상태 코드 {r[0]}')
        time.sleep(0.001)
    raise RuntimeError(f'{name}: 재시도 초과')


def write(dev, name, vals):
    resid, cmdid, n, f = P[name]
    dev.ctrl_transfer(0x40, 0, cmdid, resid, struct.pack('<' + f * n, *vals), 1000)


class Led:
    """상태 바꾸기는 어느 스레드에서 불러도 되고, 실제 USB 쓰기는 pump()를 부르는 스레드(방향 읽기 고리)에서만 한다 —
    같은 장치에 제어 요청이 겹치지 않게."""

    def __init__(self, voice=True, led_only=False):
        self.voice = voice                     # False(목소리 끔·평가 녹화)면 listen만 — 개입 신호를 참석자에게 보이지 않는다
        self.led_only = led_only               # 12-02 프리셋 'LED만': 말은 안 하고 개입 시점에 주황 숨쉬기(nudge)로만 알린다
        self.q = queue.Queue()
        self.cur, self.until, self.saved = None, None, None

    def set(self, state, secs=None):
        if not self.voice and not self.led_only and state in ('wait', 'speak', 'nudge'):
            return
        if self.led_only and state in ('wait', 'speak'):
            return
        self.q.put((state, secs))

    def pump(self, dev):
        """방향 읽기 고리에서 20ms마다 부른다."""
        if self.saved is None:
            try:
                self.saved = {k: read(dev, k) for k in P}
            except Exception:
                self.saved = {}
            self.q.put(('listen', None))
        if self.until is not None and time.monotonic() >= self.until:
            self.until = None
            self.q.put(('listen', None))
        while not self.q.empty():
            state, secs = self.q.get()
            if state != self.cur:
                for name, vals in STATES[state]:
                    write(dev, name, vals)
                self.cur = state
            self.until = time.monotonic() + secs if secs else None

    def restore(self, dev):
        for name in ('LED_COLOR', 'LED_DOA_COLOR', 'LED_BRIGHTNESS', 'LED_SPEED', 'LED_EFFECT'):
            if self.saved and name in self.saved:
                try:
                    write(dev, name, self.saved[name])
                except Exception:
                    pass


def main():
    import usb.core
    dev = usb.core.find(idVendor=VID, idProduct=PID)
    if dev is None:
        sys.exit('XVF3800을 찾지 못했다')
    if len(sys.argv) < 2 or sys.argv[1] == 'show':
        for k in P:
            v = read(dev, k)
            print(f'{k:15s} ' + ', '.join(f'0x{x:06X}' if P[k][3] == 'I' else str(x) for x in v))
        return
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 4
    led = Led()
    try:
        for st in ('listen', 'wait', 'speak', 'nudge'):
            print(f'{st} {secs:.0f}초', flush=True)
            led.set(st)
            t = time.monotonic()
            while time.monotonic() - t < secs:
                led.pump(dev); time.sleep(0.02)
    finally:
        led.restore(dev)
        print('원래대로')


if __name__ == '__main__':
    main()
