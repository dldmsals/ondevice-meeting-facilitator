# XVF3800 설정 읽기만 (12-07, E39 ②). 쓰기 없음.
import struct, usb.core
P = {  # 이름: (resid, cmdid, 개수, 형식)  — Seeed xvf_host.py 표
 'AUDIO_MGR_OP_L': (35, 15, 2, 'B'), 'AUDIO_MGR_OP_R': (35, 19, 2, 'B'),
 'AUDIO_MGR_OP_ALL': (35, 23, 12, 'B'), 'AUDIO_MGR_SELECTED_CHANNELS': (35, 12, 2, 'B'),
 'AEC_ASROUTONOFF': (33, 35, 1, 'i'), 'PP_AGCONOFF': (17, 10, 1, 'i'), 'PP_AGCGAIN': (17, 13, 1, 'f'),
 'PP_AGCMAXGAIN': (17, 11, 1, 'f'), 'PP_LIMITONOFF': (17, 19, 1, 'i'), 'PP_MIN_NS': (17, 21, 1, 'f'),
 'PP_MIN_NN': (17, 22, 1, 'f'), 'PP_ECHOONOFF': (17, 23, 1, 'i'),
}
dev = usb.core.find(idVendor=0x2886, idProduct=0x001A)
print('장치', '있음' if dev else '없음')
for k, (r, c, n, f) in P.items():
    L = n * struct.calcsize(f) + 1
    for _ in range(50):
        x = dev.ctrl_transfer(0xC0, 0, 0x80 | c, r, L, 1000)
        if x[0] == 0:
            print(k, struct.unpack('<' + f * n, bytes(x[1:L]))); break
    else:
        print(k, '읽기 실패', x[0])
