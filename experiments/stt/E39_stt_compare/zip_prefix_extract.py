# -*- coding: utf-8 -*-
"""E39 M2 — 중간에 끊긴 AI Hub 내려받기(tar 안에 1GB씩 쪼갠 zip)에서 '온전한' 파일만 꺼내기 (데이터센터, 12-06).

AI Hub 내려받기 서버는 이어받기를 지원하지 않고(범위 요청에도 처음부터 200), 연결이 3~20분 만에 끊긴다.
그래서 10GB짜리 zip은 끝까지 받기 어렵다. 받은 앞부분 tar에는 zip 앞부분(part0, part1073741824, ...)이 순서대로 들어 있다.
zip은 파일마다 앞에 지역 머리말이 있어 앞에서부터 하나씩 꺼낼 수 있다. 이 zip은 데이터 기술자를 쓰는 방식이라
머리말에 크기가 0으로 적혀 있다(flag 0x08, deflate). 그래서 압축을 풀어 가며 deflate 끝을 찾고, 뒤따르는 기술자의 CRC로 확인한다.
끝까지 온전한 파일만 남기고, 잘린 마지막 파일은 지운다.

받은 파일은 믿을 수 없는 자료로 다룬다: 이름은 맨 끝 파일 이름만 쓰고(경로 무시) .wav만 꺼낸다.

  python -I zip_prefix_extract.py <download.tar> <꺼낼 폴더>
"""
import os, struct, sys, tarfile, zlib

LOCAL, CENTRAL, DESC = b'PK\x03\x04', b'PK\x01\x02', b'PK\x07\x08'


class TarStream:
    """tar 안 구성원들의 바이트를 이어서 읽는다. 잘린 tar면 읽을 수 있는 데까지만."""

    def __init__(self, path):
        self.t = tarfile.open(path, 'r|')
        self.f = None
        self.done = False
        self.back = b''

    def read(self, n):
        out = bytearray(self.back[:n])
        self.back = self.back[n:]
        while len(out) < n and not self.done:
            if self.f is None:
                try:
                    m = self.t.next()
                except Exception:
                    self.done = True
                    break
                if m is None:
                    self.done = True
                    break
                self.f = self.t.extractfile(m)
                continue
            try:
                b = self.f.read(min(n - len(out), 1 << 20))
            except Exception:                            # 잘린 마지막 구성원
                self.done = True
                break
            if not b:
                self.f = None
                continue
            out += b
        return bytes(out)

    def unread(self, b):
        self.back = b + self.back


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    r = TarStream(src)
    st = {'ok': 0, 'skip_exist': 0, 'not_wav': 0, 'crc_bad': 0, 'end': '', 'gb_out': 0.0}
    while True:
        h = r.read(30)
        if len(h) < 30:
            st['end'] = '잘림(머리말)'
            break
        if h[:4] == CENTRAL:
            st['end'] = '중앙 목록 도달(zip 끝까지 받음)'
            break
        if h[:4] != LOCAL:
            st['end'] = '알 수 없는 서명'
            break
        _, _, fl, meth, _, _, crc_h, cs, us, nl, el = struct.unpack('<IHHHHHIIIHH', h)
        name_b = r.read(nl)
        r.read(el)
        try:
            name = name_b.decode('utf-8' if fl & 0x800 else 'cp949')
        except UnicodeDecodeError:
            name = name_b.decode('cp437')
        base = os.path.basename(name.replace('\\', '/'))
        is_wav = base.lower().endswith('.wav') and base not in ('.wav',) and '..' not in base
        dst = os.path.join(out_dir, base) if is_wav else None
        keep = bool(dst) and not os.path.exists(dst)
        tmp = os.path.join(out_dir, '.part.tmp')
        w = open(tmp, 'wb') if keep else None
        crc, size = 0, 0
        if fl & 0x08 or cs in (0, 0xFFFFFFFF):           # 크기 모름 → deflate 끝까지
            if meth != 8:
                st['end'] = f'크기 없는 비압축 항목(method {meth}) — 멈춤'
                break
            d = zlib.decompressobj(-15)
            trunc = False
            while not d.eof:
                c = r.read(1 << 20)
                if not c:
                    trunc = True
                    break
                x = d.decompress(c)
                crc = zlib.crc32(x, crc)
                size += len(x)
                if w:
                    w.write(x)
            if trunc:
                if w:
                    w.close()
                    os.remove(tmp)
                st['end'] = '잘림(파일 중간)'
                break
            r.unread(d.unused_data)
            sig = r.read(4)
            if sig != DESC:
                r.unread(sig)
            b = r.read(24)                               # crc 4 + 크기(4+4 또는 8+8) + 다음 서명 4
            crc_d = struct.unpack('<I', b[:4])[0] if len(b) >= 4 else None
            if len(b) >= 16 and b[12:16] in (LOCAL, CENTRAL):
                r.unread(b[12:])
            elif len(b) >= 24 and b[20:24] in (LOCAL, CENTRAL):
                r.unread(b[20:])
            else:
                r.unread(b[12:] if len(b) > 12 else b'')
            good = crc_d == crc
        else:                                            # 크기를 아는 항목
            left = cs
            d = zlib.decompressobj(-15) if meth == 8 else None
            while left:
                c = r.read(min(left, 1 << 20))
                if not c:
                    break
                left -= len(c)
                x = d.decompress(c) if d else c
                crc = zlib.crc32(x, crc)
                size += len(x)
                if w:
                    w.write(x)
            if left:
                if w:
                    w.close()
                    os.remove(tmp)
                st['end'] = '잘림(파일 중간)'
                break
            good = crc == crc_h
        if w:
            w.close()
            if good:
                os.replace(tmp, dst)
                st['ok'] += 1
                st['gb_out'] += size / 1e9
            else:
                os.remove(tmp)
                st['crc_bad'] += 1
        elif dst:
            st['skip_exist'] += 1
        else:
            st['not_wav'] += 1
    st['gb_out'] = round(st['gb_out'], 2)
    print(os.path.basename(os.path.dirname(os.path.abspath(src))), st, flush=True)


if __name__ == '__main__':
    main()
