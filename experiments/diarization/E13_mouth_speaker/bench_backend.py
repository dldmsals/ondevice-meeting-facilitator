# 478점 모델 한 번 실행에 드는 시간과 CPU 시간 (backend별). 내용과 무관해 빈 입력을 쓴다
import os, sys, time, numpy as np
sys.path.insert(0, os.path.expanduser("~/rubik-model-collision/src"))
import tflite_qnn as T
be = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
m = T.Model("models/face_landmarks_detector_478.tflite", backend=be, threads=2)
x = np.random.rand(1, 256, 256, 3).astype(np.float32)
for _ in range(20): m.set_input(0, x); m.invoke()
w = []; c0 = time.process_time(); t0 = time.perf_counter()
for _ in range(N):
    s = time.perf_counter(); m.set_input(0, x); m.invoke(); w.append(time.perf_counter() - s)
wall = time.perf_counter() - t0; cpu = time.process_time() - c0
w.sort()
print(f"{be}: 1회 중위 {w[N//2]*1000:.2f}ms p95 {w[int(N*.95)]*1000:.2f}ms | CPU 시간 1회당 {cpu/N*1000:.2f}ms (벽시계 대비 {cpu/wall*100:.0f}%)", flush=True)
os._exit(0)
