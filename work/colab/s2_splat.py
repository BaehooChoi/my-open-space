# 2) room_points.npz → INRIA 이진 scene.ply (f_rest 없음) → scene.sog
import os, subprocess
import numpy as np

d = np.load('/content/room_points.npz')
xyz, rgb = d['points'], d['colors']
if rgb.dtype != np.uint8:
    rgb = (rgb * 255 if rgb.max() <= 1.0 else rgb).clip(0, 255).astype(np.uint8)

K, OPACITY, SH_C0 = 0.9, 0.9, 0.28209479177387814
n = len(xyz)
r = K * float(np.ptp(xyz, axis=0).max()) / np.sqrt(n)

out = np.zeros((n, 17), dtype='<f4')
out[:, 0:3] = xyz * np.array([1, -1, -1], dtype=np.float32)   # y, z 뒤집기
out[:, 6:9] = (rgb.astype(np.float32) / 255.0 - 0.5) / SH_C0   # 0차 SH
out[:, 9] = np.log(OPACITY / (1 - OPACITY))
out[:, 10:13] = np.log(r)
out[:, 13] = 1.0
names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
         'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\n'
          + ''.join(f'property float {p}\n' for p in names) + 'end_header\n')
with open('/content/scene.ply', 'wb') as f:
    f.write(header.encode())
    f.write(out.tobytes())
size = os.path.getsize('/content/scene.ply')
print(f'알갱이 {n:,}개, 반지름 {r:.5f}, scene.ply {size/1e6:.1f}MB, 알갱이당 {(size-len(header))/n:.0f}바이트')
del out

subprocess.run('npx -y @playcanvas/splat-transform@3.10.3 -w /content/scene.ply /content/scene.sog', shell=True, check=True)
print(f'scene.sog {os.path.getsize("/content/scene.sog")/1e6:.1f}MB')
