"""room_points.npz -> 가우시안 스플랫 .ply
사용: python make_splat.py <room_points.npz> <out.ply> [K] [same|pixel]
K 는 알갱이 크기입니다. 구멍이 보이면 올리고 뭉개지면 내립니다.
same  : 모두 같은 크기 (K 기본 1.4)
pixel : 점마다 사진의 옆 화소까지 거리에 맞춘 크기 (K 기본 0.8). 가까운 곳이 또렷해집니다"""
import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
MODE = sys.argv[4] if len(sys.argv) > 4 else "pixel"
K = float(sys.argv[3]) if len(sys.argv) > 3 else {"same": 1.4, "pixel": 0.8}[MODE]
OPACITY, SH_C0 = 0.9, 0.28209479177387814

d = np.load(src)
xyz, rgb, cams = d["points"], d["colors"], d["camera_positions"]
n = len(xyz)
extent = float((xyz.max(0) - xyz.min(0)).max())
if MODE == "same":
    r = np.full(n, K * extent / np.sqrt(n), np.float32)
else:
    # 점은 사진마다 화소 순서로 저장되어 있어, 배열의 앞뒤 점이 대개 옆 화소입니다
    gap = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    gap = np.minimum(np.r_[gap[0], gap], np.r_[gap, gap[-1]])
    w = 31  # 이웃 31개 중 낮은 쪽 값을 씁니다. 비스듬한 면과 물체 경계에서는 간격이 실제 화소 폭보다 크게 잡힙니다
    gap = np.pad(gap.astype(np.float32), w // 2, mode="edge")
    gap = np.partition(np.lib.stride_tricks.sliding_window_view(gap, w), 7, axis=1)[:, 7]
    gap = np.clip(gap, 1e-3, np.percentile(gap, 99.5))
    # 가까이서 찍은 촘촘한 점이 있는 자리에서는, 멀리서 찍은 성긴 점을 뺍니다 (0.1 크기 칸마다)
    key = np.floor((xyz - xyz.min(0)) / 0.1).astype(np.int64)
    key = key[:, 0] + (key[:, 1] << 20) + (key[:, 2] << 40)
    _, inv = np.unique(key, return_inverse=True)
    best = np.full(inv.max() + 1, np.inf); np.minimum.at(best, inv, gap)
    keep = gap <= 2.0 * best[inv]
    xyz, rgb, r = xyz[keep], rgb[keep], (K * gap[keep]).astype(np.float32)
    print(f"겹친 성긴 점 {n - keep.sum():,}개 제외"); n = len(xyz)

out = np.zeros((n, 17), dtype="<f4")
out[:, 0:3] = xyz * np.array([1, -1, -1], np.float32)      # Y 아래 -> Y 위
out[:, 6:9] = (rgb.astype(np.float32) / 255 - 0.5) / SH_C0
out[:, 9] = np.log(OPACITY / (1 - OPACITY))
out[:, 10:13] = np.log(r)[:, None]
out[:, 13] = 1
names = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {a}\n" for a in names) + "end_header\n"
with open(dst, "wb") as f:
    f.write(head.encode()); f.write(out.tobytes())
print(f"{n:,}개, K={K}, 반지름 중앙값 {np.median(r):.4f}, 긴 변 {extent:.2f}, 알갱이당 {out.nbytes/n:.0f}바이트")
print("카메라(뒤집은 좌표):", np.round(cams * [1, -1, -1], 2).tolist())
