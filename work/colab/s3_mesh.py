# 3) 메시: 격자 → 구멍 메우기 → 흐림 → marching cubes → 타우빈 → 단순화 → room_mesh.glb
import subprocess
subprocess.run('pip install -q trimesh fast-simplification', shell=True, check=True)
import time
import numpy as np, trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

VOXEL = 0.05      # 격자 한 칸. 작을수록 또렷하고 구멍이 늘어납니다
MAX_DIST = 22.0   # 카메라에서 이보다 먼 점(먼 산, 나무)은 버립니다
CLOSE = 1         # 구멍 메우기 정도(칸)
FACES = 350_000   # 줄인 뒤 삼각형 수

t = time.time()
d = np.load('/content/room_points.npz')
flip = np.array([1, -1, -1], np.float32)
P, C = d["points"] * flip, d["colors"]
near = cKDTree(d["camera_positions"] * flip).query(P, workers=-1)[0] < MAX_DIST
P, C = P[near], C[near]
lo = P.min(0) - VOXEL * 4
idx = ((P - lo) / VOXEL).astype(np.int32)
grid = np.zeros(idx.max(0) + 5, bool)
grid[tuple(idx.T)] = True
grid = ndimage.binary_closing(grid, ndimage.generate_binary_structure(3, 1), iterations=CLOSE)
vol = ndimage.gaussian_filter(grid.astype(np.float32), 0.8)
del grid
V, F, _, _ = measure.marching_cubes(vol, 0.40)
del vol
m = trimesh.Trimesh(V * VOXEL + lo + VOXEL / 2, F, process=True)

# 떠 있는 작은 부스러기 버리기
lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
m.update_faces(np.bincount(lab)[lab] > 3000)
m.remove_unreferenced_vertices()
trimesh.smoothing.filter_taubin(m, iterations=8)
if len(m.faces) > FACES:
    m = m.simplify_quadric_decimation(face_count=FACES)
trimesh.repair.fix_normals(m, multibody=True)

# 색: 가까운 점들의 평균. 점에서 먼 곳(메워서 생긴 면)은 이웃 색으로 채웁니다
dist, j = cKDTree(P).query(m.vertices, k=4, workers=-1)
col = C[j].astype(np.float32).mean(1)
far = dist[:, 0] > VOXEL * 2.5
e = m.edges_unique
for _ in range(30):
    acc = np.zeros_like(col); cnt = np.zeros(len(col))
    for a, b in ((0, 1), (1, 0)):
        np.add.at(acc, e[:, a], col[e[:, b]]); np.add.at(cnt, e[:, a], 1)
    col[far] = acc[far] / np.maximum(cnt[far], 1)[:, None]
rgba = np.full((len(col), 4), 255, np.uint8); rgba[:, :3] = col.clip(0, 255)
m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=rgba)
m.export('/content/room_mesh.glb')
print(f"점 {len(P):,}개 사용, 정점 {len(m.vertices):,}, 삼각형 {len(m.faces):,}, 메워 만든 정점 {far.mean()*100:.0f}%")
print("범위", m.bounds.round(1).tolist(), f"{time.time()-t:.0f}초")
