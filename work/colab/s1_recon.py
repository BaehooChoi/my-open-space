# 1) frames.zip 풀기 → MapAnything 복원 → room_points.npz
import glob, os, subprocess, sys, time, zipfile

t0 = time.time()
os.makedirs('/content/frames', exist_ok=True)
with zipfile.ZipFile('/content/frames.zip') as z:
    for name in z.namelist():
        if name.lower().endswith('.jpg'):
            with open('/content/frames/' + os.path.basename(name), 'wb') as f:
                f.write(z.read(name))

if not os.path.isdir('/content/map-anything'):
    subprocess.run('git clone -q --depth 1 https://github.com/facebookresearch/map-anything.git /content/map-anything', shell=True, check=True)
    subprocess.run('pip install -q -e /content/map-anything', shell=True, check=True)
sys.path.insert(0, '/content/map-anything')

import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

assert torch.cuda.is_available(), 'T4 GPU 런타임이 필요합니다'
model = MapAnything.from_pretrained('facebook/map-anything-apache').to('cuda').eval()
paths = sorted(glob.glob('/content/frames/*.jpg'))
views = load_images(paths)
print(f'{len(paths)}장 복원 시작 ({time.time()-t0:.0f}초)')
torch.cuda.reset_peak_memory_stats()
pred = model.infer(views, memory_efficient_inference=True, minibatch_size=1,
                   use_amp=True, amp_dtype='fp16',   # T4 에는 bf16 이 없습니다
                   apply_mask=True, mask_edges=True, apply_confidence_mask=False)
print(f'최대 GPU 메모리 {torch.cuda.max_memory_allocated()/1e9:.1f}GB')

pts, cols, cams = [], [], []
for v in pred:
    m = v['mask'][0, ..., 0].cpu().numpy().astype(bool)
    pts.append(v['pts3d'][0].cpu().numpy()[m])
    cols.append((v['img_no_norm'][0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[m])
    cams.append(v['camera_poses'][0].cpu().numpy())
xyz, rgb, cams = np.concatenate(pts), np.concatenate(cols), np.stack(cams)

lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
keep = np.all((xyz > lo) & (xyz < hi), axis=1)
xyz, rgb = xyz[keep].astype(np.float32), rgb[keep]
ratio = np.linalg.norm(np.ptp(cams[:, :3, 3], axis=0)) / np.linalg.norm(np.ptp(xyz, axis=0))
np.savez('/content/room_points.npz', points=xyz, colors=rgb,
         camera_positions=cams[:, :3, 3].astype(np.float32))
print(f'점 {len(xyz):,}개, 카메라 퍼짐 비율 {ratio:.3f}, room_points.npz {os.path.getsize("/content/room_points.npz")/1e6:.1f}MB ({time.time()-t0:.0f}초)')

del model, pred, views
torch.cuda.empty_cache()
