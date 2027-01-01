"""Colab: frames -> points -> splats -> scene.sog (room-3d skill, steps 2-7)."""
import glob, os, subprocess, sys, time

T0 = time.time()


def step(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


if not os.path.isdir("/content/map-anything"):
    step("installing map-anything")
    sh("git clone -q --depth 1 https://github.com/facebookresearch/map-anything.git /content/map-anything")
    sh("pip install -q -e /content/map-anything")
sys.path.insert(0, "/content/map-anything")

import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

step("loading model")
model = MapAnything.from_pretrained("facebook/map-anything-apache").to("cuda").eval()

paths = sorted(glob.glob("/content/frames/*.jpg"))
views = load_images(paths)
step(f"reconstructing {len(paths)} frames")
pred = model.infer(views, memory_efficient_inference=True, minibatch_size=1,
                   use_amp=True, amp_dtype="fp16",
                   apply_mask=True, mask_edges=True, apply_confidence_mask=False)
step(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")

pts, cols, cams = [], [], []
for v in pred:
    m = v["mask"][0, ..., 0].cpu().numpy().astype(bool)
    pts.append(v["pts3d"][0].cpu().numpy()[m])
    cols.append((v["img_no_norm"][0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)[m])
    cams.append(v["camera_poses"][0].cpu().numpy())
xyz, rgb, cams = np.concatenate(pts), np.concatenate(cols), np.stack(cams)
step(f"points {len(xyz):,}")

lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
keep = np.all((xyz > lo) & (xyz < hi), axis=1)
xyz, rgb = xyz[keep], rgb[keep]
cpos = cams[:, :3, 3]
ratio = np.linalg.norm(np.ptp(cpos, axis=0)) / np.linalg.norm(np.ptp(xyz, axis=0))
step(f"points after trim {len(xyz):,} / camera spread ratio {ratio:.3f}")

n = len(xyz)
r = 1.4 * float(np.ptp(xyz, axis=0).max()) / np.sqrt(n)
out = np.zeros((n, 17), dtype=np.float32)
out[:, 0:3] = xyz * np.array([1, -1, -1])          # Y-down -> Y-up
out[:, 6:9] = (rgb / 255.0 - 0.5) / 0.28209479177387814
out[:, 9] = np.log(0.9 / 0.1)
out[:, 10:13] = np.log(r)
out[:, 13] = 1.0
names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
         "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
          + "".join(f"property float {p}\n" for p in names) + "end_header\n")
with open("/content/scene.ply", "wb") as f:
    f.write(header.encode())
    f.write(out.tobytes())

step("compressing to .sog")
sh("npx -y @playcanvas/splat-transform@3.10.3 -w /content/scene.ply /content/scene.sog")
step(f"DONE scene.sog {os.path.getsize('/content/scene.sog') / 1e6:.1f}MB, splats {n:,}")
