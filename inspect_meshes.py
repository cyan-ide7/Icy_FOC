import glob
import os
import trimesh
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
stl_dir = os.path.join(BASE_DIR, "repos/OpenQDD-V1/stl/OpenQDD V1 STL Files")
print(f"{'Part':<35} {'Tris':>7} {'Watertight':>10} {'Bounds Min (mm)':>28} {'Bounds Max (mm)':>28} {'Size (mm)':>26} {'Vol(cm3)':>9}")
print("-" * 150)
for path in sorted(glob.glob(os.path.join(stl_dir, "*.stl"))):
    m = trimesh.load(path, force="mesh")
    bmin, bmax = m.bounds
    ext = m.extents
    vol_cm3 = abs(m.volume) / 1000.0
    print(
        f"{os.path.basename(path):<35} {len(m.faces):>7} {str(m.is_watertight):>10} "
        f"[{bmin[0]:7.2f},{bmin[1]:7.2f},{bmin[2]:7.2f}] "
        f"[{bmax[0]:7.2f},{bmax[1]:7.2f},{bmax[2]:7.2f}] "
        f"[{ext[0]:6.2f},{ext[1]:6.2f},{ext[2]:6.2f}] {vol_cm3:9.2f}"
    )
