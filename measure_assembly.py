import os
import numpy as np
import trimesh

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
stl_dir = os.path.join(BASE_DIR, "repos/OpenQDD-V1/stl/OpenQDD V1 STL Files")

def radial_profile(filename, y_slices):
    m = trimesh.load(os.path.join(stl_dir, filename), force="mesh")
    v = m.vertices
    r = np.hypot(v[:, 0], v[:, 2])
    print(f"\n=== {filename} (Y: {v[:,1].min():.2f} .. {v[:,1].max():.2f}) ===")
    for y0, y1 in y_slices:
        mask = (v[:, 1] >= y0) & (v[:, 1] <= y1)
        if np.any(mask):
            rs = r[mask]
            print(f"  Y in [{y0:6.1f}, {y1:6.1f}]: r_min={rs.min():6.2f} mm, r_max={rs.max():6.2f} mm (OD={2*rs.max():6.2f} mm)")

radial_profile("8T_Helical_Sun_Gear.stl", [(-18, -5), (-5, 0), (1, 10), (11, 21)])
radial_profile("28T_Helical_Planet_Gear.stl", [(0, 11)])
radial_profile("Gearbox(64T).stl", [(-3, 0), (1, 10), (11, 14)])
radial_profile("Planet_Carrier_Bottom.stl", [(-13, -1), (1, 15)])
radial_profile("Planet_Carrier_Top.stl", [(-10, -2), (-2, 2)])
radial_profile("BLDC_Casing.stl", [(-6, 0), (1, 31)])
radial_profile("Output_Bearing_Casing.stl", [(-13, 0)])
radial_profile("Gearbox_Cover.stl", [(-8, 0)])

# Detect planet post centers in Planet_Carrier_Bottom (y > 2 mm where posts protrude)
pcb = trimesh.load(os.path.join(stl_dir, "Planet_Carrier_Bottom.stl"), force="mesh")
posts = pcb.vertices[pcb.vertices[:, 1] > 4.0]
angles = np.degrees(np.arctan2(posts[:, 2], posts[:, 0]))
radii = np.hypot(posts[:, 0], posts[:, 2])
print("\n=== Planet Carrier Bottom Posts (y > 4 mm) ===")
# Cluster by 120-degree sectors
for sector_idx in range(3):
    # find rough clusters via k-means-like angle binning
    pass
# Simple angular histogram / centroid check
for a_center in [-150, -90, -30, 0, 30, 60, 90, 120, 150, 180]:
    d = ((angles - a_center + 180) % 360) - 180
    mask = np.abs(d) < 18
    if mask.sum() > 20:
        cx, cz = posts[mask, 0].mean(), posts[mask, 2].mean()
        print(f"  Sector ~{a_center:4d} deg: n={mask.sum():4d}, center=({cx:6.2f}, {cz:6.2f}), r_orbit={np.hypot(cx, cz):6.2f} mm, r_spread=[{radii[mask].min():.2f}, {radii[mask].max():.2f}]")
