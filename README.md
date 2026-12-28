# Icy_FOC — Custom RobStride 06 / OpenQDD 9:1 Planetary Actuator Digital Twin

Mechanical validation suite and live 3D **MuJoCo Studio** digital twin for a **RobStride 06–class** (48 V, 9:1 helical planetary, 11 N·m rated / 36 N·m peak, MIT-mode impedance) Quasi-Direct Drive (QDD) robotic actuator.

## What's Inside

| File / Folder | Purpose |
| :--- | :--- |
| `sim_plugin.py` | MuJoCo Studio `SimPlugin`: builds the 3D 9:1 planetary `MjSpec` from `assets/*.stl`, couples the 8T sun / 3× 28T planets / output carrier via exact `mjEQ_JOINT` constraints, and runs the 48 V electro-thermal + MIT impedance controller. |
| `viewer_plugin.py` | MuJoCo Studio Dear ImGui `ViewerPlugin`: MIT presets (`Soft Spring`, `Stiff Servo`, `Pure Torque`, `Sine Track`), $K_p / K_d / \tau_{\text{ff}} / V_{\text{bus}}$ sliders, `Cutaway` & `Explode View` toggles, `Kick Arm` impact test, and live telemetry. |
| `messages.py` | Shared frozen `Event` / `Snapshot` dataclasses between simulation and viewer threads. |
| `scene.xml` | Baked standalone MuJoCo MJCF model referencing `assets/*.stl`. |
| `validate_actuator.py` | Free open-source engineering validation (`trimesh` + `scipy` + `matplotlib`): CAD mesh integrity, AGMA/Lewis 8T sun bending stress, 48 V torque–speed envelope, 2-node winding thermal endurance, and MIT impact test. |
| `inspect_meshes.py` / `measure_assembly.py` | STL watertightness, volume/inertia, pitch diameter, and planet carrier orbit measurement tools. |
| `validation_dashboard.png` / `validation_results.json` | Generated 4-panel validation dashboard and JSON engineering summary. |
| `assets/` | 12 meter-scaled binary `.stl` mechanical meshes adapted from [OpenQDD-V1](https://github.com/aaedmusa/OpenQDD-V1) (`8T` sun, `28T` helical planets, `64T` ring gear, housings, and planet carrier). |

## Quick Start

### 1. Create Environment (Python 3.11+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "mujoco>=4.0.1" trimesh scipy matplotlib numpy pillow openpyxl
```

### 2. Run the Live MuJoCo Studio 3D Digital Twin
* **Native Desktop Window (with MIT control panel & hot reload):**
  ```bash
  PYTHONPATH=. python -m mujoco.studio.viewer \
    --plugins=sim_plugin.py,viewer_plugin.py \
    --hot_reload=all
  ```
* **Browser (`WebViewer`) Mode:**
  ```bash
  PYTHONPATH=. python -m mujoco.studio.viewer \
    --gfx=web \
    --plugins=sim_plugin.py,viewer_plugin.py \
    --hot_reload=all
  ```
* **Classic MuJoCo Viewer (static `scene.xml`):**
  ```bash
  python -m mujoco.viewer --mjcf=scene.xml
  ```

### 3. Re-Run Mechanical, Stress & Electro-Thermal Validation
Clone the upstream CAD reference repo into `repos/OpenQDD-V1` (not committed due to size), extract `OpenQDD V1 STL Files.zip` into `repos/OpenQDD-V1/stl/`, and run:
```bash
python validate_actuator.py
```

## Upstream Hardware References
* **OpenQDD-V1** (9:1 helical planetary QDD): https://github.com/aaedmusa/OpenQDD-V1
* **OpenTorque-Actuator** (herringbone planetary QDD): https://github.com/G-Levine/OpenTorque-Actuator
* **RobStride Product Information** (RS06 reference specs & STEP): https://github.com/RobStride/Product_Information
