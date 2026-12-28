"""Simulation-side MuJoCo Studio plugin for the OpenQDD-V1 / RobStride 06
9:1 Helical Planetary Actuator Digital Twin.

Loads the real downloaded OpenQDD-V1 STL meshes, couples the 8T sun gear,
3x 28T helical planet gears, and planet carrier/output arm via exact kinematic
joint constraints, and runs a 48 V electro-thermal + MIT-mode impedance loop.
"""

import math
import os

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSET_DIR = os.path.join(WORKSPACE_DIR, 'assets')
SCENE_XML = os.path.join(WORKSPACE_DIR, 'scene.xml')

# OpenQDD-V1 / RobStride 06 electromechanical constants
GEAR_RATIO = 9.0                     # 1 + 64 / 8 = 9.0:1
PLANET_REL_RATIO = -64.0 / 28.0      # Planet spin relative to carrier
PLANET_ORBIT_R = 0.02689             # Measured from Planet_Carrier_Bottom.stl
PLANET_ANGLES_DEG = (60.0, 180.0, 300.0)

KV_MOTOR = 90.0                      # Eaglepower 8308 90KV / RS06 class
KE_MOTOR = 60.0 / (2.0 * math.pi * KV_MOTOR)
ETA_GEAR = 0.92
KT_OUT = KE_MOTOR * GEAR_RATIO * ETA_GEAR   # ~0.878 N·m / A_q
R_PHASE_25C = 0.14                   # Ohm
I_PEAK_LIMIT = 57.0                  # A_pk (RS06 spec)
TAU_PEAK_LIMIT = 36.0                # N·m (RS06 spec)
I_ROTOR = 4.5e-5                     # kg·m^2
REFLECTED_ARMATURE = I_ROTOR * (GEAR_RATIO ** 2)  # 0.00365 kg·m^2

# 2-node thermal RC constants (copper winding <-> aluminum housing <-> ambient)
C_TH_W = 110.0   # J/K
C_TH_H = 380.0   # J/K
R_TH_WH = 1.4    # K/W
R_TH_HA = 2.2    # K/W
T_AMB = 25.0


class SimPlugin(plugin.SimPlugin):
  """Builds the 3D 9:1 QDD actuator model and runs MIT impedance + thermal physics."""

  # Structural / visual parameters (rebuild MjSpec on change)
  cutaway: bool = True
  explode: float = 0.0
  payload_kg: float = 1.5
  arm_length_m: float = 0.30

  # Live MIT controller parameters
  q_des_deg: float = 0.0
  dq_des_rads: float = 0.0
  kp: float = 40.0
  kd: float = 2.5
  tau_ff: float = 4.4
  auto_gravity_comp: bool = True
  sine_wave: bool = True
  v_bus: float = 48.0

  # Runtime physics / thermal state
  spec: mujoco.MjSpec | None = None
  temp_winding_c: float = T_AMB
  temp_housing_c: float = T_AMB
  kick_remaining_s: float = 0.0
  kick_torque_nm: float = 0.0
  last_tau_cmd: float = 0.0
  last_tau_out: float = 0.0
  last_i_pk: float = 0.0
  last_bemf_v: float = 0.0
  last_derating: bool = False
  last_vlim: bool = False
  step_counter: int = 0

  # Cached model indices
  jnt_out_qpos: int = 0
  jnt_out_dof: int = 0
  act_out_id: int = 0

  def _mesh_path(self, name: str) -> str:
    return os.path.join(ASSET_DIR, f'{name}.stl')

  def build_spec(self) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = 'robstride06_openqdd_twin'
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.gravity = [0.0, 0.0, -9.81]

    # Visual studio lighting & camera framing
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]
    spec.visual.headlight.ambient = [0.32, 0.32, 0.35]
    spec.visual.headlight.specular = [0.25, 0.25, 0.25]
    spec.visual.global_.azimuth = 142
    spec.visual.global_.elevation = -18

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.18, 0.24, 0.34],
        rgb2=[0.05, 0.07, 0.11],
        width=512,
        height=2048,
    )
    spec.add_texture(
        name='bench_grid',
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.18, 0.21, 0.25],
        rgb2=[0.14, 0.16, 0.20],
        markrgb=[0.35, 0.40, 0.48],
        width=300,
        height=300,
    )
    mat_floor = spec.add_material(
        name='bench_floor', texrepeat=[8, 8], texuniform=True, reflectance=0.12
    )
    mat_floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'bench_grid'

    # Register all real downloaded OpenQDD-V1 binary STL meshes (already in meters)
    mesh_names = [
        'sun_gear',
        'planet_gear',
        'ring_gear',
        'bldc_casing',
        'bearing_casing',
        'gearbox_cover',
        'carrier_bottom',
        'carrier_bcover',
        'carrier_top',
        'magnet_holder',
        'driver_cover',
        'output_mount',
    ]
    for mname in mesh_names:
      spec.add_mesh(name=mname, file=self._mesh_path(mname))

    world = spec.worldbody
    world.add_light(
        pos=[0.6, -0.8, 1.2],
        dir=[-0.4, 0.6, -0.8],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_light(
        pos=[-0.5, 0.7, 0.9],
        dir=[0.4, -0.5, -0.7],
        diffuse=[0.4, 0.45, 0.5],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_geom(
        name='floor',
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        material='bench_floor',
    )

    # Explode axial offsets (meters along Y-axis)
    ex = float(self.explode)
    alpha_shell = 0.26 if self.cutaway else 0.95
    alpha_ring = 0.35 if self.cutaway else 0.95

    # Center of actuator axis above dyno bench
    hub_z = 0.38

    # -----------------------------------------------------------------------
    # 1. RIGID BENCHTOP DYNO STAND + STATIONARY ACTUATOR HOUSING
    # -----------------------------------------------------------------------
    stand = world.add_body(name='dyno_stand', pos=[0.0, 0.0, 0.0])
    # Heavy bench base plate
    stand.add_geom(
        name='stand_base',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.055, 0.015],
        size=[0.13, 0.10, 0.015],
        rgba=[0.18, 0.20, 0.24, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Vertical mounting column holding rear of actuator
    stand.add_geom(
        name='stand_pillar',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.095, hub_z * 0.5],
        size=[0.048, 0.020, hub_z * 0.5],
        rgba=[0.22, 0.25, 0.30, 1.0],
        contype=0,
        conaffinity=0,
    )
    # Mounting cradle collar around actuator rear
    stand.add_geom(
        name='stand_cradle',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, -0.068, hub_z],
        euler=[90, 0, 0],
        size=[0.052, 0.016],
        rgba=[0.25, 0.28, 0.34, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Stationary Housing Sub-Assembly (Real OpenQDD-V1 STL parts)
    housing = stand.add_body(name='actuator_housing', pos=[0.0, 0.0, hub_z])

    # Fixed 64T Helical Ring Gear (gearbox mesh reference plane: y = 0..14 mm)
    housing.add_geom(
        name='ring_gear_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='ring_gear',
        pos=[0.0, 0.0, 0.0],
        rgba=[0.22, 0.26, 0.34, alpha_ring],
        contype=0,
        conaffinity=0,
    )
    # BLDC Motor Casing behind ring gear
    housing.add_geom(
        name='bldc_casing_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='bldc_casing',
        pos=[0.0, -0.034 - 0.055 * ex, 0.0],
        rgba=[0.16, 0.18, 0.22, alpha_shell],
        contype=0,
        conaffinity=0,
    )
    # Visual Copper Stator Core inside BLDC Casing (stationary)
    housing.add_geom(
        name='copper_stator_visual',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, -0.020 - 0.055 * ex, 0.0],
        euler=[90, 0, 0],
        size=[0.036, 0.009],
        rgba=[0.82, 0.45, 0.18, 0.95],
        contype=0,
        conaffinity=0,
    )
    # Rear FOC Driver PCB (green circular board) + ODrive/Controller Cover
    housing.add_geom(
        name='foc_pcb_visual',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, -0.044 - 0.105 * ex, 0.0],
        euler=[90, 0, 0],
        size=[0.034, 0.002],
        rgba=[0.10, 0.52, 0.28, 0.98],
        contype=0,
        conaffinity=0,
    )
    housing.add_geom(
        name='driver_cover_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='driver_cover',
        pos=[0.0, -0.042 - 0.135 * ex, 0.0],
        rgba=[0.12, 0.14, 0.18, alpha_shell],
        contype=0,
        conaffinity=0,
    )
    # Front Output Bearing Casing (holds 75x95x10 mm thin-section output bearing)
    housing.add_geom(
        name='bearing_casing_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='bearing_casing',
        pos=[0.0, 0.027 + 0.045 * ex, 0.0],
        rgba=[0.20, 0.24, 0.30, alpha_shell],
        contype=0,
        conaffinity=0,
    )
    # Visual Crossed-Roller / Thin-Section Output Bearing Ring
    housing.add_geom(
        name='output_bearing_visual',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.020 + 0.030 * ex, 0.0],
        euler=[90, 0, 0],
        size=[0.0475, 0.005],
        rgba=[0.74, 0.77, 0.82, 0.45 if self.cutaway else 0.9],
        contype=0,
        conaffinity=0,
    )
    # Front Gearbox Cover
    housing.add_geom(
        name='gearbox_cover_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='gearbox_cover',
        pos=[0.0, 0.035 + 0.075 * ex, 0.0],
        rgba=[0.18, 0.20, 0.25, alpha_shell],
        contype=0,
        conaffinity=0,
    )

    # -----------------------------------------------------------------------
    # 2. FAST-SPINNING INPUT: OUTRUNNER ROTOR + 8T HELICAL SUN GEAR (9x SPEED)
    # -----------------------------------------------------------------------
    sun_body = housing.add_body(name='rotor_and_sun', pos=[0.0, -0.002 - 0.025 * ex, 0.0])
    sun_body.add_joint(
        name='sun_joint',
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        damping=0.0,
        armature=0.0,
    )
    sun_body.mass = 0.18
    sun_body.ipos = [0.0, -0.01, 0.0]
    sun_body.inertia = [1.2e-4, I_ROTOR, 1.2e-4]

    # Real 8T Helical Sun Gear STL
    sun_body.add_geom(
        name='sun_gear_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='sun_gear',
        rgba=[0.95, 0.36, 0.22, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    # Outrunner Rotor Bell (Eaglepower 8308 OD 83 mm) + visual pole stripes
    sun_body.add_geom(
        name='rotor_bell_visual',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, -0.018 - 0.025 * ex, 0.0],
        euler=[90, 0, 0],
        size=[0.044, 0.010],
        rgba=[0.88, 0.28, 0.18, 0.45 if self.cutaway else 0.92],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    for k in range(6):
      ang = math.radians(k * 60.0)
      sun_body.add_geom(
          name=f'rotor_pole_{k}',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.043 * math.cos(ang), -0.018 - 0.025 * ex, 0.043 * math.sin(ang)],
          euler=[0, -k * 60.0, 0],
          size=[0.0025, 0.009, 0.006],
          rgba=[0.98, 0.80, 0.20, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
    # Rear Encoder Magnet Holder STL
    sun_body.add_geom(
        name='magnet_holder_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='magnet_holder',
        pos=[0.0, -0.036 - 0.065 * ex, 0.0],
        rgba=[0.96, 0.72, 0.12, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # -----------------------------------------------------------------------
    # 3. SLOW OUTPUT: PLANET CARRIER + 3x 28T HELICAL PLANETS + TEST ARM (1x)
    # -----------------------------------------------------------------------
    carrier = housing.add_body(name='planet_carrier_output', pos=[0.0, 0.0, 0.0])
    carrier.add_joint(
        name='output_joint',
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        armature=REFLECTED_ARMATURE,
        damping=0.16,
        frictionloss=0.12,
    )

    # Real Planet Carrier Bottom, Top & Output Mount STLs
    carrier.add_geom(
        name='carrier_bottom_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='carrier_bottom',
        pos=[0.0, 0.000 + 0.025 * ex, 0.0],
        rgba=[0.16, 0.62, 0.88, 0.82 if self.cutaway else 1.0],
        contype=0,
        conaffinity=0,
        mass=0.08,
    )
    carrier.add_geom(
        name='carrier_top_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='carrier_top',
        pos=[0.0, 0.024 + 0.065 * ex, 0.0],
        rgba=[0.14, 0.56, 0.82, 0.85 if self.cutaway else 1.0],
        contype=0,
        conaffinity=0,
        mass=0.06,
    )
    carrier.add_geom(
        name='output_mount_mesh',
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='output_mount',
        pos=[0.0, 0.026 + 0.095 * ex, 0.0],
        rgba=[0.12, 0.50, 0.76, 1.0],
        contype=0,
        conaffinity=0,
        mass=0.06,
    )

    # 3x Real 28T Helical Planet Gears orbiting at exact CAD pin radius (26.89 mm)
    for i, deg in enumerate(PLANET_ANGLES_DEG):
      rad = math.radians(deg)
      px = PLANET_ORBIT_R * math.cos(rad)
      pz = PLANET_ORBIT_R * math.sin(rad)
      pbody = carrier.add_body(
          name=f'planet_{i}',
          pos=[px, 0.0015 + 0.015 * ex, pz],
      )
      pbody.add_joint(
          name=f'planet_joint_{i}',
          type=mujoco.mjtJoint.mjJNT_HINGE,
          axis=[0.0, 1.0, 0.0],
          damping=0.0,
          armature=0.0,
      )
      pbody.mass = 0.045
      pbody.ipos = [0.0, 0.0055, 0.0]
      pbody.inertia = [8e-6, 1.2e-5, 8e-6]
      pbody.add_geom(
          name=f'planet_gear_mesh_{i}',
          type=mujoco.mjtGeom.mjGEOM_MESH,
          meshname='planet_gear',
          rgba=[0.95, 0.74, 0.22, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      # Small visual marker dot on each planet so its spin is unmistakable
      pbody.add_geom(
          name=f'planet_dot_{i}',
          type=mujoco.mjtGeom.mjGEOM_SPHERE,
          pos=[0.014, 0.0115, 0.0],
          size=[0.0028],
          rgba=[0.90, 0.18, 0.14, 1.0],
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

    # Dyno Test Arm + Tip Payload Mass attached to Output Mount
    arm_y = 0.056 + 0.115 * ex
    arm_len = float(self.arm_length_m)
    carrier.add_geom(
        name='dyno_arm_bar',
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[arm_len * 0.5, arm_y, 0.0],
        size=[arm_len * 0.5, 0.008, 0.016],
        rgba=[0.22, 0.78, 0.62, 1.0],
        mass=0.22,
        contype=1,
        conaffinity=1,
    )
    # Tip Payload Cylinder (grabbable with Ctrl+Right-Click in MuJoCo Studio!)
    payload_m = max(0.05, float(self.payload_kg))
    payload_r = 0.022 + 0.009 * min(3.0, payload_m)
    carrier.add_geom(
        name='tip_payload',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[arm_len, arm_y, 0.0],
        euler=[90, 0, 0],
        size=[payload_r, 0.022],
        rgba=[0.95, 0.42, 0.16, 1.0],
        mass=payload_m,
        contype=1,
        conaffinity=1,
    )
    # Target Angle Reference Indicator Site (visual marker on world)
    world.add_site(
        name='hub_center_site',
        pos=[0.0, arm_y, hub_z],
        size=[0.008],
        rgba=[0.2, 0.9, 0.4, 0.8],
    )

    # -----------------------------------------------------------------------
    # 4. EXACT PLANETARY KINEMATIC CONSTRAINTS (mjEQ_JOINT)
    # -----------------------------------------------------------------------
    eq_sun = spec.add_equality(
        name='eq_sun_9to1',
        type=mujoco.mjtEq.mjEQ_JOINT,
        objtype=mujoco.mjtObj.mjOBJ_JOINT,
        name1='sun_joint',
        name2='output_joint',
    )
    eq_sun.data[0:5] = [0.0, GEAR_RATIO, 0.0, 0.0, 0.0]

    for i in range(3):
      eq_p = spec.add_equality(
          name=f'eq_planet_{i}',
          type=mujoco.mjtEq.mjEQ_JOINT,
          objtype=mujoco.mjtObj.mjOBJ_JOINT,
          name1=f'planet_joint_{i}',
          name2='output_joint',
      )
      eq_p.data[0:5] = [0.0, PLANET_REL_RATIO, 0.0, 0.0, 0.0]

    # -----------------------------------------------------------------------
    # 5. TORQUE ACTUATOR ON OUTPUT JOINT (Driven by MIT + Electro-Thermal Loop)
    # -----------------------------------------------------------------------
    act = spec.add_actuator(
        name='rs06_torque',
        target='output_joint',
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    act.set_to_motor()
    act.ctrllimited = True
    act.ctrlrange = [-TAU_PEAK_LIMIT, TAU_PEAK_LIMIT]

    return spec

  def _cache_ids(self, model: mujoco.MjModel) -> None:
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'output_joint')
    self.jnt_out_qpos = int(model.jnt_qposadr[jnt_id])
    self.jnt_out_dof = int(model.jnt_dofadr[jnt_id])
    self.act_out_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'rs06_torque')
    )

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = self.build_spec()
    self.handle.set_model(self.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._cache_ids(event.model)

  @messages.handler
  def on_reset(self, event: messages.ResetEvent) -> None:
    del event
    self.temp_winding_c = T_AMB
    self.temp_housing_c = T_AMB
    self.kick_remaining_s = 0.0
    self.kick_torque_nm = 0.0
    self.step_counter = 0

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_geometry_config(self, snap: user_messages.GeometryConfig) -> None:
    self.cutaway = snap.cutaway
    self.explode = snap.explode
    self.payload_kg = snap.payload_kg
    self.arm_length_m = snap.arm_length_m
    self.handle.reload()

  @messages.handler
  def on_control_config(self, snap: user_messages.ControlConfig) -> None:
    self.q_des_deg = snap.q_des_deg
    self.dq_des_rads = snap.dq_des_rads
    self.kp = snap.kp
    self.kd = snap.kd
    self.tau_ff = snap.tau_ff
    self.auto_gravity_comp = snap.auto_gravity_comp
    self.sine_wave = snap.sine_wave
    self.v_bus = snap.v_bus

  @messages.handler
  def on_kick_arm(self, event: user_messages.KickArmEvent) -> None:
    self.kick_torque_nm = event.torque_nm
    self.kick_remaining_s = event.duration_s

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, 'w', encoding='utf-8') as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    model, data = event.model, event.data
    dt = float(model.opt.timestep)

    # Joint angle convention: +Y rotation rotates +X arm toward -Z,
    # so angle upward from horizontal +X is q_up = -qpos.
    q_jnt = float(data.qpos[self.jnt_out_qpos])
    dq_jnt = float(data.qvel[self.jnt_out_dof])
    q_up = -q_jnt
    dq_up = -dq_jnt

    if self.sine_wave:
      t = float(data.time)
      q_des_rad = math.radians(45.0) * math.sin(1.8 * t)
      dq_des_rad = math.radians(45.0) * 1.8 * math.cos(1.8 * t)
    else:
      q_des_rad = math.radians(self.q_des_deg)
      dq_des_rad = self.dq_des_rads

    # Optional gravity compensation feedforward (matches arm + payload mass)
    if self.auto_gravity_comp:
      tau_grav_comp = (
          self.payload_kg * 9.81 * self.arm_length_m
          + 0.22 * 9.81 * (0.5 * self.arm_length_m)
      ) * math.cos(q_up)
    else:
      tau_grav_comp = self.tau_ff

    # 1. MIT Impedance Law
    tau_cmd = (
        self.kp * (q_des_rad - q_up)
        + self.kd * (dq_des_rad - dq_up)
        + tau_grav_comp
    )

    # 2. Back-EMF Voltage Ceiling (48 V bus & 9:1 speed)
    omega_motor = abs(dq_up) * GEAR_RATIO
    v_bemf = KE_MOTOR * omega_motor
    v_avail = max(0.0, self.v_bus - v_bemf)
    r_phase_hot = R_PHASE_25C * (1.0 + 0.00393 * (self.temp_winding_c - 25.0))
    i_vlim = v_avail / (1.5 * r_phase_hot)
    tau_vlim = KT_OUT * min(I_PEAK_LIMIT, i_vlim)
    voltage_limited = abs(tau_cmd) > tau_vlim and tau_vlim < TAU_PEAK_LIMIT

    # 3. Thermal Derating above 105 C (ramps limit smoothly down to 11 N·m at 120 C)
    if self.temp_winding_c > 105.0:
      frac = min(1.0, (self.temp_winding_c - 105.0) / 15.0)
      tau_th_lim = TAU_PEAK_LIMIT - frac * (TAU_PEAK_LIMIT - 11.0)
      derating = True
    else:
      tau_th_lim = TAU_PEAK_LIMIT
      derating = False

    tau_cap = min(TAU_PEAK_LIMIT, tau_vlim, tau_th_lim)
    tau_out = float(np.clip(tau_cmd, -tau_cap, tau_cap))

    # Apply external disturbance kick if active
    tau_dist = 0.0
    if self.kick_remaining_s > 0.0:
      tau_dist = self.kick_torque_nm
      self.kick_remaining_s = max(0.0, self.kick_remaining_s - dt)

    # Map upward torque back to MuJoCo +Y joint sign (-tau_up)
    data.ctrl[self.act_out_id] = -(tau_out + tau_dist)

    # 4. Update 2-Node Stator Copper Thermal Model
    i_pk = min(I_PEAK_LIMIT, abs(tau_out) / KT_OUT * math.sqrt(2.0))
    p_copper = 1.5 * (i_pk ** 2) * r_phase_hot
    d_tw = (p_copper - (self.temp_winding_c - self.temp_housing_c) / R_TH_WH) / C_TH_W
    d_th = (
        (self.temp_winding_c - self.temp_housing_c) / R_TH_WH
        - (self.temp_housing_c - T_AMB) / R_TH_HA
    ) / C_TH_H
    self.temp_winding_c = max(T_AMB, self.temp_winding_c + d_tw * dt)
    self.temp_housing_c = max(T_AMB, self.temp_housing_c + d_th * dt)

    self.last_tau_cmd = tau_cmd
    self.last_tau_out = tau_out
    self.last_i_pk = i_pk
    self.last_bemf_v = v_bemf
    self.last_derating = derating
    self.last_vlim = voltage_limited

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    self.step_counter += 1
    if self.step_counter % 8 != 0:
      return
    data = event.data
    q_up = -float(data.qpos[self.jnt_out_qpos])
    dq_up = -float(data.qvel[self.jnt_out_dof])
    out_rpm = dq_up * 60.0 / (2.0 * math.pi)
    q_des_show = (
        45.0 * math.sin(1.8 * float(data.time))
        if self.sine_wave
        else self.q_des_deg
    )
    self.handle.send_to_viewer(
        user_messages.ActuatorTelemetry(
            sim_time=float(data.time),
            q_deg=math.degrees(q_up),
            q_des_deg=q_des_show,
            output_rpm=out_rpm,
            motor_rpm=out_rpm * GEAR_RATIO,
            tau_cmd_nm=self.last_tau_cmd,
            tau_out_nm=self.last_tau_out,
            phase_current_apk=self.last_i_pk,
            back_emf_v=self.last_bemf_v,
            temp_winding_c=self.temp_winding_c,
            temp_housing_c=self.temp_housing_c,
            thermal_derating=self.last_derating,
            voltage_limited=self.last_vlim,
        )
    )
