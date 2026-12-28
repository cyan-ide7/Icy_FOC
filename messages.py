"""Shared Studio messages between sim_plugin.py and viewer_plugin.py
for the RobStride 06 / OpenQDD-V1 9:1 Planetary Actuator Digital Twin.
"""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class GeometryConfig(messages.Snapshot):
  """UI -> sim: structural/visual scene settings (rebuilds MjSpec)."""

  cutaway: bool = True         # Semi-transparent housing to see planetary gears
  explode: float = 0.0         # Axial explode factor 0.0 .. 1.0
  payload_kg: float = 1.5      # Tip mass on the 0.30 m test arm (kg)
  arm_length_m: float = 0.30   # Output test arm length (m)


@dataclasses.dataclass(frozen=True)
class ControlConfig(messages.Snapshot):
  """UI -> sim: live MIT-mode impedance controller parameters (no rebuild)."""

  q_des_deg: float = 0.0       # Target joint angle (degrees)
  dq_des_rads: float = 0.0     # Target angular velocity (rad/s)
  kp: float = 40.0             # Virtual spring stiffness (N·m/rad)
  kd: float = 2.5              # Virtual damping (N·m·s/rad)
  tau_ff: float = 4.4          # Feedforward torque (N·m)
  auto_gravity_comp: bool = True
  sine_wave: bool = True       # Optional sinusoidal trajectory tracking
  v_bus: float = 48.0          # DC bus voltage (15 - 60 V)


@dataclasses.dataclass(frozen=True)
class KickArmEvent(messages.Event):
  """UI -> sim: apply a brief external disturbance torque to test backdrivability."""

  torque_nm: float = -22.0
  duration_s: float = 0.12


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: bake current MjSpec into scene.xml."""


@dataclasses.dataclass(frozen=True)
class ActuatorTelemetry(messages.Snapshot):
  """sim -> UI: live electromechanical and thermal state of the actuator."""

  sim_time: float = 0.0
  q_deg: float = 0.0
  q_des_deg: float = 0.0
  output_rpm: float = 0.0
  motor_rpm: float = 0.0
  tau_cmd_nm: float = 0.0
  tau_out_nm: float = 0.0
  phase_current_apk: float = 0.0
  back_emf_v: float = 0.0
  temp_winding_c: float = 25.0
  temp_housing_c: float = 25.0
  thermal_derating: bool = False
  voltage_limited: bool = False
