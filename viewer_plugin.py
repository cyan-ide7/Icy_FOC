"""Viewer-side Dear ImGui Studio plugin for the RobStride 06 / OpenQDD-V1
9:1 Helical Planetary Actuator Digital Twin.
"""

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
  """Interactive MIT-mode impedance controller, cutaway inspector, and telemetry panel."""

  # Geometry / cutaway state
  cutaway: bool = True
  explode: float = 0.0
  payload_kg: float = 1.5
  arm_length_m: float = 0.30

  # Live MIT control state
  q_des_deg: float = 0.0
  dq_des_rads: float = 0.0
  kp: float = 40.0
  kd: float = 2.5
  tau_ff: float = 4.4
  auto_gravity_comp: bool = True
  sine_wave: bool = True
  v_bus: float = 48.0

  telemetry: user_messages.ActuatorTelemetry = user_messages.ActuatorTelemetry()
  window_open: bool = True

  @messages.handler
  def on_telemetry(self, snap: user_messages.ActuatorTelemetry) -> None:
    self.telemetry = snap

  def _send_geometry(self) -> None:
    self.viewer.send_to_sim(
        user_messages.GeometryConfig(
            cutaway=self.cutaway,
            explode=self.explode,
            payload_kg=self.payload_kg,
            arm_length_m=self.arm_length_m,
        )
    )

  def _send_control(self) -> None:
    self.viewer.send_to_sim(
        user_messages.ControlConfig(
            q_des_deg=self.q_des_deg,
            dq_des_rads=self.dq_des_rads,
            kp=self.kp,
            kd=self.kd,
            tau_ff=self.tau_ff,
            auto_gravity_comp=self.auto_gravity_comp,
            sine_wave=self.sine_wave,
            v_bus=self.v_bus,
        )
    )

  def _apply_preset(self, kp: float, kd: float, tau_ff: float, grav: bool, sine: bool) -> None:
    self.kp = kp
    self.kd = kd
    self.tau_ff = tau_ff
    self.auto_gravity_comp = grav
    self.sine_wave = sine
    self._send_control()

  def build_mit_controls_gui(self) -> None:
    imgui.TextUnformatted('MIT Impedance Presets')
    if imgui.Button('Soft Spring'):
      self._apply_preset(15.0, 1.0, 0.0, True, False)
    imgui.SameLine()
    if imgui.Button('Stiff Servo'):
      self._apply_preset(80.0, 3.5, 0.0, True, False)
    imgui.SameLine()
    if imgui.Button('Pure Torque'):
      self._apply_preset(0.0, 0.0, 0.0, False, False)
    imgui.SameLine()
    if imgui.Button('Sine Track'):
      self._apply_preset(45.0, 2.5, 0.0, True, True)

    changed = False
    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable('##mit_controls_table', 2, flags):
      imgui.TableSetupColumn('Label', int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn('Control', int(imgui.TableColumnFlags.WidthStretch), 1.0)

      # Target Angle
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Target Angle (deg)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.q_des_deg = imgui.SliderFloat('##q_des', self.q_des_deg, -90.0, 90.0)
      changed |= c

      # Kp
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Kp (N·m/rad)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.kp = imgui.SliderFloat('##kp', self.kp, 0.0, 120.0)
      changed |= c

      # Kd
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Kd (N·m·s/rad)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.kd = imgui.SliderFloat('##kd', self.kd, 0.0, 8.0)
      changed |= c

      # Feedforward Torque
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Feedforward τ (N·m)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.tau_ff = imgui.SliderFloat('##tau_ff', self.tau_ff, -20.0, 20.0)
      changed |= c

      # Bus Voltage
      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Bus Voltage (V)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.v_bus = imgui.SliderFloat('##v_bus', self.v_bus, 15.0, 60.0)
      changed |= c

      imgui.EndTable()

    c_grav, self.auto_gravity_comp = imgui.Checkbox(
        'Auto Gravity Comp', self.auto_gravity_comp
    )
    imgui.SameLine()
    c_sine, self.sine_wave = imgui.Checkbox('Sine Wave (±45°)', self.sine_wave)
    if changed or c_grav or c_sine:
      self._send_control()

    if imgui.Button('Kick Arm (-22 N·m)'):
      self.viewer.send_to_sim(user_messages.KickArmEvent(torque_nm=-22.0, duration_s=0.12))
    imgui.SetItemTooltip('Applies a brief -22 N·m impact pulse\nto test 9:1 backdrivability and recovery.')
    imgui.SameLine()
    if imgui.Button('Reset Sim & Temp'):
      self.viewer.send_to_sim(messages.ResetEvent())

  def build_mechanical_gui(self) -> None:
    imgui.TextUnformatted('Mechanical & CAD View (9:1 Helical)')
    geo_changed = False
    c_cut, self.cutaway = imgui.Checkbox('Cutaway Housing (See 8T/28T/64T Gears)', self.cutaway)
    geo_changed |= c_cut

    flags = int(imgui.TableFlags.SizingStretchProp) | int(imgui.TableFlags.NoPadOuterX)
    if imgui.BeginTable('##mech_table', 2, flags):
      imgui.TableSetupColumn('Label', int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn('Control', int(imgui.TableColumnFlags.WidthStretch), 1.0)

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Explode View')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.explode = imgui.SliderFloat('##explode', self.explode, 0.0, 1.0)
      geo_changed |= c

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted('Tip Payload (kg)')
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c, self.payload_kg = imgui.SliderFloat('##payload', self.payload_kg, 0.1, 3.0)
      geo_changed |= c

      imgui.EndTable()

    if geo_changed:
      self._send_geometry()

  def build_telemetry_gui(self) -> None:
    t = self.telemetry
    imgui.TextUnformatted('Live Electro-Thermal Telemetry')
    flags = int(imgui.TableFlags.BordersInnerH) | int(imgui.TableFlags.SizingStretchSame)
    if imgui.BeginTable('##telemetry_table', 2, flags):
      rows = [
          ('Angle q / Target', f'{t.q_deg:+6.1f}° / {t.q_des_deg:+5.1f}°'),
          ('Output / Motor RPM', f'{t.output_rpm:+6.1f} / {t.motor_rpm:+7.0f} rpm'),
          ('Output Torque', f'{t.tau_out_nm:+6.2f} N·m (max 36)'),
          ('Phase Current (pk)', f'{t.phase_current_apk:5.1f} Apk (max 57)'),
          ('Back-EMF / Bus', f'{t.back_emf_v:4.1f} V / {self.v_bus:4.1f} V'),
          ('Stator / Housing', f'{t.temp_winding_c:5.1f}°C / {t.temp_housing_c:4.1f}°C'),
      ]
      for label, val in rows:
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(label)
        imgui.TableNextColumn()
        imgui.TextUnformatted(val)
      imgui.EndTable()

    status = 'NORMAL'
    if t.thermal_derating:
      status = 'THERMAL DERATING (>105°C)'
    elif t.voltage_limited:
      status = 'BACK-EMF VOLTAGE LIMITED'
    imgui.TextUnformatted(f'Status: {status}')

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        'RobStride 06 / OpenQDD Twin###RS06ControlPanel', self.window_open
    )
    try:
      if not expanded:
        return
      self.build_mit_controls_gui()
      imgui.Separator()
      self.build_mechanical_gui()
      imgui.Separator()
      self.build_telemetry_gui()
      imgui.Separator()
      if imgui.Button('Bake to scene.xml'):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip('Writes the current MjSpec to scene.xml in the workspace.')
    finally:
      imgui.End()
