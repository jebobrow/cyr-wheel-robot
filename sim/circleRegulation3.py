#!/usr/bin/env python3
"""
MuJoCo Cyr Wheel — Quat tracking + gain-scheduled PID radius control
"""

import numpy as np
import time as pytime
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

# =============================================
# PARAMETERS
# =============================================
WHEEL_R      = 0.095
RIM_R        = 0.006
N_CAPS       = 200
HOOP_MASS    = 0.200

BRACKET_LEN  = 0.03
BRACKET_R    = 0.004
BRACKET_MASS = 0.015

ARM_LEN      = 0.08
ARM_R        = 0.004
ARM_MASS     = 0.005
RIDER_MASS   = 0.100
SERVO_TORQUE = 0.176 * 10

I_ax = HOOP_MASS * WHEEL_R**2
I_tr = 0.5 * I_ax

# Pump
J1_AMP_MAX_RAD = np.radians(15.0)
PHASE          = 1.0

# Speed regulation (PI)
OMEGA_TARGET = 15.0
KP_SPEED     = 0.1
KI_SPEED     = 0.05
INT_MAX      = 10.0

# J2 PID control (updated every half-revolution)
R_TARGET        = 2.0
J2_NOMINAL      = np.radians(10.0)     # fallback if feedforward fails
J2_KP_REV       = 0.0001
J2_KI_REV       = 0.0002
J2_KD_REV       = 0.00
J2_INT_MAX      = 15.0
J2_MAX_RAD      = np.radians(25.0)
J2_MIN_RAD      = np.radians(-25.0)      # was 2° — now allows full retraction

# Half-revolution updates for faster response at low speed
REV_FRACTION    = np.pi                 # was 2*pi (full revolution)

# Gain scheduling
OMEGA_REF = 10.0

# Feedforward: κ ∝ sin(J2) / ω²  →  sin(J2) = κ_target * ω² * C
# Calibrated from ω=10 run: J2≈8° gave κ≈0.5
# C = sin(8°) / (0.5 * 100) = 0.00279
J2_C = 0.00279

# Servo PD
KP = 10.0;  KV = 0.5

# Initial conditions match target speed
SPIN     = OMEGA_TARGET
V_FWD    = SPIN * WHEEL_R
SIM_TIME = 60.0
DT       = 0.001
FALL_Z   = 0.02
SLOW     = 6

J1_QVEL_IDX = 6

# IMU mode: "hoop" = direct hoop quaternion, "rider" = simulate rider-mounted IMU
IMU_MODE = "rider"


# =============================================
# QUATERNION HELPERS
# =============================================
def quat_mul(a, b):
    """Hamilton product of two quaternions [w,x,y,z]."""
    return np.array([
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
    ])

def quat_inv(q):
    """Inverse of unit quaternion [w,x,y,z]."""
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_from_axis_angle(axis, angle):
    """Quaternion [w,x,y,z] for rotation by angle around axis."""
    ha = angle / 2.0
    s = np.sin(ha)
    return np.array([np.cos(ha), axis[0]*s, axis[1]*s, axis[2]*s])

def quat_to_rot(q):
    """Quaternion [w,x,y,z] -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)    ],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)    ],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
    ])

def spin_phase_from_quat(q):
    """Extract wheel spin phase from body quaternion via gravity projection.
    Returns angle in (-pi, pi]."""
    R = quat_to_rot(q)
    g_body = R.T @ np.array([0.0, 0.0, -1.0])
    return np.arctan2(g_body[0], g_body[1])


# =============================================
# OTHER HELPERS
# =============================================
def pump_cmd(wheel_angle, amp):
    """Sinusoidal pump: J1 = amp * sin(wheel_angle + phase)."""
    return amp * np.sin(wheel_angle + PHASE)

def feedforward_j2(omega, curv_target):
    """Speed-dependent nominal J2 from the plant model κ ∝ sin(J2)/ω²."""
    sin_val = curv_target * omega**2 * J2_C
    sin_val = np.clip(sin_val, 0.0, 0.95)
    return np.arcsin(sin_val)

def snapshot_log(log):
    """Return a deep copy of the current log."""
    return {k: list(v) for k, v in log.items()}


# =============================================
# BUILD XML
# =============================================
def make_capsule(i):
    da = 2 * np.pi / N_CAPS
    a = (i + 0.5) * da
    cx, cy = WHEEL_R * np.cos(a), WHEEL_R * np.sin(a)
    half = WHEEL_R * np.sin(da / 2)
    qw = np.cos(np.pi / 4)
    qx = np.sin(np.pi / 4) * (-np.cos(a))
    qy = np.sin(np.pi / 4) * (-np.sin(a))
    return (f'      <geom type="capsule" size="{RIM_R} {half:.6f}" '
            f'pos="{cx:.6f} {cy:.6f} 0" '
            f'quat="{qw:.6f} {qx:.6f} {qy:.6f} 0" '
            f'material="hoop_mat"/>')

caps = "\n".join(make_capsule(i) for i in range(N_CAPS))
CAP_ALONG_X = "0.707107 0 0.707107 0"

XML = f"""<mujoco model="cyr_wheel">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"
          noslip_iterations="5"/>
  <default>
    <geom condim="4" friction="1.0 0.05 0.0"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <visual>
    <headlight diffuse="0.8 0.8 0.8" ambient="0.4 0.4 0.4"
               specular="0.3 0.3 0.3"/>
    <rgba haze="0.7 0.75 0.85 1"/>
    <map znear="0.001" zfar="50" shadowclip="1"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" width="512" height="512"
             rgb1="0.85 0.88 0.85" rgb2="0.75 0.78 0.75"/>
    <material name="gnd" texture="grid" texrepeat="10 10"
              texuniform="true" reflectance="0.15"/>
    <material name="hoop_mat" rgba="0.15 0.15 0.18 1"
              specular="0.8" shininess="0.6" reflectance="0.3"/>
    <material name="bracket_mat" rgba="0.6 0.6 0.55 1"
              specular="0.5" shininess="0.3"/>
    <material name="arm_mat" rgba="0.3 0.5 0.8 1"
              specular="0.6" shininess="0.4"/>
    <material name="rider_mat" rgba="0.9 0.25 0.15 1"
              specular="0.5" shininess="0.3" emission="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1" diffuse="0.9 0.9 0.95"
           specular="0.5 0.5 0.5" castshadow="true"/>
    <light pos="2 -2 3" dir="-0.3 0.3 -1" diffuse="0.4 0.35 0.3"
           specular="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="50 50 0.01" material="gnd"/>
    <body name="hoop" pos="0 0 {WHEEL_R + RIM_R:.6f}">
      <freejoint name="root"/>
      <inertial mass="{HOOP_MASS}" pos="0 0 0"
                diaginertia="{I_tr:.8f} {I_tr:.8f} {I_ax:.8f}"/>
{caps}
      <body name="bracket" pos="{WHEEL_R:.6f} 0 0">
        <joint name="J1" type="hinge" axis="0 0 1"
               limited="true" range="-30 30" damping="0.002"/>
        <geom type="capsule" size="{BRACKET_R} {BRACKET_LEN/2:.6f}"
              pos="{-BRACKET_LEN/2:.6f} 0 0" quat="{CAP_ALONG_X}"
              material="bracket_mat" mass="{BRACKET_MASS}"
              contype="0" conaffinity="0"/>
        <body name="arm_rider" pos="{-BRACKET_LEN:.6f} 0 0">
          <joint name="J2" type="hinge" axis="0 1 0"
                 limited="true" range="-30 30" damping="0.002"/>
          <geom type="capsule" size="{ARM_R} {ARM_LEN/2:.6f}"
                pos="{-ARM_LEN/2:.6f} 0 0" quat="{CAP_ALONG_X}"
                material="arm_mat" mass="{ARM_MASS}"
                contype="0" conaffinity="0"/>
          <geom type="sphere" size="0.012"
                pos="{-ARM_LEN:.6f} 0 0"
                material="rider_mat" mass="{RIDER_MASS}"
                contype="0" conaffinity="0"/>
          <site name="imu_site" pos="{-ARM_LEN:.6f} 0 0" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="J1_servo" joint="J1" kp="{KP}" kv="{KV}"
              ctrlrange="-0.52 0.52"
              forcerange="-{SERVO_TORQUE} {SERVO_TORQUE}"/>
    <position name="J2_servo" joint="J2" kp="{KP}" kv="{KV}"
              ctrlrange="-0.52 0.52"
              forcerange="-{SERVO_TORQUE} {SERVO_TORQUE}"/>
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu_site"/>
  </sensor>
</mujoco>"""

with open("cyr_wheel.xml", "w", encoding="utf-8") as f:
    f.write(XML)

model = mujoco.MjModel.from_xml_string(XML)
data  = mujoco.MjData(model)

# Look up body / joint IDs for the IMU path
rider_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_rider")
j1_jnt_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "J1")
j2_jnt_id     = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "J2")
j1_qpos_adr   = model.jnt_qposadr[j1_jnt_id]
j2_qpos_adr   = model.jnt_qposadr[j2_jnt_id]
imu_sensor_adr = model.sensor_adr[
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")]


# =============================================
# IMU READOUT
# =============================================
def get_hoop_quat_direct():
    """Ground truth: read the hoop's quaternion straight from qpos."""
    return data.qpos[3:7].copy()

def get_hoop_quat_from_rider_imu():
    """Simulate rider-mounted IMU: read rider orientation, undo J1 & J2.
    Kinematic chain:  q_rider = q_hoop * q_J1(z) * q_J2(y)
    Therefore:        q_hoop  = q_rider * inv(q_J2) * inv(q_J1)
    """
    q_rider = data.sensordata[imu_sensor_adr:imu_sensor_adr + 4].copy()
    j1_angle = data.qpos[j1_qpos_adr]
    j2_angle = data.qpos[j2_qpos_adr]
    q_j1 = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), j1_angle)
    q_j2 = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), j2_angle)
    q_hoop = quat_mul(quat_mul(q_rider, quat_inv(q_j2)), quat_inv(q_j1))
    return q_hoop / np.linalg.norm(q_hoop)

def get_hoop_quat():
    """Dispatch based on IMU_MODE."""
    if IMU_MODE == "rider":
        return get_hoop_quat_from_rider_imu()
    else:
        return get_hoop_quat_direct()


# =============================================
# STATE
# =============================================
wheel_angle       = 0.0
prev_spin_phase   = 0.0
j1_energy_accum   = 0.0
j1_energy_comp    = 0.0
int_speed         = 0.0
j2_setpoint       = J2_NOMINAL
j2_curv_int       = 0.0
curv_prev         = 1.0 / R_TARGET
heading_prev      = 0.0
rev_heading_sum   = 0.0
rev_dist_sum      = 0.0
rev_start_angle   = 0.0
curv_avg          = 0.0
rev_count         = 0
best_log          = None
j2_nom_dyn        = J2_NOMINAL

log = dict(t=[], omega=[], amp_deg=[], j2_cmd_deg=[],
           j1_power_mW=[], j1_energy_mJ=[],
           wheel_mod_deg=[], z=[], x=[], y=[],
           radius_est=[], curv_est=[], j2_nom_deg=[])


def reset():
    global wheel_angle, prev_spin_phase
    global j1_energy_accum, j1_energy_comp, int_speed
    global j2_setpoint, j2_curv_int, curv_prev, heading_prev
    global rev_heading_sum, rev_dist_sum, rev_start_angle
    global curv_avg, rev_count, j2_nom_dyn

    mujoco.mj_resetData(model, data)
    data.qpos[2] = WHEEL_R + RIM_R
    data.qpos[3] = np.cos(-np.pi / 4)
    data.qpos[4] = np.sin(-np.pi / 4)
    data.qvel[0] = V_FWD
    data.qvel[5] = SPIN
    mujoco.mj_forward(model, data)

    # Initialise quaternion-based spin tracking
    prev_spin_phase = spin_phase_from_quat(get_hoop_quat())
    wheel_angle     = 0.0

    j1_energy_accum = 0.0
    j1_energy_comp  = 0.0
    int_speed       = 0.0
    j2_nom_dyn      = feedforward_j2(OMEGA_TARGET, 1.0 / R_TARGET)
    j2_setpoint     = j2_nom_dyn
    j2_curv_int     = 0.0
    curv_prev       = 1.0 / R_TARGET
    heading_prev    = np.arctan2(0.0, V_FWD)
    rev_heading_sum = 0.0
    rev_dist_sum    = 0.0
    rev_start_angle = 0.0
    curv_avg        = 0.0
    rev_count       = 0

def clear_log():
    for v in log.values():
        v.clear()


# =============================================
# RUN
# =============================================
total = HOOP_MASS + BRACKET_MASS + ARM_MASS + RIDER_MASS
curv_target = 1.0 / R_TARGET

print(f"Cyr wheel: R={WHEEL_R*100:.1f}cm, {total*1e3:.0f}g, {N_CAPS} capsules")
print(f"  IMU mode: {IMU_MODE}")
print(f"  Pump: max +/-{np.degrees(J1_AMP_MAX_RAD):.1f} deg, phase={PHASE:.2f} rad")
print(f"  Speed PI: target={OMEGA_TARGET} rad/s, Kp={KP_SPEED}, Ki={KI_SPEED}")
print(f"  J2 PID: Kp={J2_KP_REV:.2f}, Ki={J2_KI_REV:.3f}, "
      f"Kd={J2_KD_REV:.2f}, target R={R_TARGET:.1f} m")
print(f"  Gain scheduling: ref \u03c9={OMEGA_REF} rad/s")
print(f"  Feedforward: J2_C={J2_C:.5f}, "
      f"nominal @ \u03c9={OMEGA_TARGET}: {np.degrees(feedforward_j2(OMEGA_TARGET, curv_target)):.1f}\u00b0")
print(f"  J2 limits: [{np.degrees(J2_MIN_RAD):.0f}\u00b0, {np.degrees(J2_MAX_RAD):.0f}\u00b0], "
      f"INT_MAX={J2_INT_MAX}")
print(f"  Update interval: {np.degrees(REV_FRACTION):.0f}\u00b0 of wheel rotation")
print(f"  Initial: SPIN={SPIN:.1f} rad/s, V_FWD={V_FWD:.3f} m/s")
print(f"Close window or Ctrl+C to quit.\n")

reset()
clear_log()
loop = 0

with mujoco.viewer.launch_passive(model, data,
                                   show_left_ui=False,
                                   show_right_ui=False) as viewer:
    viewer.cam.distance  = 0.8
    viewer.cam.elevation = -15.0
    viewer.cam.azimuth   = 90.0
    viewer.cam.lookat[:] = [0, 0, WHEEL_R]

    t0 = pytime.time()

    while viewer.is_running():
        omega = abs(data.qvel[5])

        # -- PI speed regulator -> pump amplitude --
        error_spd = OMEGA_TARGET - omega
        int_speed = np.clip(int_speed + error_spd * DT, -INT_MAX, INT_MAX)
        amp = np.clip(KP_SPEED * error_spd + KI_SPEED * int_speed,
                      0.0, J1_AMP_MAX_RAD)

        # -- J1: sinusoidal pump --
        j1_cmd = pump_cmd(wheel_angle, amp)
        data.ctrl[0] = j1_cmd

        # -- Update feedforward nominal continuously --
        omega_smooth = max(omega, 1.0)
        j2_nom_dyn = feedforward_j2(omega_smooth, curv_target)

        # -- Accumulate heading change and distance --
        vx, vy = data.qvel[0], data.qvel[1]
        speed_xy = np.sqrt(vx**2 + vy**2)
        heading = np.arctan2(vy, vx)

        dh = heading - heading_prev
        if dh >  np.pi: dh -= 2 * np.pi
        if dh < -np.pi: dh += 2 * np.pi
        heading_prev = heading

        rev_heading_sum += dh
        rev_dist_sum    += speed_xy * DT

        # -- Half-revolution J2 PID update --
        if wheel_angle - rev_start_angle >= REV_FRACTION:
            if rev_dist_sum > 0.005:
                curv_avg = rev_heading_sum / rev_dist_sum

                # Error: positive = need more curvature = increase lean
                error = curv_target - curv_avg

                # Integral (with anti-windup)
                j2_curv_int = np.clip(j2_curv_int + error,
                                      -J2_INT_MAX, J2_INT_MAX)

                # Derivative-on-measurement
                d_curv = curv_avg - curv_prev
                curv_prev = curv_avg

                # Gain scheduling: scale PID output by (ω/ω_ref)²
                gain_scale = np.clip((omega_smooth / OMEGA_REF) ** 2,
                                     0.1, 10.0)

                # PID output with gain scheduling + feedforward nominal
                pid_correction = (J2_KP_REV * error
                                + J2_KI_REV * j2_curv_int
                                - J2_KD_REV * d_curv) * gain_scale

                j2_setpoint = np.clip(
                    j2_nom_dyn + pid_correction,
                    J2_MIN_RAD, J2_MAX_RAD)

                rev_count += 1

                if abs(curv_avg) > 1e-4:
                    r_rev = min(1.0 / abs(curv_avg), 20.0)
                else:
                    r_rev = 20.0
                print(f"  rev {rev_count:3d}  t={data.time:5.1f}s  "
                      f"\u03ba={curv_avg:+.3f}  R={r_rev:.1f}m  "
                      f"J2={np.degrees(j2_setpoint):+.1f}\u00b0  "
                      f"nom={np.degrees(j2_nom_dyn):.1f}\u00b0  "
                      f"gs={gain_scale:.2f}  "
                      f"err={error:+.3f}")

            rev_start_angle = wheel_angle
            rev_heading_sum = 0.0
            rev_dist_sum    = 0.0

        data.ctrl[1] = j2_setpoint

        # -- Radius estimate for logging --
        if abs(curv_avg) > 1e-4:
            radius_est = min(1.0 / abs(curv_avg), 20.0)
        else:
            radius_est = 20.0

        # -- Step physics --
        mujoco.mj_step(model, data)

        # -- Quaternion-based spin angle --
        phase = spin_phase_from_quat(get_hoop_quat())
        dp = phase - prev_spin_phase
        if dp >  np.pi: dp -= 2 * np.pi
        if dp < -np.pi: dp += 2 * np.pi
        wheel_angle += dp
        prev_spin_phase = phase

        pos = data.qpos[0:3]

        # -- J1 power with Kahan summation --
        j1_torque = data.qfrc_actuator[J1_QVEL_IDX]
        j1_qdot   = data.qvel[J1_QVEL_IDX]
        j1_power  = j1_torque * j1_qdot
        y_kahan   = j1_power * DT - j1_energy_comp
        t_kahan   = j1_energy_accum + y_kahan
        j1_energy_comp  = (t_kahan - j1_energy_accum) - y_kahan
        j1_energy_accum = t_kahan

        # -- Log every 10 steps --
        if int(data.time * 1000 + 0.5) % 10 == 0:
            log['t'].append(data.time)
            log['omega'].append(omega)
            log['amp_deg'].append(np.degrees(amp))
            log['j2_cmd_deg'].append(np.degrees(j2_setpoint))
            log['j1_power_mW'].append(j1_power * 1000)
            log['j1_energy_mJ'].append(j1_energy_accum * 1000)
            log['wheel_mod_deg'].append(np.degrees(wheel_angle % (2 * np.pi)))
            log['z'].append(pos[2])
            log['x'].append(pos[0])
            log['y'].append(pos[1])
            log['radius_est'].append(radius_est)
            log['curv_est'].append(curv_avg)
            log['j2_nom_deg'].append(np.degrees(j2_nom_dyn))

        # -- Reset on fall or timeout --
        if pos[2] < FALL_Z or data.time >= SIM_TIME:
            loop += 1
            tag = 'fell' if pos[2] < FALL_Z else 'done'
            print(f"\n  Loop {loop}: {tag} at {data.time:.1f}s  "
                  f"omega={omega:.2f}  J2={np.degrees(j2_setpoint):.1f} deg  "
                  f"nom={np.degrees(j2_nom_dyn):.1f} deg  "
                  f"R_est={radius_est:.2f} m  revs={rev_count}\n")

            best_log = snapshot_log(log)

            reset()
            clear_log()
            t0 = pytime.time()

        # -- Camera + pacing --
        viewer.cam.lookat[0] = pos[0]
        viewer.cam.lookat[1] = pos[1]
        ahead = data.time / SLOW - (pytime.time() - t0)
        if ahead > 0:
            pytime.sleep(ahead)
        viewer.sync()

print("Viewer closed.\n")


# =============================================
# DIAGNOSTIC PLOT
# =============================================

plot_log = log
if best_log and len(best_log['t']) > len(log['t']):
    plot_log = best_log
    print("  (Using last complete run for plots)")

if len(plot_log['t']) < 20:
    print("  Not enough data to plot.")
    exit()

t          = np.array(plot_log['t'])
j1_power   = np.array(plot_log['j1_power_mW'])
j1_energy  = np.array(plot_log['j1_energy_mJ'])
wheel_mod  = np.array(plot_log['wheel_mod_deg'])
omega      = np.array(plot_log['omega'])
amp_deg    = np.array(plot_log['amp_deg'])
j2_cmd     = np.array(plot_log['j2_cmd_deg'])
j2_nom     = np.array(plot_log['j2_nom_deg'])
radius_est = np.array(plot_log['radius_est'])
curv_est   = np.array(plot_log['curv_est'])
x          = np.array(plot_log['x'])
y          = np.array(plot_log['y'])
z          = np.array(plot_log['z'])
ok         = z > FALL_Z

if not ok.any():
    print("  Fell immediately.")
    exit()

fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=False)
fig.suptitle(f"Gain-Scheduled PID — \u03c9_target={OMEGA_TARGET} rad/s, "
             f"R_target={R_TARGET:.1f} m, "
             f"\u03c9_ref={OMEGA_REF}  IMU={IMU_MODE}  "
             f"update={np.degrees(REV_FRACTION):.0f}\u00b0",
             fontsize=13, fontweight='bold')

# --- Panel 1: Omega + pump amplitude ---
ax1 = axes[0]
ax1r = ax1.twinx()
l1, = ax1.plot(t[ok], omega[ok], 'g-', lw=1.5,
               label='omega (rad/s)', alpha=0.9)
ax1.axhline(y=OMEGA_TARGET, color='g', ls=':', lw=1.5, alpha=0.6)
ax1.set_ylabel("omega (rad/s)")
ax1.set_xlabel("Time (s)")
ax1.set_title("Wheel speed + PI-regulated pump amplitude")
l2, = ax1r.plot(t[ok], amp_deg[ok], 'r-', lw=1.2,
                label='pump amplitude (deg)', alpha=0.8)
ax1r.set_ylabel("Pump amplitude (deg)")
ax1.legend(handles=[l1, l2], loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)

# --- Panel 2: J2 cmd + feedforward nominal + estimated radius ---
ax2 = axes[1]
ax2r = ax2.twinx()
l3, = ax2.plot(t[ok], j2_cmd[ok], 'm-', lw=1.5,
               label='J2 cmd (deg)', alpha=0.9)
l3b, = ax2.plot(t[ok], j2_nom[ok], 'm--', lw=1, alpha=0.4,
                label='J2 feedfwd nom (deg)')
ax2.set_ylabel("J2 (deg)")
ax2.set_xlabel("Time (s)")
ax2.set_title("J2 lean (gain-scheduled PID + feedforward) + turning radius")
l4, = ax2r.plot(t[ok], radius_est[ok], 'c-', lw=1.2,
                label='radius est (m)', alpha=0.8)
ax2r.axhline(y=R_TARGET, color='c', ls=':', lw=1.5, alpha=0.6)
ax2r.set_ylabel("Estimated radius (m)")
ax2r.set_ylim(0, min(R_TARGET * 4, 20.0))
ax2.legend(handles=[l3, l3b, l4], loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3)

# --- Panel 3: Cumulative energy ---
ax3 = axes[2]
ax3.plot(t[ok], j1_energy[ok], 'b-', lw=1.5, alpha=0.9)
ax3.set_ylabel("Cumulative J1 energy (mJ)")
ax3.set_xlabel("Time (s)")
mean_pwr = j1_energy[ok][-1] / t[ok][-1]
ax3.set_title(f"Cumulative energy from J1 \u2014 mean power: {mean_pwr:.2f} mW")
ax3.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.3)
ax3.grid(True, alpha=0.3)

# --- Panel 4: X-Y trajectory ---
ax4 = axes[3]
ax4.plot(x[ok], y[ok], 'b-', lw=1.0, alpha=0.7)
ax4.plot(x[ok][0], y[ok][0], 'go', ms=8, label='start')
ax4.plot(x[ok][-1], y[ok][-1], 'rs', ms=8, label='end')

mid = len(x[ok]) // 2
cx_mid, cy_mid = x[ok][mid], y[ok][mid]
theta_circ = np.linspace(0, 2*np.pi, 200)
ax4.plot(cx_mid + R_TARGET * np.cos(theta_circ),
         cy_mid + R_TARGET * np.sin(theta_circ),
         'c--', lw=1, alpha=0.4, label=f'R={R_TARGET}m ref circle')

ax4.set_xlabel("X (m)")
ax4.set_ylabel("Y (m)")
ax4.set_title("Wheel center trajectory (X-Y)")
ax4.set_aspect('equal')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pump_power.png", dpi=150, bbox_inches='tight')
print(f"  Plot saved -> pump_power.png")

print(f"\n  True mean J1 power: {mean_pwr:.3f} mW")
print(f"  Total J1 energy:    {j1_energy[ok][-1]:.2f} mJ")
print(f"  Omega: start={omega[ok][0]:.2f}, end={omega[ok][-1]:.2f}")
print(f"  Radius: mean={radius_est[ok].mean():.2f} m, "
      f"final={radius_est[ok][-1]:.2f} m")
print(f"  J2 cmd: final={j2_cmd[ok][-1]:.2f} deg, "
      f"feedfwd nom: {j2_nom[ok][-1]:.2f} deg, revolutions={rev_count}")

plt.show()