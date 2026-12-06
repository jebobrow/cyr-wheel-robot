#!/usr/bin/env python3
"""
MuJoCo Cyr Wheel — Sinusoidal Pump + Speed Regulator + Power Diagnostic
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
SERVO_TORQUE = 0.176*10  # 10 times real

I_ax = HOOP_MASS * WHEEL_R**2
I_tr = 0.5 * I_ax

# Pump
J1_AMP_MAX_RAD = np.radians(15.0)
PHASE          = 1.0

# Speed regulation (PI)
OMEGA_TARGET = 10.0
KP_SPEED     = 0.1
KI_SPEED     = 0.05
INT_MAX      = 10.0

# Servo PD
KP = 10.0;  KV = 0.5

SPIN     = 10.0
V_FWD    = SPIN * WHEEL_R
SIM_TIME = 30.0
DT       = 0.001
FALL_Z   = 0.02
SLOW     = 2

# qvel layout: [vx,vy,vz, wx,wy,wz, J1dot, J2dot]
#               0  1  2   3  4  5    6      7
J1_QVEL_IDX = 6


# =============================================
# HELPERS
# =============================================
def pump_cmd(wheel_angle, amp):
   """Sinusoidal pump: J1 = amp * sin(wheel_angle + phase)"""
   return amp * np.sin(wheel_angle + PHASE)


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
 <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
 <default>
   <geom condim="4" friction="0.8 0.00001 0.00001" solref="0.001 1"/>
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
</mujoco>"""

with open("cyr_wheel.xml", "w", encoding="utf-8") as f:
   f.write(XML)

model = mujoco.MjModel.from_xml_string(XML)
data  = mujoco.MjData(model)


# =============================================
# STATE
# =============================================
wheel_angle     = 0.0
j1_energy_accum = 0.0
int_value       = 0.0

log = dict(t=[], omega=[], amp_deg=[], j1_power_mW=[], j1_energy_mJ=[],
          wheel_mod_deg=[], z=[])

def reset():
   global wheel_angle, j1_energy_accum, int_value
   mujoco.mj_resetData(model, data)
   data.qpos[2] = WHEEL_R + RIM_R
   data.qpos[3] = np.cos(-np.pi / 4)
   data.qpos[4] = np.sin(-np.pi / 4)
   data.qvel[0] = V_FWD
   data.qvel[5] = SPIN
   wheel_angle     = 0.0
   j1_energy_accum = 0.0
   int_value       = 0.0
   mujoco.mj_forward(model, data)

def clear_log():
   for v in log.values():
       v.clear()


# =============================================
# RUN
# =============================================
total = HOOP_MASS + BRACKET_MASS + ARM_MASS + RIDER_MASS
print(f"Cyr wheel: R={WHEEL_R*100:.1f}cm, {total*1e3:.0f}g, {N_CAPS} capsules")
print(f"  Pump: max +/-{np.degrees(J1_AMP_MAX_RAD):.1f} deg, phase={PHASE:.2f} rad")
print(f"  Speed PI: target={OMEGA_TARGET} rad/s, Kp={KP_SPEED}, Ki={KI_SPEED}")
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

       # -- PI speed regulator -> amplitude --
       error = OMEGA_TARGET - omega
       int_value = np.clip(int_value + error * DT, -INT_MAX, INT_MAX)
       amp = np.clip(KP_SPEED * error + KI_SPEED * int_value,
                     0.0, J1_AMP_MAX_RAD)

       # -- Sinusoidal pump command --
       j1_cmd = pump_cmd(wheel_angle, amp)
       data.ctrl[0] = j1_cmd
       data.ctrl[1] = 0.0

       # -- Step --
       mujoco.mj_step(model, data)
       wheel_angle += data.qvel[5] * DT
       pos = data.qpos[0:3]

       # -- J1 power: generalized force * qdot (every step) --
       j1_torque = data.qfrc_actuator[J1_QVEL_IDX]
       j1_qdot   = data.qvel[J1_QVEL_IDX]
       j1_power  = j1_torque * j1_qdot
       j1_energy_accum += j1_power * DT

       # -- Log every 10 steps --
       if int(data.time * 1000 + 0.5) % 10 == 0:
           log['t'].append(data.time)
           log['omega'].append(omega)
           log['amp_deg'].append(np.degrees(amp))
           log['j1_power_mW'].append(j1_power * 1000)
           log['j1_energy_mJ'].append(j1_energy_accum * 1000)
           log['wheel_mod_deg'].append(np.degrees(wheel_angle % (2*np.pi)))
           log['z'].append(pos[2])

       # -- Reset --
       if pos[2] < FALL_Z or data.time >= SIM_TIME:
           loop += 1
           tag = 'fell' if pos[2] < FALL_Z else 'done'
           print(f"  Loop {loop}: {tag} at {data.time:.1f}s  "
                 f"omega={omega:.2f}  amp={np.degrees(amp):.1f} deg  "
                 f"J1 energy={j1_energy_accum*1000:.1f} mJ")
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
if len(log['t']) < 20:
   print("  Not enough data to plot.")
   exit()

t          = np.array(log['t'])
j1_power   = np.array(log['j1_power_mW'])
j1_energy  = np.array(log['j1_energy_mJ'])
wheel_mod  = np.array(log['wheel_mod_deg'])
omega      = np.array(log['omega'])
amp_deg    = np.array(log['amp_deg'])
z          = np.array(log['z'])
ok         = z > FALL_Z

if not ok.any():
   print("  Fell immediately.")
   exit()

ZOOM = 5.0
zm = ok & (t <= ZOOM)

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
fig.suptitle(f"Speed-Regulated Pump — target={OMEGA_TARGET} rad/s, "
            f"max amp={np.degrees(J1_AMP_MAX_RAD):.0f} deg, "
            f"phase={PHASE:.2f} rad",
            fontsize=14, fontweight='bold')

# --- Panel 1: Omega + amplitude ---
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

# --- Panel 2: Zoomed power + wheel angle ---
ax2 = axes[1]
ax2r = ax2.twinx()

l3, = ax2.plot(t[zm], j1_power[zm], 'b-', lw=1.2,
              label='J1 power (mW)', alpha=0.9)
ax2.axhline(y=0, color='grey', ls='-', lw=0.5, alpha=0.5)
ax2.fill_between(t[zm], j1_power[zm], 0,
                where=j1_power[zm] > 0, color='green', alpha=0.15)
ax2.fill_between(t[zm], j1_power[zm], 0,
                where=j1_power[zm] < 0, color='red', alpha=0.15)
ax2.set_ylabel("J1 power (mW)")
ax2.set_xlabel("Time (s)")
ax2.set_title(f"Zoomed (0 - {ZOOM}s): green = energy IN, red = energy OUT")

l4, = ax2r.plot(t[zm], wheel_mod[zm], 'k--', lw=0.8,
               label='wheel angle mod 360 (deg)', alpha=0.6)
ax2r.set_ylabel("Wheel angle mod 360 (deg)")
ax2r.set_ylim(0, 360)

ax2.legend(handles=[l3, l4], loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3)

# --- Panel 3: Cumulative energy ---
ax3 = axes[2]

ax3.plot(t[ok], j1_energy[ok], 'b-', lw=1.5, alpha=0.9)
ax3.set_ylabel("Cumulative J1 energy (mJ)")
ax3.set_xlabel("Time (s)")
mean_pwr = j1_energy[ok][-1] / t[ok][-1]
ax3.set_title(f"Cumulative energy from J1 — mean power: {mean_pwr:.2f} mW")
ax3.axhline(y=0, color='grey', ls='--', lw=1, alpha=0.3)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pump_power.png", dpi=150, bbox_inches='tight')
print(f"  Plot saved -> pump_power.png")

print(f"\n  True mean J1 power: {mean_pwr:.3f} mW")
print(f"  Total J1 energy:    {j1_energy[ok][-1]:.2f} mJ")
print(f"  Omega: start={omega[ok][0]:.2f}, end={omega[ok][-1]:.2f}")
print(f"  Final amplitude:    {amp_deg[ok][-1]:.2f} deg")

plt.show()