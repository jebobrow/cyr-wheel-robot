"""Pump phase / amplitude sweep on the Hoop_motion6 model: mean pumping power at a held speed band."""
import sys, numpy as np, mujoco
src = open(sys.argv[1]).read()
g = {"__name__": "x"}; exec(src.split("reset()\nclear_log()")[0], g)
m, d = g["model"], g["data"]; DT = m.opt.timestep
m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
def run(amp_deg, phase, spin, T=2.0):
    g["SPIN"] = spin; g["V_FWD"] = spin * g["WHEEL_R"]
    mujoco.mj_resetData(m, d)
    d.qpos[2] = g["WHEEL_R"] + g["RIM_R"]; d.qpos[3] = np.cos(-np.pi/4); d.qpos[4] = np.sin(-np.pi/4)
    d.qvel[0] = spin * g["WHEEL_R"]; d.qvel[5] = spin; mujoco.mj_forward(m, d)
    wa = 0.0; W = 0.0; E0 = None; k = 0
    while d.time < T:
        d.ctrl[0] = np.radians(amp_deg) * np.sin(wa + phase); d.ctrl[1] = 0
        mujoco.mj_step(m, d); wa += d.qvel[5] * DT
        if d.time >= 0.5:
            if E0 is None: E0 = d.energy[0] + d.energy[1]; t0 = d.time; W0 = W
            W += d.qfrc_actuator[6] * d.qvel[6] * DT
    E1 = d.energy[0] + d.energy[1]
    return (E1 - E0) / (d.time - t0), (W - W0) / (d.time - t0), d.qvel[5]
out = {}
phases = np.radians(np.arange(0, 360, 15))
for spin in (5.0, 10.0, 15.0, 20.0):
    rows = [run(15.0, p, spin) for p in phases]
    out[f"spin{int(spin)}"] = np.array(rows)
    best = phases[np.argmax([r[0] for r in rows])]
    print(f"spin {spin:4.1f}: best phase {np.degrees(best):5.0f} deg, max dE/dt {max(r[0] for r in rows)*1000:6.1f} mW, at 1.0 rad {run(15.0,1.0,spin)[0]*1000:6.1f} mW, off {run(0.0,1.0,spin)[0]*1000:6.1f} mW")
amps = np.arange(0, 31, 2.5)
out["amps"] = amps; out["amp10"] = np.array([run(a, 1.0, 10.0) for a in amps])
out["phases"] = phases
np.savez(sys.argv[2], **out)
print("amp sweep @10 rad/s, phase 1.0:", [round(r[0]*1000,1) for r in out["amp10"]])
