"""Contact-model sensitivity for the hoop: loss with the pump off, and net pumping with the pump on (15 deg, phase 1.0), at 10 rad/s."""
import sys, numpy as np, mujoco
base = open(sys.argv[1]).read().split("reset()\nclear_log()")[0]
def build(subs):
    s = base
    for a, b in subs:
        assert a in s, a
        s = s.replace(a, b)
    g = {"__name__": "x"}; exec(s, g); return g
def run(g, amp_deg, spin=10.0, T=3.0, phase=1.0):
    m, d = g["model"], g["data"]; DT = m.opt.timestep
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    mujoco.mj_resetData(m, d)
    d.qpos[2] = g["WHEEL_R"] + g["RIM_R"]; d.qpos[3] = np.cos(-np.pi/4); d.qpos[4] = np.sin(-np.pi/4)
    d.qvel[0] = spin * g["WHEEL_R"]; d.qvel[5] = spin; mujoco.mj_forward(m, d)
    wa = 0.0; E0 = None; slip = []
    while d.time < T:
        d.ctrl[0] = np.radians(amp_deg) * np.sin(wa + phase); d.ctrl[1] = 0
        mujoco.mj_step(m, d); wa += d.qvel[5] * DT
        if d.time >= 0.5 and E0 is None: E0 = d.energy[0] + d.energy[1]; t0 = d.time
        if d.time >= 0.5: slip.append(abs(np.linalg.norm(d.qvel[:2]) - abs(d.qvel[5]) * (g["WHEEL_R"] + g["RIM_R"])))
    return ((d.energy[0] + d.energy[1]) - E0) / (d.time - t0), np.mean(slip)
cases = [
 ("baseline (200 capsules, solref 0.002 1, friction 1.0/0.05, noslip 3, dt 1 ms)", []),
 ("100 capsules", [("N_CAPS       = 200", "N_CAPS       = 100")]),
 ("400 capsules", [("N_CAPS       = 200", "N_CAPS       = 400")]),
 ("solref time constant 0.005 s", [('solref="0.002 1"', 'solref="0.005 1"')]),
 ("solref time constant 0.02 s", [('solref="0.002 1"', 'solref="0.02 1"')]),
 ("solref damping ratio 0.5", [('solref="0.002 1"', 'solref="0.002 0.5"')]),
 ("sliding friction 0.5", [('friction="1.0 0.05 0.0"', 'friction="0.5 0.05 0.0"')]),
 ("torsional friction 0", [('friction="1.0 0.05 0.0"', 'friction="1.0 0.0 0.0"')]),
 ("rolling friction 0.001 (condim 6)", [('condim="4" friction="1.0 0.05 0.0"', 'condim="6" friction="1.0 0.05 0.001"')]),
 ("no noslip iterations", [('noslip_iterations="3"', 'noslip_iterations="0"')]),
 ("time step 0.5 ms", [('timestep="0.001"', 'timestep="0.0005"'), ("DT       = 0.001", "DT       = 0.0005")]),
 ("servo kv 0.5 (as in the PI and circle scripts)", [("KP = 10.0;  KV = 1", "KP = 10.0;  KV = 0.5")]),
]
rows = []
for name, subs in cases:
    g = build(subs)
    off, s0 = run(g, 0.0); on, s1 = run(g, 15.0)
    rows.append((name, off*1000, on*1000, s1*1000))
    print(f"{name:70s} off {off*1000:7.1f} mW  on {on*1000:7.1f} mW  mean slip {s1*1000:.2f} mm/s")
import json; json.dump(rows, open(sys.argv[2], "w"), indent=1)
