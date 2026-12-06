"""Run one of the viewer scripts headless and record every physics step.
usage: python headless.py SCRIPT.py OUT.npz [MAXT]"""
import os, sys, time, runpy, contextlib
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, mujoco.viewer
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: None
time.sleep = lambda s: None
script, out = sys.argv[1], sys.argv[2]
MAXT = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
REC = {k: [] for k in "t qpos qvel ctrl act E".split()}
_state = {"d": None, "last": -1.0, "stop": False}
_orig_step = mujoco.mj_step
def step(m, d, *a):
    _orig_step(m, d, *a)
    if _state["d"] is None: _state["d"] = d; m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    if d is _state["d"] and not _state["stop"]:
        REC["t"].append(d.time); REC["qpos"].append(d.qpos.copy()); REC["qvel"].append(d.qvel.copy())
        REC["ctrl"].append(d.ctrl.copy()); REC["act"].append(d.actuator_force.copy())
        REC["E"].append(d.energy[0] + d.energy[1])
mujoco.mj_step = step
class V:
    def __init__(s, m, d, **k): s.m, s.d = m, d; s.cam = mujoco.MjvCamera(); s.opt = mujoco.MjvOption(); s.user_scn=None
    def lock(s): return contextlib.nullcontext()
    def is_running(s):
        t = s.d.time
        if t < _state["last"] - 1e-9 or t >= MAXT: _state["stop"] = True
        _state["last"] = t
        return not _state["stop"]
    def sync(s): pass
    def close(s): pass
    def __enter__(s): return s
    def __exit__(s, *a): pass
mujoco.viewer.launch_passive = lambda m, d, **k: V(m, d, **k)
os.chdir(os.path.dirname(os.path.abspath(script)))
try:
    runpy.run_path(os.path.basename(script), run_name="__main__")
except SystemExit:
    pass
n = len(REC["t"])
np.savez_compressed(out, **{k: np.array(v) for k, v in REC.items()})
print("recorded", n, "steps, t_end", REC["t"][-1] if n else None)
