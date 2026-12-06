"""Split the sideways CM offset in a steady turn into the hoop's own lean and the rider/arm part.
usage: python turn_split.py SCRIPT.py RUN.npz  (averages from t = 30 s)"""
import sys, numpy as np, mujoco
src = open(sys.argv[1]).read(); g = {"__name__": "x"}; exec(src.split("reset()\nclear_log()")[0], g)
m, d = g["model"], g["data"]; r = np.load(sys.argv[2]); T, QP, QV = r["t"], r["qpos"], r["qvel"]
hoop = m.body("hoop").id; i0 = np.searchsorted(T, 30.0); out = []
for k in range(i0, len(T), 5):
    d.qpos[:] = QP[k]; d.qvel[:] = QV[k]; mujoco.mj_forward(m, d)
    Rh = d.xmat[hoop].reshape(3, 3); c = d.xpos[hoop]; a = Rh[:, 2]
    down = np.array([0, 0, -1.0]); u = down - (down @ a) * a; u /= np.linalg.norm(u)
    cp = c + (g["WHEEL_R"] + g["RIM_R"]) * u; cp[2] = 0
    v = d.qvel[:2]; f = np.r_[v / np.linalg.norm(v), 0]; lat = np.cross([0, 0, 1.0], f)
    G = d.subtree_com[hoop]
    out.append(((G - cp) @ lat, (c - cp) @ lat, np.degrees(np.arcsin((c - cp) @ lat / np.linalg.norm(c - cp)))))
o = np.array(out) * [1000, 1000, 1]
print(f"y_G {o[:,0].mean():.2f} mm; hoop centre offset {o[:,1].mean():.2f} mm (lean {o[:,2].mean():+.2f} deg toward turn centre); rider/arm part {o[:,0].mean()-0.2/0.32*o[:,1].mean():.2f} mm of y_G")
