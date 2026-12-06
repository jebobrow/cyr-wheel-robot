import sys, numpy as np, mujoco
src = open(sys.argv[1]).read()
g = {"__name__": "x"}; exec(src.split("reset()\nclear_log()")[0], g)
m, d = g["model"], g["data"]
r = np.load(sys.argv[2]); T, QP, QV = r["t"], r["qpos"], r["qvel"]
hoop = m.body("hoop").id
i0 = np.searchsorted(T, float(sys.argv[3]))
rows = []
for k in range(i0, len(T), 5):
    d.qpos[:] = QP[k]; d.qvel[:] = QV[k]; mujoco.mj_forward(m, d)
    Rh = d.xmat[hoop].reshape(3, 3); c = d.xpos[hoop]; a = Rh[:, 2]
    down = np.array([0, 0, -1.0]); u = down - (down @ a) * a; u /= np.linalg.norm(u)
    cp = c + (g["WHEEL_R"] + g["RIM_R"]) * u; cp[2] = 0
    v = d.qvel[:2].copy(); sp = np.linalg.norm(v); f = np.r_[v / sp, 0]
    lat = np.cross([0, 0, 1.0], f)       # left of travel
    G = d.subtree_com[hoop]
    yG = (G - cp) @ lat; hG = G[2]
    lean = np.degrees(np.arcsin(np.clip(a @ lat, -1, 1)))  # hoop axis tilt toward left (+) = plane leans ...
    rows.append((sp, yG, hG, lean, d.qvel[5], np.degrees(QP[k, 8])))
rows = np.array(rows)
# yaw rate from heading of velocity
hd = np.unwrap(np.arctan2(QV[i0:, 1], QV[i0:, 0])); Om = (hd[-1] - hd[0]) / (T[-1] - T[i0])
sp = rows[:, 0].mean(); rp = sp / Om
Ia = 0.0018 + 0.1 * 0.015**2 + 0.015 * 0.08**2 + 0.005 * 0.025**2
M = 0.32; rho = g["WHEEL_R"] + g["RIM_R"]
pred = sp**2 / (9.81 * rp) * (rows[:, 2].mean() + Ia / (M * rho))
print(f"v {sp:.3f} m/s, yaw rate {Om:.3f} rad/s, path radius {rp:.2f} m, spin {rows[:,4].mean():.2f}")
print(f"CM lateral offset from contact (left +): mean {rows[:,1].mean()*1000:.2f} mm;  CM height {rows[:,2].mean()*1000:.1f} mm")
print(f"hoop-axis tilt toward left: mean {rows[:,3].mean():.2f} deg;  J2 mean {rows[:,5].mean():.2f} deg")
print(f"steady-turn prediction  y_G = v^2/(g rp) (h + Ia/(M rho)) = {pred*1000:.2f} mm  (centrifugal part {sp**2/(9.81*rp)*rows[:,2].mean()*1000:.2f}, gyroscopic part {sp**2/(9.81*rp)*Ia/(M*rho)*1000:.2f})")
