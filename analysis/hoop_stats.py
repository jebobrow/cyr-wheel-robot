import sys, numpy as np, mujoco
sys.path.insert(0, '.')
src = open(sys.argv[1]).read()
g = {"__name__": "x"}; exec(src.split("reset()\nclear_log()")[0], g)
m, d = g["model"], g["data"]
r = np.load(sys.argv[2])
T, QP, QV, ACT, E = r["t"], r["qpos"], r["qvel"], r["act"], r["E"]
dt = m.opt.timestep
P = ACT[:, 0] * QV[:, 6]
W = np.cumsum(P) * dt
hoop = m.body("hoop").id
sub = slice(0, len(T), 5)
ahead, lean = [], []
for k in range(0, len(T), 5):
    d.qpos[:] = QP[k]; d.qvel[:] = QV[k]; mujoco.mj_forward(m, d)
    Rh = d.xmat[hoop].reshape(3, 3); c = d.xpos[hoop]
    a = Rh[:, 2]                      # wheel axis
    # contact point: lowest point of the rim circle
    down = np.array([0, 0, -1.0]); u = down - (down @ a) * a; u /= np.linalg.norm(u)
    cp = c + g["WHEEL_R"] * u
    f = np.cross(a, [0, 0, 1.0]); f /= np.linalg.norm(f)
    if f[:2] @ d.qvel[:2] < 0: f = -f
    cm = d.subtree_com[hoop]
    ahead.append((cm - cp) @ f)
    lean.append(np.degrees(np.arcsin(abs(a[2]))))
ahead = np.array(ahead); lean = np.array(lean)
om = QV[:, 5]
print(f"t_end {T[-1]:.2f}  omega {om[0]:.2f} -> {om[-1]:.2f} rad/s  v_end {np.linalg.norm(QV[-1,:2]):.3f} m/s")
print(f"E {E[0]:.4f} -> {E[-1]:.4f} J (dE {E[-1]-E[0]:+.4f});  servo work J1 {W[-1]:+.4f} J;  mean P {W[-1]/T[-1]*1000:.1f} mW")
print(f"peak |tau| J1 {np.abs(ACT[:,0]).max():.3f}  J2 {np.abs(ACT[:,1]).max():.3f} N m;  rms J1 {np.sqrt((ACT[:,0]**2).mean()):.3f};  95pct {np.percentile(np.abs(ACT[:,0]),95):.3f}")
print(f"peak |J1 rate| {np.degrees(np.abs(QV[:,6]).max()):.0f} deg/s;  J1 angle range {np.degrees(QP[:,7].min()):.1f} .. {np.degrees(QP[:,7].max()):.1f}")
print(f"CM ahead of contact: mean {ahead.mean()*1000:.2f} mm (first 3 s {ahead[:600].mean()*1000:.2f}, last 3 s {ahead[-600:].mean()*1000:.2f})")
print(f"lean (axis above horizontal): mean {lean.mean():.2f}, max {lean.max():.2f} deg")
print(f"travel: start {QP[0,:2]}, end {QP[-1,:2]}")
