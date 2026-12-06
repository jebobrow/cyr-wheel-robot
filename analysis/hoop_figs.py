import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
B, O, A, Y, G, INK, MUT = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "font.family": "DejaVu Sans",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "runs", ""); OUT = os.path.join(HERE, "..", "paper", "fig", "")
def lab(ax, x, y, s, c): ax.text(x, y, s, color=c, fontsize=8.5, va="center")
# ---- 1. pump on / off ----
on, off = np.load(R + "hoop6.npz"), np.load(R + "hoop6_off.npz")
fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True)
for r, c, s in ((on, B, "pump on (15 deg)"), (off, O, "pump off (servo holds 0)")):
    t = r["t"][1:]; ax[0].plot(t, r["qvel"][1:, 5], color=c); 
    lab(ax[0], 15.2, r["qvel"][-1, 5], s, c)
ax[0].set_ylabel("hoop spin rate (rad/s)"); ax[0].set_xlim(0, 15)
t = on["t"][1:]; E = on["E"][1:] - on["E"][1]; W = np.cumsum(on["act"][:, 0] * on["qvel"][:, 6])[1:] * 1e-3
ax[1].plot(t, W, color=O, ls="--"); ax[1].plot(t, E, color=B)
lab(ax[1], 15.2, W[-1] + 0.05, "servo work", O); lab(ax[1], 15.2, E[-1] - 0.05, "energy gain", B)
ax[1].set_ylabel("energy (J), pump on"); ax[1].set_xlabel("time (s)")
fig.savefig(OUT + "pump_on_off.pdf"); plt.close(fig)
# ---- 2. phase sweep ----
s = np.load(R + "hoop_sweep.npz"); ph = np.degrees(s["phases"]); tau = 0.1
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
cols = {5: G, 10: B, 15: O, 20: A}
for w in (5, 10, 15, 20):
    p = s[f"spin{w}"][:, 0] * 1000; pp = np.r_[p, p[0]]; xx = np.r_[ph, 360]
    ax[0].plot(xx, pp, color=cols[w], label=f"{w} rad/s"); k = np.argmax(p)
    ax[0].plot([np.degrees(np.arctan(w * tau))] * 2, [-190, -170], color=cols[w], lw=1.4)
ax[0].axhline(0, color="#999999", lw=0.6); ax[0].set_xlim(0, 360); ax[0].set_xticks(range(0, 361, 90))
ax[0].set_xlabel(r"command phase $\phi_0$ (deg)"); ax[0].set_ylabel("net energy gain (mW)")
ax[0].text(72, -180, r"$\leftarrow$ ticks: $\arctan(\omega\,k_v/k_p)$", fontsize=7.5, color=MUT, va="center")
ax[0].set_ylim(-200, 110); ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.12), fontsize=7.5, frameon=False, handlelength=1.4, title="spin rate", title_fontsize=7.5)
a = s["amps"]; pa = s["amp10"][:, 0] * 1000
ax[1].plot(a, pa, color=B, marker="o", ms=3.5); ax[1].axhline(0, color="#999999", lw=0.6)
ax[1].set_xlabel("amplitude A (deg)"); ax[1].set_ylabel("net gain at 10 rad/s (mW)")
fig.tight_layout(); fig.savefig(OUT + "phase_sweep.pdf"); plt.close(fig)
# ---- 3. PI speed hold ----
r = np.load(R + "hoopPI.npz"); t = r["t"]; w = r["qvel"][:, 5]
e = 10.0 - np.abs(w); I = np.clip(np.cumsum(e) * 1e-3, -10, 10); amp = np.degrees(np.clip(0.1 * e + 0.05 * I, 0, np.radians(15)))
fig, ax = plt.subplots(2, 1, figsize=(6.2, 3.6), sharex=True)
ax[0].plot(t, w, color=B); ax[0].axhline(10, color=G, lw=0.8, ls=":"); ax[0].set_ylabel("spin rate (rad/s)"); ax[0].set_ylim(9, 10.6)
ax[1].plot(t, amp, color=O); ax[1].set_ylabel("pump amplitude (deg)"); ax[1].set_xlabel("time (s)"); ax[1].set_xlim(0, 30)
fig.savefig(OUT + "pi_speed.pdf"); plt.close(fig)
# ---- 4. circles ----
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1, 1.3]})
for f, c, s_ in (("cr3_w10.0", B, "10 rad/s"), ("cr3_w12.0", A, "12 rad/s"), ("circle3", O, "15 rad/s")):
    r = np.load(R + f + ".npz"); x, y = r["qpos"][:, 0], r["qpos"][:, 1]
    ax[0].plot(x, y, color=c, lw=0.9)
    t = r["t"]; ax[1].plot(t, np.degrees(r["qpos"][:, 8]), color=c, lw=1.2); lab(ax[1], 61, np.degrees(r["qpos"][-1, 8]), s_, c)
ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("J2 angle (deg)"); ax[1].set_xlim(0, 60)
fig.tight_layout(); fig.savefig(OUT + "circles.pdf"); plt.close(fig)
print("ok")
