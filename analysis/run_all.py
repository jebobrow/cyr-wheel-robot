"""Re-create every run, table and figure in the paper (about 15 minutes on a laptop).

    python analysis/run_all.py          (from the repository folder)

Writes runs/*.npz and runs/hoop_contact.json, prints the numbers used in the paper's tables, and
redraws paper/fig/*.pdf.  The viewer scripts in sim/ are run without a window by analysis/headless.py.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SIM, RUNS = os.path.join(ROOT, "sim"), os.path.join(ROOT, "runs")
VAR = os.path.join(RUNS, "variants"); os.makedirs(VAR, exist_ok=True)
py = sys.executable

def variant(src, name, subs):
    s = open(os.path.join(SIM, src)).read()
    for a, b in subs:
        assert a in s, a
        s = s.replace(a, b)
    path = os.path.join(VAR, name); open(path, "w").write(s); return path

def run(*args):
    print(">", " ".join(os.path.basename(a) for a in args), flush=True)
    subprocess.run([py, *args], check=True, cwd=RUNS)

H = os.path.join(HERE, "headless.py")
run(H, os.path.join(SIM, "Hoop_motion6.py"), os.path.join(RUNS, "hoop6.npz"), "15")
run(H, variant("Hoop_motion6.py", "Hoop_motion6_off.py", [("J1_AMP_RAD = np.radians(15.0)", "J1_AMP_RAD = np.radians(0.0)")]),
    os.path.join(RUNS, "hoop6_off.npz"), "15")
run(H, os.path.join(SIM, "Hoop_motionPI.py"), os.path.join(RUNS, "hoopPI.npz"), "30")
run(H, os.path.join(SIM, "circleRegulation3.py"), os.path.join(RUNS, "circle3.npz"), "60")
for w in ("10.0", "12.0"):
    run(H, variant("circleRegulation3.py", f"cr3_w{w}.py", [("OMEGA_TARGET = 15.0", f"OMEGA_TARGET = {w}")]),
        os.path.join(RUNS, f"cr3_w{w}.npz"), "60")
run(H, variant("circleRegulation3.py", "cr3_strong_integral.py",
               [("J2_KI_REV       = 0.0002", "J2_KI_REV       = 0.005"), ("J2_INT_MAX      = 15.0", "J2_INT_MAX      = 1000")]),
    os.path.join(RUNS, "cr3_strong_integral.npz"), "60")
run(os.path.join(HERE, "hoop_sweep.py"), os.path.join(SIM, "Hoop_motion6.py"), os.path.join(RUNS, "hoop_sweep.npz"))
run(os.path.join(HERE, "hoop_contact.py"), os.path.join(SIM, "Hoop_motion6.py"), os.path.join(RUNS, "hoop_contact.json"))
for name, script in (("hoop6", "Hoop_motion6.py"), ("hoopPI", "Hoop_motionPI.py")):
    run(os.path.join(HERE, "hoop_stats.py"), os.path.join(SIM, script), os.path.join(RUNS, name + ".npz"))
for name, script in (("cr3_w10.0", "cr3_w10.0.py"), ("cr3_w12.0", "cr3_w12.0.py"), ("circle3", None), ("cr3_strong_integral", "cr3_strong_integral.py")):
    path = os.path.join(VAR, script) if script else os.path.join(SIM, "circleRegulation3.py")
    run(os.path.join(HERE, "turn_check.py"), path, os.path.join(RUNS, name + ".npz"), "30")
    run(os.path.join(HERE, "turn_split.py"), path, os.path.join(RUNS, name + ".npz"))
run(os.path.join(HERE, "hoop_figs.py"))
