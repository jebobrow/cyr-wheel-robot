# Cyr Wheel Robot

A 19 cm hoop that keeps itself rolling by swinging a small mass inside it, the way a
performer keeps a Cyr wheel going, and steers by tilting that mass sideways. This repository
has the MuJoCo simulation, the controllers, the MATLAB models, the first hardware test code,
and a paper that explains how it all works.

![Simulated hoop pumping itself along](media/hoop_pump.gif)

**Video:** [Self-pumping hoop robot on YouTube](https://youtu.be/xdCvwkgjL0A) (40 s, with a slow-motion
section showing how the pumping works)  
**Paper:** [paper/hoop_paper.pdf](paper/hoop_paper.pdf), *Pumping a Rolling Hoop: Modeling, Control and
Simulation of a Small Cyr-Wheel Robot* (draft, December 2026)

## What the paper covers

- A planar Lagrangian model of the hoop with a two-joint swinging rider.
- Why pumping works: the swinging mass shifts the centre of mass ahead of the contact point, so
  gravity does work on the roll. A closed-form average power law, checked against MuJoCo, shows
  that the best pump phase equals the servo's own lag, `atan(omega*kv/kp)`.
- Three controllers: a sinusoidal pump, a PI speed loop on pump amplitude, and a steering law for
  the second joint (feedforward plus gain-scheduled PID on path curvature).
- A steady-turn balance law (centrifugal plus gyroscopic moments) for the sideways mass offset,
  which matches the simulation to within 4%.
- The MuJoCo model and its contact settings, plus a sensitivity study of those settings.
- Proposed hardware (about $110 in parts), limitations, and next steps.

## Main results (simulation)

| What | Result |
|---|---|
| Best pump phase at 5, 10, 15, 20 rad/s | predicted 27°, 45°, 56°, 63°; MuJoCo 30°, 45°, 60°, 60° (15° grid) |
| Pump power, 15° swing at the best phase | formula within -21% to +10% of MuJoCo (66 to 133 mW) |
| Rolling loss at 10 rad/s | about 25 mW |
| PI speed loop | holds 10.00 ± 0.15 rad/s using 26.6 mW of pump power, which matches the rolling loss |
| Steering on a 2 m circle | steady turns of 2.0 to 3.4 m radius at 10 to 15 rad/s (the feedforward under-turns; see the paper) |
| Turn balance law vs. MuJoCo | within 4% of the simulated sideways mass offset |

Everything here is simulation; the robot has not been built yet.

## Collaborate

I would like to work with engineers who want to help design this machine, and the others on my
[faculty page](https://jebobrow.eng.uci.edu/#shop), as open-source robots. Collaborators would be full
co-authors on the papers and designs, and since the designs are open, anyone is free to build the
robots or sell kits. If you have a strong background in dynamics and control and this interests you,
email me at [jebobrow@uci.edu](mailto:jebobrow@uci.edu). You can be anywhere in the world.

## Repository layout

```
sim/        MuJoCo scripts (open an interactive viewer, then plot power and energy)
  Hoop_motion6.py        sinusoidal pump at a fixed amplitude and phase
  Hoop_motionPI.py       pump plus PI speed regulation
  circleRegulation3.py   pump, speed loop and J2 steering to drive a circle
analysis/   scripts that re-create every number, table and figure in the paper
  run_all.py             runs everything (about 15 minutes on a laptop)
  headless.py            runs a viewer script without a window and saves the trajectory
matlab/     symbolic and numeric MATLAB models (planar pump model, full 3-D Lagrangian)
hardware/   first hardware tests: ExpressLRS/CRSF receiver parser (MicroPython) and a
            XIAO RP2040 board check (PlatformIO)
paper/      the paper (LaTeX source, PDF and figures)
media/      GIF for this page
```

## Running the simulations

You need Python 3.10 or newer with MuJoCo 3.x, NumPy and Matplotlib.

```
pip install -r requirements.txt
cd sim
python Hoop_motion6.py
```

Each script writes the model to `cyr_wheel.xml`, opens MuJoCo's viewer, and plots power and
energy when you close the window. The parameters are at the top of each script.

To re-create the paper's numbers and figures without opening any windows:

```
python analysis/run_all.py
```

This writes the runs to `runs/` and redraws `paper/fig/*.pdf`. On a machine without a display,
set `MUJOCO_GL=egl` first.

## Building the paper

```
cd paper
latexmk -pdf hoop_paper.tex
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The paper, figures and
media are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

J. E. Bobrow and Claude (Anthropic), *Pumping a Rolling Hoop: Modeling, Control and Simulation of a Small Cyr-Wheel
Robot*, draft, University of California, Irvine, December 2026.
