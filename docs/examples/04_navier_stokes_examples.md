# Examples: Steady & Transient Incompressible Navier–Stokes

AWKT includes five laminar incompressible Navier–Stokes examples under [`examples/`](../examples):

1. [`lid_driven_cavity.py`](../../examples/lid_driven_cavity.py) — steady 2D lid-driven cavity (`Re = 100`)
2. [`backward_facing_step.py`](../../examples/backward_facing_step.py) — steady 2D 1:2 backward-facing step (`Re = 100`)
3. [`cylinder_flow_steady.py`](../../examples/cylinder_flow_steady.py) — steady 2D eccentric cylinder in a long channel (`Re_D = 20`)
4. [`cylinder_flow_transient.py`](../../examples/cylinder_flow_transient.py) — transient 2D Von Kármán vortex street (`Re_D = 100`)
5. [`pump_6blades_steady_mrf.py`](../../examples/pump_6blades_steady_mrf.py) — steady 2D 6-blade centrifugal pump (Multiple Reference Frames)

The first four use `IncompressibleNavierStokesForm("v", "p", ...)` and the pump combines `MRFNavierStokesForm` (`rotor_zone`) with `IncompressibleNavierStokesForm` (`stator_zone`), all using SUPG/PSPG/LSIC stabilization ([*Tezduyar, Mittal, Ray, & Shih, 1992*](../references.md#tezduyar-mittal-ray-and-shih-1992); [*Brooks & Hughes, 1982*](../references.md#brooks-and-hughes-1982)) and exporting `.vtu` / `.pvd` files for ParaView.

![Incompressible Navier–Stokes benchmark geometries schematic](../../assets/navier_stokes_benchmarks_schematic.svg)

---

## Laminar / Low-Reynolds Regime Scope

All five Navier–Stokes examples below operate intentionally in the **low-Reynolds, purely laminar regime** (`Re ≈ 20` to `Re ≈ 132`):

- Every example solves the constant-viscosity incompressible Navier–Stokes equations directly (`2 μ ε(v)`) with **no turbulence model** (no RANS, LES, or eddy-viscosity closure).
- Flow speeds and viscosities are chosen so unsteady wake shedding (`Re_D = 100` behind the cylinder) and impeller pumping (`Re_tip ≈ 132` in the 6-blade pump) remain laminar and well-resolved by the mesh and stabilization without turbulence modeling.

---

## 1. Lid-Driven Cavity (`lid_driven_cavity.py`)

**Background**: The 2D square lid-driven cavity is the standard verification benchmark for incompressible flow solvers, testing pressure–velocity coupling, viscous recirculation, and corner vortex capture against the high-resolution reference profiles of [*Ghia, Ghia, & Shin, 1982*](../references.md#ghia-ghia-and-shin-1982).

- **Domain**: `[0, 1] x [0, 1]` m (`32 x 32` `quad4` mesh).
- **Fluid**: `rho = 1.0 kg/m³`, `mu = 0.01 Pa·s` (`Re = 100`).
- **Boundary conditions**: moving top lid `v = (1, 0)` m/s, stationary no-slip walls on `left`, `right`, `bottom`, and `pressure_penalty=1e-8` to fix the pressure gauge symmetrically.

```bash
python examples/lid_driven_cavity.py
```

Converges in 5 Newton iterations and reports minimum centerline velocity `u_x(0.5, y) ≈ -0.2104 m/s` ([*Ghia, Ghia, & Shin, 1982*](../references.md#ghia-ghia-and-shin-1982) benchmark: `-0.2109`), writing `examples/results/lid_driven_cavity/lid_driven_cavity.vtu`.

---

## 2. Backward-Facing Step (`backward_facing_step.py`)

**Background**: Sudden channel expansion induces boundary-layer separation at the step corner and a primary recirculation bubble downstream whose reattachment length `x_r / s` grows nearly linearly with Reynolds number in the laminar regime—making it a classic test of convective transport and outflow boundary handling.

- **Domain**: L-shaped 1:2 expansion channel (`[0, 2] x [0.5, 1.0]` m inlet section expanding to `[2, 12] x [0, 1.0]` m, structured `quad4` mesh).
- **Fluid**: `rho = 1.0 kg/m³`, `mu = 0.01 Pa·s` with parabolic inlet (`U_mean = 1.0 m/s`, `U_max = 1.5 m/s`, `D_h = 1.0 m` → `Re = 100`).
- **Boundary conditions**: parabolic inflow on `inlet`, no-slip on `walls` and `floor`, and `p = 0` Pa on `outlet`.

```bash
python examples/backward_facing_step.py
```

Converges in 6 Newton iterations, estimates the downstream recirculation reattachment length (~`1.35 m`, ~`2.7` step heights), and writes `examples/results/backward_facing_step/backward_facing_step.vtu`.

---

## 3. Steady Eccentric Cylinder Channel (`cylinder_flow_steady.py`)

**Background**: Flow past a circular cylinder offset slightly from the channel centerline ([*Schäfer & Turek, 1996*](../references.md#schäfer-and-turek-1996)) tests unstructured triangular meshing (`gmsh`), curved no-slip boundary resolution, and steady attached wake separation at `Re_D = 20` (well below the Hopf shedding threshold).

- **Domain**: `[0, 2.2] x [0, 0.41]` m channel inspired by the [*Schäfer & Turek, 1996*](../references.md#schäfer-and-turek-1996) cylinder benchmark, with a circular cylinder (`D = 0.1` m) centered off-axis at `(0.30, 0.19)` m (centerline is `0.205` m), leaving a long `19D` downstream wake region. Meshed via the `gmsh` Python API (`2682` nodes, `5176` `tri3` elements) and loaded with `read_gmsh`.
- **Fluid**: `rho = 1.0 kg/m³`, `mu = 1e-3 Pa·s` with parabolic inlet `U_max = 0.3 m/s` (`U_mean = 0.2 m/s` → `Re_D = 20`).

```bash
python examples/cylinder_flow_steady.py
```

Converges in 5 Newton iterations to the steady attached asymmetric wake and writes `examples/results/cylinder_steady/cylinder_steady.vtu`.

---

## 4. Transient Von Kármán Vortex Street (`cylinder_flow_transient.py`)

- **Domain & Fluid**: Same eccentric cylinder channel (`2142` nodes, `4118` `tri3` elements) with `rho = 1.0 kg/m³`, `mu = 1e-3 Pa·s`, and smoothly ramped parabolic inflow reaching `U_max = 1.5 m/s` (`U_mean = 1.0 m/s` → `Re_D = 100`).
- **Time integration**: `TransientSolver` with Backward Euler (`theta=1.0`, `dt=0.015` s up to `t_end=4.0` s) and `SciPyBackend("splu")`, using transient SUPG/PSPG stabilization and the fluid velocity mass matrix.

```bash
python examples/cylinder_flow_transient.py
```

Monitors vertical wake velocity `v_y` at `(0.65, 0.20)` m (oscillating between `-0.0931` and `0.1059` m/s as periodic vortex shedding develops) and writes `67` `.vtu` snapshots alongside `examples/results/cylinder_transient/cylinder_transient.pvd` for ParaView animation.

---

## 5. Steady 6-Blade Centrifugal Pump (`pump_6blades_steady_mrf.py`)

**Background**: Turbomachinery impellers rotate inside stationary volute casings; rather than remeshing or sliding the grid at every time step, the frozen-rotor Multiple Reference Frame (MRF) method solves a steady-state problem by adding Coriolis and relative-convection terms inside the rotating disk while preserving continuous absolute velocity and pressure across the conformal rotor–stator interface.

- **Domain**: Conformal 2-zone `gmsh` triangle mesh (`3609` nodes) around 6 straight radial impeller blades (`r ∈ [0.045, 0.115]` m) inside a rotating `rotor_zone` disk (`r <= 0.13` m) coupled across matching interface nodes to a static `stator_zone` volute casing (`R = 0.18` m) and tangential discharge nozzle (`x <= 0.32` m).
- **Fluid & Physics**: `rho = 1.0 kg/m³`, `mu = 0.005 Pa·s`. `MRFNavierStokesForm` solves steady rotating-frame momentum in continuous absolute `(v, p)` on `rotor_zone` at `omega = 25.0 rad/s` (`Re_tip ≈ 132`), while `IncompressibleNavierStokesForm` solves stationary flow on `stator_zone`.
- **Boundary conditions**: Radial suction inflow (`u_r = 0.15 m/s`) at `inlet` (`r = 0.03` m), rigid blade speed `v = omega × r` via `rotor_wf.frame_velocity` on `blades`, no-slip `v = (0, 0)` on `casing`, and `p = 0` Pa on `outlet`.

```bash
PYTHONPATH=.:src .venv/bin/python examples/pump_6blades_steady_mrf.py
```

Converges in 5 Newton iterations (`||R|| = 8.890e-15`), producing a positive pressure rise (`Inlet mean p = -2.7284 Pa`, `Pump head dP = 2.7284 Pa`, `Max speed |v| = 2.8767 m/s`), and exports `velocity`, `pressure`, and `speed` to `examples/results/pump_6blades_steady_mrf/pump_6blades_steady_mrf.vtu`.

---

| [← Previous: 03 — Heated 2D Pipe & CoolProp Boiling](./03_heated_pipe_convection_and_boiling.md) | [↑ Examples Index](./README.md) | [Next: 05 — Linear Stability Analysis →](./05_linear_stability_examples.md) |
| --- | --- | --- |
