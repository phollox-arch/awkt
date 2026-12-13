# Linear Stability Analysis (LSA) Examples

## Engineering Background

A steady nonlinear Newton solver can converge smoothly onto a mathematically valid laminar Navier–Stokes solution (`R(u_0) = 0`) even far above the Reynolds or Taylor number where that flow becomes physically unstable in nature. Global **Linear Stability Analysis (`EigenSolver.solve_stability`)** ([*Theofilis, 2011*](../references.md#theofilis-2011)) linearizes the discrete Navier–Stokes operator around `u_0` to find the critical onset (`Re_c` or `Ta_c`) where infinitesimal perturbations `u(t) = u_0 + ε φ exp(λ t)` stop decaying and begin to grow:

`(-J(u_0)) φ = λ M φ`

- **`Re(λ_crit) < 0`**: perturbations decay back to the steady branch (linearly stable).
- **`Re(λ_crit) > 0` with `Im(λ_crit) = 0`**: steady **pitchfork bifurcation** leading to a new stationary secondary flow (such as toroidal [*Taylor, 1923*](../references.md#taylor-1923) **Taylor–Couette** vortices).
- **`Re(λ_crit) > 0` with `Im(λ_crit) ≠ 0`**: oscillatory **Hopf bifurcation** leading to periodic vortex shedding (`f = |Im(λ)| / (2π)`).

![Linear stability complex spectrum and 3D Taylor-Couette meridional rolls schematic](../../assets/linear_stability_schematic.svg)

Both examples check upfront for optional **`matplotlib`** (`pip install matplotlib` in your `.venv`) before starting the sweep, without making `matplotlib` a core package dependency of `awkt`. Each results directory also includes a generated **`NOTES.md`** file explaining every output file.

---

## 1. 2D Cylinder Wake Hopf Bifurcation ([`cylinder_stability_hopf.py`](../../examples/cylinder_stability_hopf.py))

Reuses the confined eccentric channel cylinder geometry (`[0, 2.2] x [0, 0.41]` m, cylinder `D = 0.1` m at `(0.30, 0.19)` m, blockage `D/H = 0.244`) from `cylinder_flow_steady.py`:

- **Base flow & sweep**: Advances steady `IncompressibleNavierStokesForm` base states `u_0(Re)` from `Re = 20` up to `Re = 135` by Newton continuation.
- **Spectrum search**: Scans shifts `sigmas = (0.0j, ω_est·j)` via SuperLU shift-invert Arnoldi (`EigenSolver.solve_stability`) to capture both decaying real modes and complex oscillatory wake modes.

```bash
PYTHONPATH=.:src python examples/cylinder_stability_hopf.py
```

Observed output:
```text
Re =  20.0  (base flow converged)
Re =  40.0  (base flow converged)
Re =  60.0  lam_crit = -0.96369 +8.86369j  | f = 1.411 Hz (St = 0.235) [stable]
Re =  80.0  lam_crit = -0.73251 +11.74886j | f = 1.870 Hz (St = 0.234) [stable]
Re = 100.0  lam_crit = -0.39006 +14.57401j | f = 2.320 Hz (St = 0.232) [stable]
Re = 115.0  lam_crit = -0.07580 +16.64689j | f = 2.649 Hz (St = 0.230) [stable]
Re = 125.0  lam_crit = +0.14594 +18.02161j | f = 2.868 Hz (St = 0.229) [UNSTABLE]
Re = 135.0  lam_crit = +0.41067 +19.39358j | f = 3.087 Hz (St = 0.229) [UNSTABLE]
Critical Hopf onset detected near Re_c = 118.42
```

- **Exports**:
  - `examples/results/cylinder_stability_hopf/cylinder_stability_hopf.vtu`: steady `base_velocity`, `base_pressure`, plus real/imaginary parts of the `Re = 125` critical mode (`mode_velocity_re`, `mode_velocity_im`, `mode_pressure_re`, `mode_pressure_im`, `mode_speed_mag`).
  - `examples/results/cylinder_stability_hopf/cylinder_bifurcation.png` (Hopf bifurcation diagram `Re(λ_crit)` vs. `Re_D`) and `NOTES.md`.

---

## 2. 3D Taylor–Couette Toroidal Vortex Onset & Nonlinear Rollout ([`taylor_couette_stability_3d.py`](../../examples/taylor_couette_stability_3d.py))

Models the tall narrow 3D cylindrical annulus gap between a rotating inner wall and a stationary outer wall using `MRFNavierStokesForm` for the linear stability sweep and `TransientSolver` to grow finite-amplitude 3D Taylor vortices:

- **Why 3D & Tall (`H > R_o`) matter**: Taylor vortices are axisymmetric toroidal `(r, z)` rolls stacked axially along the cylinder (`v_z ≠ 0`), so a 3D mesh is required, and keeping height `H = 0.08` m larger than both radii (`R_i = 0.05` m, `R_o = 0.06` m, gap `d = 0.01` m, `H / d = 8.0`) avoids endcap confinement and fits multiple counter-rotating cells.
- **Stage 1 — LSA Bifurcation Sweep (`MRFNavierStokesForm` + `EigenSolver.solve_stability`)**:
  - `MRFNavierStokesForm("v", "p", domains=("fluid",), angular_velocity=[0, 0, ω_z], lsic_scale=0.1)` with `Ta = ω_z² R_i d³ / ν²`.
  - `inner_wall`: tangential speed `v = ω × r` (`wf.frame_velocity`); `outer_wall`: `v = 0`; `caps` (`z = 0, 0.08` m): free-slip symmetry `v_z = 0`.
  - Sweeps `Ta = 1500 → 5500` until real pitchfork eigenvalue `Re(λ_crit)` crosses zero (`Im(λ_crit) = 0`).
- **Stage 2 — Nonlinear Saturated Taylor Vortices (`TransientSolver`)**:
  - Steady Newton on `u_0 + ε φ` attracts back to the unstable laminar branch `u_0` (a root of `R(u) = 0` with `v_z = 0`). To observe the **physical finite-amplitude 3D vortices** themselves, Stage 2 perturbs the supercritical state (`Ta = 5500`) along the unstable mode and integrates `TransientSolver` (`IncompressibleNavierStokesForm`, `dt = 0.2 s` to `t_end = 1.4 s`) until the vortices saturate.

```bash
PYTHONPATH=.:src python examples/taylor_couette_stability_3d.py
```

Observed output (`ρ = 1.0 kg/m³`, `μ = 1e-4 Pa·s`):
```text
Ta =   1500 (Re_i =  86.6, omega = 17.32 rad/s) | lam_crit = -9.5748 +0.0000j [stable]
Ta =   2600 (Re_i = 114.0, omega = 22.80 rad/s) | lam_crit = -5.5363 +0.0000j [stable]
Ta =   3600 (Re_i = 134.2, omega = 26.83 rad/s) | lam_crit = -2.4156 +0.0000j [stable]
Ta =   4600 (Re_i = 151.7, omega = 30.33 rad/s) | lam_crit = +0.5323 +0.0000j [UNSTABLE]
Ta =   5500 (Re_i = 165.8, omega = 33.17 rad/s) | lam_crit = +2.9768 +0.0000j [UNSTABLE]
Critical Taylor onset detected near Ta_c = 4419.4

Growing finite-amplitude 3D Taylor vortices via TransientSolver at Ta = 5500...
Transient snapshot max |v_z| = 0.09492 m/s
Polishing steady nonlinear Taylor-vortex equilibrium via NewtonRaphsonSolver at Ta = 5500...
Steady vortex equilibrium max |v_z| = 0.09576 m/s (||R|| = 2.366e-19 in 3 iters)
```

The purely real growth rate crosses zero near `Ta_c = 4419.4` (above the idealized `1708` infinite narrow-gap limit due to finite gap `η = 0.833`, coarse `nt = 12` polygon faceting, and equal-order `hex8` SUPG/PSPG artificial damping; mixed-order Taylor–Hood elements are on the Roadmap for stabilization-free LSA), transient evolution saturates 3D toroidal rolls, and direct `NewtonRaphsonSolver` polish converges to machine precision (`||R|| = 2.366e-19`, `max |v_z| = 0.09576 m/s`) right on the steady Taylor-vortex equilibrium.

- **Exports (`examples/results/taylor_couette_stability_3d/`) & ParaView tips**:
  - `taylor_couette_laminar_Ta1500.vtu`: subcritical circular Couette reference (`radial_velocity ≈ 0`, `axial_velocity ≈ 0`).
  - `taylor_couette_lsa_mode_Ta5500.vtu`: unperturbed supercritical Couette base flow + linear LSA critical eigenvector (`mode_velocity_re`, `mode_radial_velocity`, `mode_axial_velocity`).
  - `taylor_couette_steady_vortices_Ta5500.vtu`: **steady nonlinear Taylor-vortex equilibrium** (`R(u) = 0`) converged directly via `NewtonRaphsonSolver` (`velocity`, `radial_velocity`, `axial_velocity`, `pressure`, `speed` already hold the rings).
  - `taylor_couette_vortices.pvd` + `taylor_couette_vortices_t000..007.vtu`: time evolution of the **actual nonlinear 3D Taylor vortices** (`velocity`, `radial_velocity`, `axial_velocity`, `pressure`, `speed`). Open `.pvd`, apply a **Slice** normal to `X` or `Y`, and color by `axial_velocity` or `radial_velocity` (or add a **Glyph** projected onto `(radial, axial)`) to see the counter-rotating rolls clearly.
  - `taylor_couette_bifurcation.png` (Taylor–Couette bifurcation diagram `Re(λ_crit)` vs. `Ta`) and `NOTES.md` (describing every output file and ParaView fields).

---

| [← Previous: 04 — Navier–Stokes Examples](./04_navier_stokes_examples.md) | [↑ Examples Index](./README.md) | [Next: 06 — Solids, Beams, Pipes & Shells →](./06_solids_and_structures_examples.md) |
| --- | --- | --- |
