# 09 — 3D Idealized Airplane High-Reynolds RANS (SA & `k–ω SST`)

This guide documents AWKT's 3D external-aerodynamics showcase combining a parametric **conformal all-hexahedral O-grid mesh generator** ([`examples/airplane_mesh.py`](../../examples/airplane_mesh.py)) with **steady high-Reynolds RANS** ([`examples/turbulent_airplane_rans_3d.py`](../../examples/turbulent_airplane_rans_3d.py)) using [`RANSNavierStokesForm`](../../src/awkt/weak_forms/turbulence.py), [`SpalartAllmarasForm`](../../src/awkt/weak_forms/turbulence.py), [`KOmegaSSTForm`](../../src/awkt/weak_forms/turbulence.py), [`TurbulentWallLawBCForm`](../../src/awkt/weak_forms/turbulence.py), [`SegregatedCoupledSolver`](../../src/awkt/solvers/segregated.py), and [`PETScBackend`](../../src/awkt/solvers/backends.py).

> **PETSc Required**: Because the 3D half-airplane system spans `152,805` to `183,366` DOFs on the `coarse` mesh (and `~624,000` DOFs on `fine`), this example requires the optional `petsc4py` backend (`pip install -e ".[petsc]"`).

![3D Idealized Airplane Half-Symmetry O-Grid and High-Re Cruise RANS Schematic](../../assets/airplane_rans_3d_schematic.svg)

---

## 1. Engineering Background

External aerodynamic simulation of a complete wing–body–tail configuration at incompressible cruise conditions (`M ~ 0.30`, `Re_c = 10⁶`) exercises every major component of a 3D CFD toolkit:
- **Multi-component 3D O-grid meshing** across a hemispherical nose, cylindrical fuselage, straight constant-chord lifting wing, conical aft funnel, and horizontal/vertical empennage without hanging nodes or inverted elements.
- **High-Reynolds wall-function RANS**: Rather than clustering cells down to `y⁺ ~ 1` over a full 3D aircraft, Reichardt's smooth law of the wall ([*Reichardt, 1951*](../references.md#reichardt-1951)) paired with the Spalart–Allmaras closure ([*Spalart & Allmaras, 1992*](../references.md#spalart-and-allmaras-1992); [*Allmaras, Johnson, & Spalart, 2012*](../references.md#allmaras-johnson-and-spalart-2012)) and Menter's `k–ω SST` closure ([*Menter, 1994*](../references.md#menter-1994); [*Menter, Kuntz, & Langtry, 2003*](../references.md#menter-kuntz-and-langtry-2003)) resolves turbulent boundary layers and wakes directly at cruise Reynolds number.
- **3D wingtip vortex roll-up**: Tilting the incoming freestream at angle of attack `α = 7°` generates a spanwise pressure differential across the finite-span wingtip; flow rolls up from the lower pressure side around the tip onto the upper suction surface, forming a coherent trailing vortex tube identified via streamwise vorticity `ω_x` and the `Q`-criterion `Q = 0.5 (||Ω||² - ||S||²)` ([*Hunt, Wray, & Moin, 1988*](../references.md#hunt-wray-and-moin-1988)).

---

## 2. Geometry & Conformal All-Hex O-Grid Mesh (`airplane_mesh.py`)

The mesh generator constructs a half-airplane domain (`y ≥ 0` with symmetry plane `y = 0`) spanning `x ∈ [-6.5, 22.0]`, `y ∈ [0.0, 13.0]`, `z ∈ [-6.5, 6.5]`:

- **Fuselage (`L = 10.0`)**:
  - Hemispherical nose (`x ∈ [0.0, 0.65]`, `R₀ = 0.65`) mapped via an equal-angle spherified-cube projection to avoid polar/corner pinching.
  - Cylindrical main body (`x ∈ [0.65, 6.2]`, `R₀ = 0.65`).
  - `C¹`-smooth funnel taper (`x ∈ [6.2, 10.0]`, narrowing from `R₀ = 0.65` to `R_tail = 0.20` with a rounded aft cap).
- **Main Wing**: Straight constant-chord NACA-0012-style airfoil (`x ∈ [3.0, 4.6]`, chord `c = 1.6`, half-span `b/2 = 7.2`, rounded wingtip cap) intersecting the cylindrical fuselage along exact circular root curves.
- **Empennage (`x ∈ [8.1, 9.35]`, chord `c_t = 1.25`)**: Horizontal stabilizer (`y ≤ 2.75`) and vertical fin (`z ≤ 2.35`) seated flush onto the tapered funnel via a funnel-following background grid warp.
- **Conformal O-Grid & Smoothing**:
  - Cosine clustering along wing and empennage chords (dense at both leading and trailing edges for stagnation and separation prediction), wing span (root and wingtip), and vertical stabilizer height, with exact cell-size matching (`_stretch_1d`, `_double_matched_1d`) across adjacent hull and wake blocks.
  - Dual-sheet pillowing inserts a conformal `hex8` O-grid boundary-layer shell wrapping the entire wetted aircraft surface, followed by harmonic displacement Laplacian smoothing (`∇²(Δx) = 0`) that preserves all graded spacing.

Two built-in resolution presets are verified with `Geometry.check_quality()` (`inverted = 0` on both):

| Preset | Nodes | Total `hex8` (O-Grid BL) | Wing / Empennage Chord Cells | Corner Scaled Jacobian (`1.0` = cube) |
| :--- | :---: | :---: | :---: | :---: |
| **`coarse`** (default solve) | `30,561` | `27,126` (`2,272`) | `10` / `8` | `median = 0.999`, `p05 = 0.922`, `min = 0.059` |
| **`fine`** (high-res showcase) | `124,753` | `115,709` (`11,792`) | `20` / `16` | `median = 0.999`, `p05 = 0.965`, `min = 0.034` |

Physical groups exported on every mesh: `fluid` (3D), `inlet` (`x = -6.5`), `outlet` (`x = 22.0`), `farfield` (`y = 13.0`, `z = ±6.5`), `symmetry` (`y = 0`), and `aircraft_wall`.

---

## 3. Physics Setup, Hybrid Initialization & PETSc Solver

- **Cruise Operating Point**: `ρ = 1.0`, `U_∞ = 1.0` tilted at `α = 7.0°` (`U_vec = (cos 7°, 0, sin 7°)` so the wing stays aligned with orthogonal hexes), chord `c = 1.6`, `Re_c = 1.0 × 10⁶` (`μ = 1.6 × 10⁻⁶`).
- **Boundary Conditions**:
  - `inlet` & `farfield`: Freestream velocity `v = U_vec` and freestream turbulence (`ν_tilde_∞ = 5 ν` for SA; `I = 1%`, `k_∞ = 1.5e-4`, `ω_∞ = 4.69` for SST).
  - `symmetry` (`y = 0`): Component-wise `DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0)` with natural zero shear traction and zero normal turbulence flux.
  - `outlet`: Natural traction-free outflow with `DirichletBC("p", boundaries=("outlet",), value=0.0)`.
  - `aircraft_wall`: `TurbulentWallLawBCForm` ([*Reichardt, 1951*](../references.md#reichardt-1951)) with `y_wall = 0.015` (`coarse`) / `0.008` (`fine`), weak impermeability `normal_penalty = 50.0`, and effective log-layer wall distance `d_w,eff = d_w + y_wall` (avoiding any `1/d_w²` singularity on the wall-function boundary).
- **Direct High-Re Startup (Hybrid Potential-Flow Initialization)**:
  - Before starting RANS, a single 3D Laplace solve (`∇²φ = 0` via `DiffusionForm` + PETSc `CG` + `GAMG`, ~3 seconds on `coarse`) computes a smooth, divergence-free slip-wall velocity `v₀ = ∇φ` and Bernoulli pressure `p₀` tangent to the entire airplane.
  - **Spalart–Allmaras** starts directly at `Re_c = 10⁶` from `(v₀, p₀)` with no low-Reynolds continuation, using `SegregatedCoupledSolver` over `[("v", "p"), ("nu_tilde",)]` and PETSc `GMRES(150) + ILU(1) + RCM` (`-pc_factor_shift_type nonzero`).
  - **Menter `k–ω SST`** warm-starts directly from the converged SA `(v, p, μ_t)` solution (mapping `μ_t,SA` into initial `(k, ω)`), runs 4 frozen-velocity pre-equilibration sweeps on `("k", "omega")`, and then solves coupled `[("v", "p"), ("k", "omega")]` sweeps at the same `Re_c = 10⁶`.

---

## 4. Observed Results (`coarse`, `Re_c = 10⁶`, `α = 7°`)

| Model | DOFs | Wall Time | Iterations | `Cp` Range | Peak `\|ω_x\|` | Peak `Q_criterion` | Peak `μ_t / μ` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SA + Wall Law** | `152,805` | `484.5 s` (~8 min) | `8` (strictly monotonic) | `-0.84` to `+1.06` | `48.32` | `470.56` | `1813.0` |
| **`k–ω SST` + Wall Law** (from SA) | `183,366` | `1198.7 s` (~20 min) | `4 + 11` | `-12.53` to `+5.16` | `1742.05` | `67.20` | `10253.7` |

- **Spalart–Allmaras** converges monotonically in 8 iterations (`||R||: 3.060 → 9.047e-2`) with textbook stagnation (`Cp ≈ +1.06`) at the hemispherical nose, smooth wing suction (`Cp ≈ -0.84`), and a coherent trailing wingtip vortex (`Q_max = 470.56`, `|ω_x|_max = 48.32`).
- **`k–ω SST`** converges to `rel = 3.6e-2` on the same coarse grid, but exhibits localized pressure and vorticity spikes near sharp tip/junction cells where `ω` production (`∝ S²`) is stiff—illustrating why Spalart–Allmaras remains the workhorse closure for coarse-to-medium external aircraft grids.

---

## 5. Running the Scripts & ParaView Visualization

```bash
# Preview the coarse or fine all-hex O-grid mesh without solving (fast, ~2–5 s)
python examples/airplane_mesh.py --resolution coarse
python examples/airplane_mesh.py --resolution fine

# Run SA then k-omega SST at Re_c = 1e6 on the coarse mesh
# Run SA with two-stage self-consistent wall law & headless monitor (default)
python examples/turbulent_airplane_rans_3d.py --resolution coarse --model sa

# Run SA followed by k-omega SST comparison
python examples/turbulent_airplane_rans_3d.py --resolution coarse --model both

# Run SA on the fine 116k-hex mesh, warm-started from coarse VTU
python examples/turbulent_airplane_rans_3d.py --resolution fine --model sa --warm-start examples/results/airplane_rans_3d/airplane_sa_coarse.vtu
```

**Exports** (`examples/results/airplane_rans_3d/`):
- `airplane_sa_<res>.vtu` & `airplane_sa_surface_<res>.vtu` — Spalart–Allmaras volume (`velocity`, `pressure`, `Cp`, `nu_tilde`, `eddy_viscosity_ratio`, `wall_distance`, `vorticity`, `vorticity_x`, `vorticity_mag`, `Q_criterion`, `lambda2`, `delta_criterion`, `swirling_strength`, `helicity`) & surface (`Cp`, `y_plus`, `tau_w`, `Cf`, `eddy_viscosity_ratio`) fields.
- `airplane_sst_<res>.vtu` & `airplane_sst_surface_<res>.vtu` — Optional Menter `k–ω SST` volume & surface fields.
- `monitor/telemetry.jsonl`, `monitor/telemetry.csv`, `monitor/status.json` — Headless convergence, `y+`, and `CL`/`CD` monitor logs (with live `control.json` steering).
- `NOTES.md` — Summary metrics (`y+` median/p95, `CL`/`CD`, downstream wingtip-wake `|omega_x|`, `Q`, `lambda2`, `lambda_ci`) and ParaView filter recipes.

**Recommended ParaView Workflow**:
1. Open `airplane_sa_surface_coarse.vtu`: inspect **`y_plus`** and **`Cf`** across the fuselage/wing/empennage, or color by **`Cp`** (Cool to Warm) and apply **Filters → Alphabetical → Reflect** (`Plane: Y Min`) to display the full aircraft.
2. Open `airplane_sa_coarse.vtu`:
   - **Wingtip vortex tube**: Apply **Contour** on **`Q_criterion`** (`0.02`–`0.10`) or **`lambda2`** (`-0.02` to `-0.10`), color the isosurface by **`vorticity_x`** or **`swirling_strength`**, and apply **Reflect** (`Y Min`) to visualize both counter-rotating wingtip vortices.
   - **Rolling streamlines**: Apply **Stream Tracer** with a **Point Cloud** seed at `(4.6, 7.2, 0.0)` (radius `0.45`, `40` points), colored by **`vorticity_x`** or **`velocity`** magnitude.
   - **Wake slices**: Add **Slice** filters at `x = 6.0`, `x = 9.0`, and `x = 14.0` colored by **`vorticity_x`** or **`swirling_strength`**.

---

| [← Previous: 08 — Turbulence Modeling](./08_turbulence_examples.md) | [↑ Examples Index](./README.md) | [↑ Toolbox Docs](../README.md) |
| --- | --- | --- |
