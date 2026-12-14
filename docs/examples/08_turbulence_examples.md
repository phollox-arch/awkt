# 08 — Turbulence Modeling (3D WALE LES & High-Re RANS Backward-Facing Step)

This guide covers AWKT's turbulence worked examples using [`LESNavierStokesForm`](../../src/awkt/weak_forms/turbulence.py), [`RANSNavierStokesForm`](../../src/awkt/weak_forms/turbulence.py), [`SpalartAllmarasForm`](../../src/awkt/weak_forms/turbulence.py), [`TurbulentWallLawBCForm`](../../src/awkt/weak_forms/turbulence.py), and [`SegregatedCoupledSolver`](../../src/awkt/solvers/segregated.py).

> **Laminar vs. Turbulent Scripts**: Earlier fluid scripts in [04 — Navier–Stokes Examples](./04_navier_stokes_examples.md) and [05 — Linear Stability Analysis](./05_linear_stability_examples.md) target low-to-moderate Reynolds laminar regimes. High-Reynolds flows require subgrid-scale (LES) or Reynolds-averaged (RANS) eddy-viscosity closures to stabilize and model unresolved turbulent transport.

![3D Taylor-Green WALE LES and High-Re Backward-Facing Step RANS schematics](../../assets/turbulence_bfs_schematic.svg)

---

## 1. 3D Taylor–Green Vortex Breakdown (WALE LES)

**Engineering Background**: The 3D Taylor–Green vortex ([*Taylor & Green, 1937*](../references.md#taylor-and-green-1937)) starts from a smooth, purely 2D analytical vortex array in a cube; nonlinear vortex stretching rapidly transfers kinetic energy to smaller 3D scales (`v_z ≠ 0`), making it the canonical benchmark for verifying that a Large-Eddy Simulation (LES) subgrid-scale model like WALE ([*Nicoud & Ducros, 1999*](../references.md#nicoud-and-ducros-1999)) remains inactive in pure shear yet supplies physical dissipation during 3D breakdown.

- **Script**: [`examples/les_taylor_green_3d.py`](../../examples/les_taylor_green_3d.py)
- **Geometry & Mesh**: Structured `8×8×8` `hex8` cube `[0, π]³` (512 hexahedra, 729 nodes) with free-slip symmetry conditions (`v · n = 0`) on all six faces and a pressure reference pin `p = 0` Pa at `(0, 0, 0)`.
- **Fluid & SGS Closure**: `ρ = 1.0 kg/m³`, molecular viscosity `μ = 1.0e-3 Pa·s` (`Re = ρ U_0 L / μ = 1000` for `U_0 = 1.0 m/s`, `L = 1.0 m`) on the 3D [*Taylor & Green, 1937*](../references.md#taylor-and-green-1937) vortex initial condition, modeled via `LESNavierStokesForm(..., model="wale", cw=0.325, lsic_scale=0.1)` ([*Nicoud & Ducros, 1999*](../references.md#nicoud-and-ducros-1999)) and integrated with `TransientSolver(..., theta=1.0, dt=0.2)` up to `t = 2.4 s`.
- **Observed Results**:
  - Initially 2D/planar Taylor–Green vortices (`v_z_rms = 0.00000 m/s` at `t = 0.0 s`) undergo 3D vortex stretching (`v_z_rms` rises monotonically to `0.18161 m/s` at `t = 2.40 s`), while the WALE subgrid-scale viscosity ratio stays active at `max(μ_sgs / μ) = 8.87–14.34`.
  - Exports 7 transient `.vtu` snapshots (`les_tgv_t000.vtu` through `les_tgv_t006.vtu`), `les_taylor_green_3d.pvd`, and `NOTES.md` inside `examples/results/les_taylor_green_3d/`.

```bash
python examples/les_taylor_green_3d.py
```

---

## 2. High-Reynolds Backward-Facing Step Flow (`Re_Dh = 20,000` RANS)

**Engineering Background**: Separated turbulent flow over a backward-facing step ([*Driver & Seegmiller, 1985*](../references.md#driver-and-seegmiller-1985)) is a classic validation case for Reynolds-Averaged Navier–Stokes (RANS) turbulence models because it combines an attached inlet boundary layer, sharp corner separation, a free shear layer, recirculation, and reattachment. This example directly compares a **wall-resolved** Spalart–Allmaras solve (clustering elements down to the viscous sublayer) against a **Reichardt wall-law** solve on a coarse uniform grid—demonstrating the accuracy–cost tradeoff used in industrial CFD.

- **Script**: [`examples/turbulent_bfs_rans.py`](../../examples/turbulent_bfs_rans.py)
- **Domain & Operating Point**:
  - 1:2 expansion geometry matching [`examples/backward_facing_step.py`](../../examples/backward_facing_step.py): upstream inlet `[0, 2] × [0.5, 1.0]` m (`h_in = 0.5 m`), step height `s = 0.5 m`, downstream channel `[2, 12] × [0.0, 1.0]` m.
  - `ρ = 1.0 kg/m³`, `μ = 5.0e-5 Pa·s`, turbulent `1/7`-th power-law inlet (`U_mean = 1.0 m/s`), giving `Re_Dh = 20,000` (`Re_s = 10,000`).
  - Exact nearest-wall Euclidean distance computed via `make_wall_distance_callable` and `compute_wall_distance` (Numba point-to-segment / point-to-triangle facet projection with `cKDTree` AABB pruning).
- **Two Formulations Compared**:
  1. **Wall-resolved Spalart–Allmaras (SA-negative)** on a `tanh` wall-clustered `48×24` `quad4` grid with no-slip walls (`v = 0`, `ν_tilde = 0`). Solved via `SegregatedCoupledSolver` warm-start (`20` outer iterations at `μ = 5.0e-4`) followed by 5-stage viscosity continuation (`μ = 5.0e-4 → 2.0e-4 → 1.0e-4 → 7.0e-5 → 5.0e-5`) polished monolithically by `NewtonRaphsonSolver`:
     - Final coupled residual: `||R|| = 1.17e-13`
     - Downstream reattachment length: `(x_r - x_step) / s = 8.95` (on this coarse `48×24` Q1 mesh; experimental [*Driver & Seegmiller, 1985*](../references.md#driver-and-seegmiller-1985) BFS benchmarks report ~ `6.26` on finer grids)
     - Peak eddy-viscosity ratio: `max(μ_t / μ) = 175.4`
  2. **Reichardt Wall-Law Spalart–Allmaras** (`TurbulentWallLawBCForm` using [*Reichardt, 1951*](../references.md#reichardt-1951), `y_wall = 0.025 m` at the first-cell center, `normal_penalty = 500.0`) on an ungraded uniform `46×20` `quad4` mesh without no-slip Dirichlet clustering:
     - Final coupled residual: `||R|| = 1.89e-06`
     - Reattachment length: `(x_r - x_step) / s = 10.61` (reflecting equilibrium log-law wall shear near the sharp separation edge vs. wall-resolved integration)
     - Peak eddy-viscosity ratio: `max(μ_t / μ) = 175.5`
- **Model Notes (SA-negative vs. `k–ω SST`)**:
  - `SpalartAllmarasForm` implements the smooth `C¹` SA-negative branch ([*Spalart & Allmaras, 1992*](../references.md#spalart-and-allmaras-1992); [*Allmaras, Johnson, & Spalart, 2012*](../references.md#allmaras-johnson-and-spalart-2012)), enabling unconstrained coupled `NewtonRaphsonSolver` convergence even near sharp re-entrant step corners.
  - [`KOmegaSSTForm`](../../src/awkt/weak_forms/turbulence.py) (`tests/test_turbulence.py`) implements the two-equation SST closure ([*Menter, Kuntz, & Langtry, 2003*](../references.md#menter-kuntz-and-langtry-2003)) with algebraically singularity-free `ω`-production (`S²`) and excels when positive `k, ω` bounds are maintained (`SegregatedCoupledSolver` + Newton polish on channel flows).
- **Exports** (`examples/results/turbulent_bfs_rans/`):
  - `turbulent_bfs_sa.vtu`, `turbulent_bfs_wall_law.vtu`, and `NOTES.md`, each containing `velocity`, `pressure`, `nu_tilde`, `eddy_viscosity`, `viscosity_ratio`, and `wall_distance`.

```bash
python examples/turbulent_bfs_rans.py
```

---

| [← Previous: 07 — Non-Newtonian, Radiation & EM](./07_non_newtonian_radiation_em_microwaves.md) | [↑ Examples Index](./README.md) | [Next: 09 — 3D Airplane RANS →](./09_airplane_rans_3d.md) |
| --- | --- | --- |
