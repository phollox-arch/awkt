# 04 — Solid Mechanics, Hyperelasticity & Structural Elements

AWKT supports 2D/3D continuum solid mechanics (linear elasticity, coupled thermo-elasticity, and finite-strain Neo-Hookean hyperelasticity), nodal stress/von Mises recovery, modal analysis, and reduced-dimensional 1D/2D structural manifold elements (Timoshenko beams, pressurized pipes, and Mindlin–Reissner shells).

![Solid Mechanics & Structural Manifolds: Timoshenko Beams/Pipes, MITC4 Shells & Continuum Elasticity](./assets/04_structural_kinematics.svg)

---

## How Structural Modules Stack in an AWKT Script (Hierarchy)

1. **Layer 1 — Material Properties (`MaterialDB`)**:
   Define `E` (Young's modulus [Pa]), `nu` (Poisson's ratio), `rho` [kg/m³], and optionally `alpha` (thermal expansion [1/K]), `T_ref` [K], or temperature-dependent `E(T)`. Structural section geometry (`thickness`, `area`, `outer_diameter`, `wall_thickness`, `internal_pressure`) lives on the structural `WeakForm` itself.
2. **Layer 2 — Continuum or Manifold Weak Form + `DOFManager`**:
   - **2D/3D Solids**: `Field("u", n_components=d)` with `LinearElasticityForm`, `ThermoElasticityForm`, or `NeoHookeanForm`.
   - **1D Embedded Beams/Pipes (`line2`/`line3`)**: `Field("u", n_components=3)` in 2D `[u_x, u_y, θ_z]` or `6` in 3D `[u_x, u_y, u_z, θ_x, θ_y, θ_z]` with `TimoshenkoBeamForm` or `PipeStructuralForm`.
   - **2D Embedded Shells in 3D (`tri3`/`quad4`)**: `Field("u", n_components=6)` `[u_x, u_y, u_z, θ_x, θ_y, θ_z]` with `MindlinShellForm`.
3. **Layer 3 — Solvers & Stress Recovery**:
   Solve static equilibrium (`LinearStaticSolver` or `NewtonRaphsonSolver` for `NeoHookeanForm` / temperature-dependent `E(T)`), structural modes (`EigenSolver`), or transients (`TransientSolver`), then project stresses to nodes via `compute_stress_strain`, `compute_beam_stresses`, or `compute_shell_stress`.

---

## 1. Continuum Elasticity & Hyperelasticity (`elasticity.py`)

- **`LinearElasticityForm`**: 2D (`plane_stress=True/False`) and 3D small-strain isotropic elasticity `-∇·σ = b` (`σ = ℂ : ε(u)`), supporting volumetric `"body_force"`, temperature-dependent `E(T)`, and consistent inertial mass `ρ ü` for modal `EigenSolver` or dynamic `TransientSolver`.
- **`ThermoElasticityForm`**: Monolithic coupled displacement–temperature `(u, T)` thermo-elasticity subtracting thermal expansion strain `ε_th = α (T - T_ref) I` from mechanical strain (`σ = ℂ : (ε(u) - ε_th)`), assembling exact displacement–temperature stiffness coupling `K_uT`.
- **`NeoHookeanForm`**: Total-Lagrangian finite-strain compressible Neo-Hookean hyperelasticity ([*Simo & Taylor, 1991*](./references.md#simo-and-taylor-1991); [*Ogden, 1997*](./references.md#ogden-1997)) defined in terms of deformation gradient `F = I + ∇u`, `J = det(F)`, and right Cauchy–Green tensor `C = Fᵀ F`:
  `Ψ(F) = 0.5 μ (tr(C) - 3) - μ ln J + 0.5 λ (ln J)²`
  Returns exact first Piola–Kirchhoff stress `P = ∂Ψ/∂F = μ (F - F⁻ᵀ) + λ (ln J) F⁻ᵀ` and consistent 4th-order nominal elasticity tangent `∂P/∂F` for quadratic `NewtonRaphsonSolver` convergence in 2D plane strain and 3D.
- **`compute_stress_strain(...)`**: L2 lumped-mass projection recovering nodal **`strain`**, **`stress`** (Voigt Cauchy stress), **`von_mises`** equivalent stress, and sorted **`principal_stresses`**.

---

## 2. Structural Manifolds: Beams, Pipes & Shells (`structural.py`)

AWKT uses embedded manifold kinematics (`compute_manifold_kinematics_numba` supporting `ref_dim < spatial_dim`) so 1D curves in 2D/3D and 2D surfaces in 3D carry exact local orthonormal frames without volumetric meshing through thin thicknesses:

- **`TimoshenkoBeamForm`** ([*Timoshenko, 1921*](./references.md#timoshenko-1921); [*Hughes, Taylor, & Kanoknukulchai, 1977*](./references.md#hughes-taylor-and-kanoknukulchai-1977)): Shear-deformable `C⁰` beam in 2D (`3` DOFs/node) and 3D (`6` DOFs/node), modeling axial `EA`, bending `EI_y, EI_z`, St. Venant torsion `GJ`, thermal axial force `EA α ΔT`, and rotary inertia. Uses **1-point midpoint selective reduced integration (SRI)** on transverse shear `γ = w' - θ` to eliminate thin-beam shear locking.
- **`PipeStructuralForm`**: Subclass of `TimoshenkoBeamForm` for circular hollow pipes specified by `outer_diameter`, `wall_thickness`, and `internal_pressure`: automatically computes hollow section constants `(A, I, J)`, Cowper's hollow-tube shear correction factor `κ_s` ([*Cowper, 1966*](./references.md#cowper-1966)), thermal expansion, and thick/thin-wall Lamé **`hoop_stress()`** (`σ_θ`).
- **`MindlinShellForm`** ([*Mindlin, 1951*](./references.md#mindlin-1951); [*Reissner, 1945*](./references.md#reissner-1945); [*Belytschko, Liu, & Moran, 2000*](./references.md#belytschko-liu-and-moran-2000)): 3D flat/faceted Mindlin–Reissner shell on `tri3`/`quad4` surfaces (`6` global DOFs/node) coupling plane-stress membrane stiffness `t E/(1 - ν²)`, bending stiffness `D = E t³ / [12 (1 - ν²)]`, selective 1-point reduced transverse shear (`κ = 5/6`), weak normal-drilling rotation stabilization (`drilling_scale`), and `"pressure"` / `"surface_load"` normal loads.
- **Section & Surface Stress Recovery**: `compute_beam_stresses(...)` recovers nodal `axial_force`, `axial_stress`, `bending_moment`, `bending_stress`, `hoop_stress` (pipes), and combined `von_mises`; `compute_shell_stress(...)` recovers nodal `membrane_stress` and outer-fiber envelope `von_mises` across top and bottom surfaces (`z = ±t / 2`).

---

| [← Previous: 03 — Heat Transfer & Boiling](./03_thermal_boiling_and_radiation.md) | [↑ Docs Index](./README.md) | [Next: 05 — Electromagnetics & Microwaves →](./05_electromagnetics_and_microwaves.md) |
| --- | --- | --- |
