# 04 — Solid Mechanics, Hyperelasticity & Structural Elements

AWKT supports 2D/3D continuum solid mechanics (linear, thermo-elastic, and finite-strain Neo-Hookean hyperelasticity), nodal stress/von Mises recovery, modal analysis, and reduced-dimensional 1D/2D structural manifold elements (beams, pipes, and shells).

---

## 1. Continuum Elasticity & Stress Analysis (`elasticity.py`)

- **`LinearElasticityForm`**: 2D (`plane_stress=True/False`) and 3D small-strain isotropic linear elasticity with `"body_force"` vectors, temperature-dependent `E(T)`, and consistent inertial mass matrices for `EigenSolver` modal analysis or `TransientSolver`.
- **`ThermoElasticityForm`**: Monolithic coupled displacement–temperature `(u, T)` thermo-elasticity with thermal expansion strain `α (T - T_ref) I` and exact `K_uT` coupling tangents.
- **`NeoHookeanForm`**: Total-Lagrangian compressible Neo-Hookean hyperelasticity in 2D (plane strain) and 3D (`Ψ = 0.5 μ (tr(F^T F) - 3) - μ ln J + 0.5 λ (ln J)²`), returning exact first Piola–Kirchhoff stress `P` and consistent 4th-order nominal tangent `∂P/∂F` for large-deformation `NewtonRaphsonSolver` runs.
- **`compute_stress_strain(...)`**: L2 lumped-mass projection recovering nodal **`strain`**, **`stress`** (Cauchy Voigt components), **`von_mises`** equivalent stress, and **`principal_stresses`** (sorted eigenvalues), supporting both pure elasticity and coupled thermo-elasticity (`temp_field`).

---

## 2. Structural Manifolds: Beams, Pipes & Shells (`structural.py`)

Using AWKT's embedded manifold kinematics (`compute_manifold_kinematics_numba` supporting `ref_dim < spatial_dim` curves and surfaces), structural elements attach translation + rotation DOFs directly onto `line2`/`line3` (`manifold_dim=1`) and `tri3`/`quad4` (`manifold_dim=2`) meshes:

- **`TimoshenkoBeamForm`**: Shear-deformable `C^0` beam for arbitrary 2D curves (`3` DOFs/node: `[u_x, u_y, θ_z]`) and 3D space frames (`6` DOFs/node: `[u_x, u_y, u_z, θ_x, θ_y, θ_z]`), including axial `EA`, dual-axis bending `EI_y, EI_z`, St. Venant torsion `GJ`, thermal axial expansion (`α * ΔT`), rotary inertia, and **1-point midpoint selective reduced shear integration** to eliminate shear locking.
- **`PipeStructuralForm`**: Subclass of `TimoshenkoBeamForm` for circular hollow pipes parameterized by `outer_diameter`, `wall_thickness`, and `internal_pressure`, automatically computing `(A, I, J)`, Cowper hollow-cylinder shear correction `κ_s`, thermal axial expansion (`α`, `delta_T`), and Lamé wall **`hoop_stress()`**.
- **`compute_beam_stresses(...)`**: L2-projects beam/pipe cross-section `axial_force`, `axial_stress`, `bending_moment`, `bending_stress`, `hoop_stress` (when using `PipeStructuralForm`), and combined `von_mises` stress onto nodes for ParaView export.
- **`MindlinShellForm`**: 3D Mindlin–Reissner shell on 2D surface meshes embedded in 3D (`6` global DOFs/node: `[u_x, u_y, u_z, θ_x, θ_y, θ_z]`), combining plane-stress membrane stiffness, Kirchhoff/Mindlin bending, selective 1-point reduced transverse shear, weak in-plane drilling stabilization (`drilling_scale`), and normal `"pressure"` / `"surface_load"` support.
- **`compute_shell_stress(...)`**: L2 lumped-mass projection recovering nodal `membrane_stress` and outer-fiber envelope `von_mises` stress across top and bottom shell surfaces (`z = +/- thickness / 2`).

---

| [← Previous: 03 — Heat Transfer & Boiling](./03_thermal_boiling_and_radiation.md) | [↑ Docs Index](./README.md) | [Next: 05 — Electromagnetics & Microwaves →](./05_electromagnetics_and_microwaves.md) |
| --- | --- | --- |
