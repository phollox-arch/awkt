# 05 — Electromagnetics & Microwave RF Capabilities

AWKT supports scalar-potential electrostatics, coupled DC Joule heating, 2D and 3D magnetostatics (coils, permanent magnets, and nonlinear saturating steel `B–H` curves), 2D waveguide cutoff modes, and 3D time-harmonic lossy RF/microwave heating using Nédélec `H(curl)` Whitney edge elements.

![Electromagnetics & Microwaves: Nédélec H(curl) Edge Elements & Coupled Heating](./assets/05_em_nedelec_microwave.svg)

---

## How EM & Microwave Modules Stack in an AWKT Script (Hierarchy)

1. **Layer 1 — Electromagnetic Material Properties (`MaterialDB`)**:
   Assign permittivity (`epsilon` / `eps_r`, dielectric loss `eps_imag`), electrical conductivity `sigma_e` (including `sigma_e(T)`), relative permeability `mu_r` or nonlinear `B–H` reluctivity `reluctivity_fn`, current sources (`J_z` / `J`), and permanent-magnet remanence `M`.
2. **Layer 2 — Function Space & Weak Form (`Field` + `em.py`)**:
   - **Nodal `H¹` scalar fields**: `ElectrostaticsForm`, `JouleHeatingForm`, `Magnetostatics2DForm` (`Az`), and `Waveguide2DForm` (`Ez`).
   - **Curl-conforming `H(curl)` Whitney edge DOFs (`Field.edge`)**: `Magnetostatics3DForm` (`A`) and `MicrowaveFrequencyForm` (`E_re`, `E_im`) enforce tangential continuity across element faces and eliminate spurious modes ([*Nédélec, 1980*](./references.md#nédélec-1980); [*Bossavit, 1998*](./references.md#bossavit-1998)).
3. **Layer 3 — Solvers & Postprocessing**:
   `LinearStaticSolver`, `NewtonRaphsonSolver` (nonlinear `sigma_e(T)` or `B–H` steel), or `EigenSolver` (waveguides), followed by `compute_magnetic_field_2d` or `compute_microwave_heating` to export `B` or volumetric `Q_microwave` [W/m³].

---

## 1. Electrostatics & Joule Heating (`em.py`)

- **`ElectrostaticsForm`**: Gauss's law `-∇·(ε ∇V) = ρ_e` on `H¹` scalar electric potential `V` (`epsilon` / `permittivity`, free charge `rho_e` / `charge_density`).
- **`JouleHeatingForm`**: Monolithic coupled DC electrical conduction + resistive thermal dissipation on `(V, T)`:
  - **Charge conservation**: `-∇·(σ_e(T) ∇V) = 0`
  - **Ohmic heating source**: adds `-σ_e(T) |∇V|²` to the energy equation on `T` (composing additively with `DiffusionForm`, `ConvectionDiffusionForm`, or `ThermalRadiationBCForm`), assembling exact `K_VT` and `K_TV` coupling blocks when `σ_e` varies with temperature.

---

## 2. Coils & Magnets — 2D and 3D (`em.py`)

- **`Magnetostatics2DForm`**: Planar magnetic vector potential `A_z` formulation of Ampère's law:
  `-∇·(ν(|B|) ∇A_z) = J_z + (∇ × M)_z`,    `B = (∂A_z/∂y, -∂A_z/∂x)`,    `ν = 1 / (μ_0 μ_r)`
  - **Current-carrying coils `J_z`**: axial current density [A/m²].
  - **Permanent magnets `(∇ × M)_z`**: integrates by parts as `(M_y ∂N_a/∂x - M_x ∂N_a/∂y)` so piecewise-constant remanent magnetization jumps cleanly across magnet-to-air interfaces.
  - **Nonlinear ferromagnetic saturation**: accepts `reluctivity_fn` (`ν(|B|²)` and `dν/d(|B|²)`), assembling exact magnetic saturation tangents `+2 (dν/d(|B|²)) (∇A_z · ∇N_a)(∇A_z · ∇N_b)` for `NewtonRaphsonSolver`.
  - **`compute_magnetic_field_2d(...)`**: L2-projects nodal flux density `B` and `B_magnitude`.
- **`Magnetostatics3DForm`**: 3D `H(curl)` curl–curl magnetostatics ([*Bossavit, 1998*](./references.md#bossavit-1998)) on Whitney 1-form edge elements (`Field.edge("A")`, `tet4`):
  `∇ × (ν ∇ × A) + γ A = J + ∇ × M`
  where `gauge_regularization` (`γ A`, default `1e-4` scaled by `1/μ_0`) provides tree-free Coulomb-like gauge stabilization so the curl–curl operator is symmetric positive definite on 3D tetrahedral meshes. Tangential boundary conditions use `DirichletBC` edge projections.

---

## 3. Waveguides & 3D Time-Harmonic Microwaves (`em.py`)

- **`Waveguide2DForm`**: 2D scalar Helmholtz `TM_z` eigenvalue/driven equation `-∇·((1/μ_r) ∇E_z) - k_0² ε_r E_z = 0`, paired with `EigenSolver` for cutoff wavenumbers `k_c²` or `LinearStaticSolver` for driven cross-sections.
- **`MicrowaveFrequencyForm`**: Time-harmonic `exp(+i ω t)` lossy Maxwell vector wave equation at frequency `f` (`ω = 2π f`, `k_0 = ω / c_0`) ([*Jin, 2014*](./references.md#jin-2014); [*Monk, 2003*](./references.md#monk-2003)):
  `∇ × (μ_r⁻¹ ∇ × E) - k_0² (ε_r' - i ε_eff'') E = -i ω μ_0 J_imp`,    `ε_eff'' = ε_r'' + σ_e / (ω ε_0)`
  - Split into coupled real-valued `float64` `Field.edge("E_re")` and `Field.edge("E_im")` blocks so standard real sparse solvers (`SciPyBackend` / `PETScBackend`) handle lossy dielectrics and conductors without complex-matrix wrapper overhead.
  - **Curl–curl stiffness**: magnetic energy term `(1/μ_r) (∇ × E) · (∇ × W)`.
  - **Dielectric dispersion `-k_0² ε_r' E`**: lossless wave propagation / cavity resonance.
  - **Conductive & dielectric loss `± k_0² ε_eff'' E`**: couples `E_re` and `E_im` skew-symmetrically, modeling dipolar relaxation (`ε_r''`) and Ohmic eddy/ionic losses (`σ_e / (ω ε_0)`).
- **`MicrowavePortBCForm`**: First-order **Silver–Müller / waveguide impedance port** boundary condition on 3D `tri3` or 2D `line2` ports ([*Jin, 2014*](./references.md#jin-2014)):
  `n × (μ_r⁻¹ ∇ × E) + i k_port (n × (E × n)) = 2 i k_port (n × (E_inc × n))`
  simultaneously injecting incident wave fields (`e_inc_real`, `e_inc_imag`) while absorbing outgoing scattered waves (`e_inc = 0` gives an absorbing port).
- **`compute_microwave_heating(...)`**: Recovers nodal electric field amplitude `E_magnitude` and time-averaged volumetric microwave dissipation `Q_microwave = 0.5 (ω ε_0 ε_r'' + σ_e) |E|²` [W/m³] to drive downstream thermal `DiffusionForm` or `ConvectionDiffusionForm` coupling.

---

| [← Previous: 04 — Solid Mechanics & Structures](./04_solid_mechanics_and_structures.md) | [↑ Docs Index](./README.md) | [Next: Worked Examples Index →](./examples/README.md) |
| --- | --- | --- |
