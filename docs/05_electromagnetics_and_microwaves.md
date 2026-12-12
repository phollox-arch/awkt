# 05 — Electromagnetics & Microwave RF Capabilities

AWKT supports scalar-potential electrostatics, coupled Joule heating, 2D and 3D magnetostatics (coils and permanent magnets), 2D waveguide cutoff modes, and 3D time-harmonic lossy RF/microwave propagation using `H(curl)` Whitney edge elements.

---

## 1. Electrostatics & Joule Heating (`em.py`)

- **`ElectrostaticsForm`**: Solves `-∇·(ε ∇V) = ρ_e` on `H¹` scalar potential `V`.
- **`JouleHeatingForm`**: Coupled DC electrical conduction + resistive heating on `(V, T)`:
  - `-∇·(σ_e(T) ∇V) = 0`
  - Adds volumetric Joule source `Q_joule = σ_e(T) |∇V|²` to `T` (composes additively with `DiffusionForm` or `ConvectionDiffusionForm`) with exact temperature-dependent conductivity sensitivity `K_VT` and `K_TV`.

---

## 2. Coils & Magnets — 2D and 3D (`em.py`)

- **`Magnetostatics2DForm`**: Planar vector-potential magnetostatics `-∇·(ν(|B|) ∇A_z) = J_z + (∇ × M)_z` on `H¹` scalar `A_z`, supporting current-carrying coils (`J_z`), permanent magnet remanence (`M = (M_x, M_y)` integrated cleanly across material interfaces), and nonlinear saturating ferromagnetic `B–H` curves (`reluctivity_fn`) with exact Newton tangents.
- **`compute_magnetic_field_2d(...)`**: Recovers L2-projected nodal `B = (∂A_z/∂y, -∂A_z/∂x)` and `B_magnitude`.
- **`Magnetostatics3DForm`**: 3D `H(curl)` curl-curl magnetostatics on Whitney edge DOFs (`Field.edge("A")`, `tet4`):
  - `∇ × (ν ∇ × A) + γ A = J + ∇ × M`
  - Enforces tangential boundary conditions via edge `DirichletBC` projections.

---

## 3. Waveguides & 3D RF Microwaves (`em.py`)

- **`Waveguide2DForm`**: 2D scalar Helmholtz `TM_z` formulation `-∇·((1/μ_r) ∇E_z) - k_0² ε_r E_z = 0`, pairing with `EigenSolver` for cutoff wavenumbers `k_c²` or `LinearStaticSolver` for driven 2D cross-sections.
- **`MicrowaveFrequencyForm`**: Time-harmonic lossy Maxwell's equations at frequency `f` on `H(curl)` Nédélec edge fields `(Field.edge("E_re"), Field.edge("E_im"))` split into coupled real/imaginary `float64` blocks:
  - `∇ × (μ_r⁻¹ ∇ × E) - k_0² (ε_r' - i ε_eff'') E = -i ω μ_0 J_imp`
  - where `ε_eff'' = ε_r'' + σ_e / (ω ε_0)`.
- **`MicrowavePortBCForm`**: First-order Silver–Müller / waveguide impedance port boundary condition on 3D `tri3` or 2D `line2` boundary faces, supporting both incident wave excitation (`e_inc_real`, `e_inc_imag`) and outgoing radiation absorption (`e_inc = 0`).
- **`compute_microwave_heating(...)`**: Recovers nodal electric field amplitude `E_magnitude` and volumetric microwave dissipation `Q_microwave = 0.5 (ω ε_0 ε_r'' + σ_e) |E|²` [W/m³] for downstream thermal / boiling coupling.

---

| [← Previous: 04 — Solid Mechanics & Structures](./04_solid_mechanics_and_structures.md) | [↑ Docs Index](./README.md) | [Next: Worked Examples Index →](./examples/README.md) |
| --- | --- | --- |
