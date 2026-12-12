# 02 — Fluid Dynamics Capabilities

All fluid solvers in AWKT currently target **incompressible or low-Mach laminar regimes** (`Re` low to moderate) using equal-order continuous `H¹` velocity/pressure discretization stabilized with **SUPG, PSPG, and LSIC**, exact analytical Newton tangent matrices, and compatible inertial velocity mass matrices for `TransientSolver`. No turbulence closure (RANS/LES) is included yet.

---

## 1. Steady & Transient Euler and Navier–Stokes (`euler.py`, `navier_stokes.py`)

- **`IncompressibleEulerForm(vel_field="v", pres_field="p", ...)`**: Inviscid incompressible momentum + continuity (`ρ (v · ∇) v + ∇p = f`, `∇·v = 0`) in 2D and 3D with SUPG/PSPG/LSIC stabilization and optional volumetric `"body_force"` / `"f"`.
- **`IncompressibleNavierStokesForm`**: Subclasses `IncompressibleEulerForm` adding symmetric viscous stress `∇·(2 μ ε(v))`, supporting both steady `NewtonRaphsonSolver` and transient `TransientSolver` (Backward Euler / Crank–Nicolson with consistent transient stabilization).

---

## 2. Rotating Machinery — Steady MRF (`rotating.py`)

Using an internal frame-kinematics hook (`_eval_frame_kinematics`) inside `IncompressibleEulerForm` (avoiding code duplication while keeping standard forms uncluttered):

- **`MRFEulerForm`** and **`MRFNavierStokesForm`**: Formulate rotating-frame flow in **continuous absolute velocity `(v, p)`**:
  - `ρ ((v - u_frame) · ∇) v + ρ (Ω × v) + ∇p [- ∇·(2 μ ε(v))] = f`
  - `∇·v = 0`
  where `u_frame = Ω × (x - center)` (2D scalar `ω_z` or 3D 3-vector `Ω`).
- **Conformal rotor–stator coupling**: Static zones use `IncompressibleNavierStokesForm` and rotating zones use `MRFNavierStokesForm` on the same shared `(v, p)` fields without sliding-mesh interpolation.
- **Helpers**: `mrf_wf.frame_velocity` plugs straight into `DirichletBC` for rigid rotating blades/hubs.
- **Current scope**: Steady MRF only (`Transient MRF` raises `NotImplementedError` until sliding-mesh/non-conformal interface integration is added).

---

## 3. Generalized Newtonian / Non-Newtonian Fluids (`non_newtonian.py`)

- **`NonNewtonianNavierStokesForm`** subclasses `IncompressibleNavierStokesForm` via a shear-rate viscosity hook (`_eval_mu_and_tangent`) computing `γ̇ = sqrt(2 ε : ε + gdot_reg²)` and propagating exact `dμ/d(∇v)` sensitivities into `K_vv` and stabilization tangents:
  - **`"power_law"`**: `μ = clip(K γ̇^(n - 1), μ_min, μ_max)` (shear-thinning `n < 1`, shear-thickening `n > 1`)
  - **`"carreau"`** (Carreau–Yasuda): `μ = μ_∞ + (μ_0 - μ_∞) [1 + (λ γ̇)^a]^((n - 1)/a)`
  - **`"bingham"`** (smooth Papanastasiou yield-stress model): `μ = μ_p + (τ_y / γ̇) (1 - exp(-m γ̇))`
  - **Custom `viscosity_model(gdot, ctx)`** callback support.

---

## 4. Element-Wise 2nd-Order Tensor Transport (`tensor_transport.py`)

For viscoelastic constitutive modeling and general continuum tensor advection across 2D (`3` symmetric Voigt or `4` full components) and 3D (`6` symmetric or `9` full components):

- **`Field.tensor(name, dim, location="element", symmetric=...)`**: Allocates piecewise-constant DG0 tensor DOFs per volume element.
- **`create_tensor_transport_forms(...)`** (`TensorTransportVolumeForm`, `TensorUpwindInterfaceForm`, `TensorBoundaryFluxForm`): Solves `c T + (v · ∇) T + (objective derivative terms) = S` using interior/inflow facet upwinding with **`"simple"`**, **`"upper_convected"`**, **`"lower_convected"`**, or **`"corotational"`** (Jaumann) frame-invariant objective rates coupled directly to a fluid velocity field `v`.

---

| [← Previous: 01 — Core Architecture](./01_toolbox_architecture.md) | [↑ Docs Index](./README.md) | [Next: 03 — Heat Transfer & Boiling →](./03_thermal_boiling_and_radiation.md) |
| --- | --- | --- |
