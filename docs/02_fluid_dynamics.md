# 02 — Fluid Dynamics Capabilities

Fluid solvers in AWKT share a single stabilized finite-element foundation—equal-order continuous `H¹` `(v, p)` elements with **SUPG, PSPG, and LSIC** stabilization ([*Brooks & Hughes, 1982*](./references.md#brooks-and-hughes-1982); [*Tezduyar et al., 1992*](./references.md#tezduyar-mittal-ray-and-shih-1992))—covering inviscid Euler, incompressible laminar Navier–Stokes (validated against benchmarks such as [*Kovasznay, 1948*](./references.md#kovasznay-1948)), rotating-frame MRF, generalized Newtonian rheology, DG0 2nd-order tensor transport, linearized hydrodynamic stability analysis (LSA), and **LES / RANS turbulence modeling**.

![Fluid Dynamics & Turbulence Architecture: Element Pairing, RANS Coupling & Wall Regimes](./assets/02_fluid_turbulence_map.svg)

---

## How Fluid Models Stack in an AWKT Script (Hierarchy)

Every AWKT fluid script separates **what fluid you have** from **what flow physics and approximations you solve**:

1. **Layer 1 — Physical Fluid (`MaterialDB`)**:
   Define intrinsic molecular properties once—`rho` [kg/m³] and molecular dynamic viscosity `mu` [Pa·s] (e.g., `mdb.define_material("fluid", rho=1.0, mu=5e-5)`).
   - **Does turbulence or non-Newtonian rheology overwrite `MaterialDB`?** **No.** Keep `mu` equal to the real molecular viscosity of the fluid. Turbulence (`LESNavierStokesForm`, `RANSNavierStokesForm`) and non-Newtonian models compute effective eddy or shear-dependent viscosity (`μ_eff = μ + μ_t` or `μ_app(γ̇)`) **inside the weak form** on top of `MaterialDB` `"mu"`.
   - The only optional `MaterialDB` entry specific to RANS is `"wall_distance"` (or `"d_w"`) if you choose to store wall distance there instead of passing `wall_distance=` to the weak form constructor.
2. **Layer 2 — Flow Weak Form (`IncompressibleNavierStokesForm` or Subclass) + Auxiliary Fields (`DOFManager`)**:
   - Standard laminar flow uses `IncompressibleNavierStokesForm("v", "p")`.
   - Subclasses hook into momentum internally: `MRFNavierStokesForm` overrides `_eval_frame_kinematics`, `NonNewtonianNavierStokesForm` and `LESNavierStokesForm` override `_eval_mu_and_tangent`, and `RANSNavierStokesForm` reads coupled turbulence fields (`nu_tilde` or `k, omega`) from `DOFManager`.
   - Additive transport/boundary forms (`SpalartAllmarasForm`, `KOmegaSSTForm`, `TurbulentWallLawBCForm`, tensor transport forms) compose additively in the same `Assembler`.
3. **Layer 3 — Solvers (`awkt.solvers`)**:
   - Steady laminar / mild-Re: `NewtonRaphsonSolver(..., line_search=True)`.
   - Unsteady / LES breakdown: `TransientSolver(..., theta=1.0 or 0.5)`.
   - Coupled high-Re RANS: `SegregatedCoupledSolver` warm-start -> optional viscosity continuation -> `NewtonRaphsonSolver` polish.
   - Transition onset: `EigenSolver(asm).solve_stability(u0, ...)`.

---

## 1. Steady & Transient Euler and Navier–Stokes (`euler.py`, `navier_stokes.py`)

- **`IncompressibleEulerForm(vel_field="v", pres_field="p", domains=(), stabilization=True, supg_scale=1.0, pspg_scale=1.0, lsic_scale=0.5)`**: Solves steady/transient inviscid flow (`ρ ∂v/∂t + ρ (v · ∇) v + ∇p = f`, `∇·v = 0`) with optional `"body_force"` / `"f"` from `MaterialDB`.
- **`IncompressibleNavierStokesForm`**: Adds symmetric Newtonian viscous stress `∇·(2 μ ε(v))` (`ε(v) = 0.5 (∇v + ∇vᵀ)`), analytical Newton tangents, and consistent velocity inertial mass (`compute_element_mass`) for `TransientSolver`.
- **Stabilization terms**: **SUPG** ([*Brooks & Hughes, 1982*](./references.md#brooks-and-hughes-1982)) counteracts streamline advection oscillation. **PSPG** ([*Tezduyar et al., 1992*](./references.md#tezduyar-mittal-ray-and-shih-1992)) circumvents the classical **Ladyzhenskaya–Babuška–Brezzi (LBB) inf–sup compatibility condition** ([*Ladyzhenskaya, 1969*](./references.md#ladyzhenskaya-1969); [*Babuška, 1971*](./references.md#babuška-1971); [*Brezzi, 1974*](./references.md#brezzi-1974); [*Brezzi & Fortin, 1991*](./references.md#brezzi-and-fortin-1991)): standard equal-order continuous `Q1/Q1` and `P1/P1` `(v, p)` pairs fail the discrete LBB condition and exhibit spurious checkerboard pressure modes unless mixed inf–sup–stable pairs or residual-consistent pressure stabilization are introduced. **LSIC** (`lsic_scale * ρ |v| h_e (∇·v)`) damps local divergence errors in convection-dominated cells.
- **Mixed-order Taylor–Hood elements (`P2–P1`, `Q2–Q1`, `tet10–tet4`, `hex20/27–hex8`)**: On any quadratic mesh (`tri6`, `quad8`, `quad9`, `tet10`, `hex20`, `hex27`), pass `Field("p", 1, order=1)` alongside `Field("v", d)` to allocate corner-vertex linear pressure DOFs mapped through the quadratic isoparametric Jacobian. This satisfies the discrete LBB inf–sup condition ([*Brezzi & Fortin, 1991*](./references.md#brezzi-and-fortin-1991)) across all `IncompressibleEulerForm` subclasses (Navier–Stokes, MRF, non-Newtonian, LES, RANS, and LSA), allowing `stabilization=False` (or SUPG-only with `pspg_scale=0.0`) with zero PSPG artificial damping. `DOFManager.extract_field(sol, "p")` automatically interpolates corner pressures to mid-edge/center nodes for seamless ParaView VTU export.

---

## 2. Rotating Machinery — Steady MRF (`rotating.py`)

Implements the **Multiple Reference Frame (MRF)** frozen-rotor formulation ([*Luo, Issa, & Gosman, 1994*](./references.md#luo-issa-and-gosman-1994)) via an internal hook `_eval_frame_kinematics` inside `IncompressibleEulerForm` so rotating and stationary domains assemble seamlessly into one shared absolute-velocity `(v, p)` field:

`ρ ((v - u_frame) · ∇) v + ρ (Ω × v) + ∇p - ∇·(2 μ ε(v)) = f`,    `∇·v = 0`

where `u_frame = Ω × (x - center)`:
- **Frame-advection term** `ρ ((v - u_frame) · ∇) v`: transports momentum relative to the rotating frame while keeping `v` continuous across static/rotating interfaces (no sliding-mesh interpolation required).
- **Coriolis / frame-rotation term** `ρ (Ω × v)`: accounts for rotational acceleration when differentiating the absolute velocity in a rotating coordinate basis.
- **Usage & Options**: `MRFEulerForm` / `MRFNavierStokesForm(omega=..., center=(0.0, 0.0, 0.0))` accept scalar `ω_z` (2D) or 3-vector `Ω` (3D). Helper property `mrf_wf.frame_velocity` feeds `DirichletBC` directly for no-slip spinning blades/hubs. Both classes advertise `supports_transient = False` so `TransientSolver` rejects transient MRF upfront with `NotImplementedError` until sliding-mesh/non-conformal facet integration is added.

---

## 3. Generalized Newtonian / Non-Newtonian Fluids (`non_newtonian.py`)

**`NonNewtonianNavierStokesForm`** subclasses `IncompressibleNavierStokesForm` via `_eval_mu_and_tangent` to replace constant molecular viscosity with a shear-rate-dependent apparent viscosity `μ(γ̇)`, where `γ̇ = sqrt(2 ε : ε + gdot_reg²)`:

`τ = 2 μ(γ̇) ε(v)`,    analytical tangent sensitivity `dτ / d(∇v) = 2 μ ε_test + 2 (dμ/dγ̇ / γ̇) (ε : ε_test) ε`

- **`model="power_law"`** (*Ostwald–de Waele*): `μ = clip(K γ̇^(n - 1), μ_min, μ_max)` (`K = consistency`, `n = power_index`; shear-thinning `n < 1`, shear-thickening `n > 1`).
- **`model="carreau"`** ([*Carreau, 1972*](./references.md#carreau-1972); [*Yasuda, Armstrong, & Cohen, 1981*](./references.md#yasuda-armstrong-and-cohen-1981); [*Bird, Armstrong, & Hassager, 1987*](./references.md#bird-armstrong-and-hassager-1987)): `μ = μ_∞ + (μ_0 - μ_∞) [1 + (λ γ̇)^a]^((n - 1)/a)`, avoiding zero- and infinite-shear singularities.
- **`model="bingham"`** ([*Papanastasiou, 1987*](./references.md#papanastasiou-1987) regularization): `μ = μ_p + (τ_y / γ̇) (1 - exp(-m γ̇))`, smoothing ideal yield stress `τ_y` for quadratic Newton convergence.
- **Custom rheology**: Pass `viscosity_model=fn(gdot, ctx)` returning `μ` (tangent computed via central differences if derivative omitted).

---

## 4. Element-Wise 2nd-Order Tensor Transport (`tensor_transport.py`)

Models advection–relaxation of symmetric or full 2nd-order continuum tensors (e.g., extra-stress or conformation tensors `T` in differential viscoelastic models such as Oldroyd-B and Giesekus, [*Oldroyd, 1950*](./references.md#oldroyd-1950)):

`c T + (v · ∇) T + objective_rate(T, ∇v) = S`

- **Mesh DOF allocation**: `Field.tensor(name, dim, location="element", symmetric=True/False)` allocates piecewise-constant **DG0** tensor DOFs per volume element (`3` Voigt / `4` full in 2D; `6` symmetric / `9` full in 3D).
- **Factory `create_tensor_transport_forms(...)`** creates three additive forms: `TensorTransportVolumeForm` (reaction `c T`, objective rate, source `S`), `TensorUpwindInterfaceForm` (interior facet upwind jump stabilization), and `TensorBoundaryFluxForm` (weakly imposed inflow `T_in`).
- **`objective_rate` options**: `"simple"` (`0`), `"upper_convected"` (`-(∇v) T - T (∇v)ᵀ`), `"lower_convected"` (`(∇v)ᵀ T + T (∇v)`), or `"corotational"` / Jaumann (`-(W T - T W)` where `W = 0.5 (∇v - ∇vᵀ)`).

---

## 5. Hydrodynamic Linear Stability Analysis (`EigenSolver.solve_stability`)

Steady Navier–Stokes solvers can remain converged along an **unstable laminar branch** above critical Reynolds or Taylor numbers. Expanding `u(x, t) = u_0(x) + ε φ(x) exp(λ t)` around a steady base state `u_0` in `M du/dt + R(u) = 0` yields the non-symmetric differential-algebraic (DAE) generalized eigenproblem ([*Theofilis, 2011*](./references.md#theofilis-2011); [*Lehoucq, Sorensen, & Yang, 1998*](./references.md#lehoucq-sorensen-and-yang-1998)):

`(-J(u_0)) φ = λ M φ`

- **Usage**: Converge steady `u0` via `NewtonRaphsonSolver`, then call `EigenSolver(asm).solve_stability(u0, n_modes=..., bcs=..., sigmas=(0.0j, omega_est*1j))`.
- **What `EigenSolver` does internally**: Restricts to free DOFs, filters algebraic constraint rows of `M` (pressure continuity has `M_pp = 0`), shifts around user-supplied complex `sigmas` with `SuperLU`-preconditioned shift-invert Arnoldi (`scipy.sparse.linalg.eigs`) or `PETSc/SLEPc` when configured, deduplicates modes, and sorts by descending real growth rate `Re(λ)`:
  - `Re(λ_0) < 0`: all infinitesimal perturbations decay (linearly stable).
  - `Re(λ_0) = 0, Im(λ_0) ≠ 0`: **Hopf bifurcation** (oscillatory instability such as cylinder Kármán shedding at `f = Im(λ_0) / (2π)`).
  - `Re(λ_0) = 0, Im(λ_0) = 0`: **stationary cellular / pitchfork bifurcation** (e.g., 3D Taylor–Couette toroidal vortices at `Ta_c`, [*Taylor, 1923*](./references.md#taylor-1923), which require 3D `(r, θ, z)` or axisymmetric swirl rather than a flat 2D annulus).
- **Worked LSA Examples**: See [05 — Hydrodynamic Linear Stability Analysis](./examples/05_linear_stability_examples.md).

---

## 6. Turbulence Modeling — LES, Wall Laws & RANS (`turbulence.py`, `segregated.py`)

AWKT provides three modular turbulence tiers. In every case, **keep molecular `rho` and `mu` in `MaterialDB` unchanged**; the turbulence forms compute and inject subgrid or Reynolds-averaged eddy viscosity `μ_t` automatically.

### Tier A: Algebraic Large Eddy Simulation (`LESNavierStokesForm`)

`LESNavierStokesForm` subclasses `IncompressibleNavierStokesForm` (`model="smagorinsky"`, `"wale"`, or `"vreman"`) and solves filtered Navier–Stokes momentum with effective viscosity `μ_eff = μ + μ_sgs` using local grid filter width `Δ = V_elem^(1/d)`:

- **`model="smagorinsky"`** ([*Smagorinsky, 1963*](./references.md#smagorinsky-1963)):
  `μ_sgs = ρ (C_s Δ)² |S|`,  `|S| = sqrt(2 ε : ε + gdot_reg²)` (default `cs=0.17`), with **exact analytical tangent** `dμ_sgs / d(∇v)` propagated into `NewtonRaphsonSolver` / `TransientSolver`.
- **`model="wale"`** ([*Nicoud & Ducros, 1999*](./references.md#nicoud-and-ducros-1999)):
  Uses the traceless symmetric square of the velocity-gradient tensor `S^d_ij = 0.5 (g²_ij + g²_ji) - (1/d) δ_ij g²_kk` (default `cw=0.325`):
  `μ_sgs = ρ (C_w Δ)² (S^d : S^d)^(3/2) / [ (ε : ε)^(5/2) + (S^d : S^d)^(5/4) ]`
  Automatically recovers physical `O(y³)` near-wall eddy-viscosity decay without ad-hoc van Driest damping.
- **`model="vreman"`** ([*Vreman, 2004*](./references.md#vreman-2004)):
  Computes `μ_sgs = ρ C_v sqrt(B_β / α²)` from `β = Δ² (∇v)ᵀ (∇v)` (`B_β = 0.5 (tr(β)² - tr(β²))`, default `cv=0.07`), vanishing identically in laminar planar shear layers and pure rotation.

### Tier B: Wall Distance & Reichardt Wall Function (`TurbulentWallLawBCForm`)

- **Nearest-wall distance**: `make_wall_distance_callable(geometry, wall_boundaries, min_dist=...)` builds a fast `scipy.spatial.cKDTree` over all boundary vertices and facet centroids matching `wall_boundaries`, returning `d_w(x)` at arbitrary quadrature or nodal points (`compute_wall_distance` returns nodal values for ParaView export). You may pass this callable as `wall_distance=` on RANS forms OR register `"wall_distance"` / `"d_w"` inside `MaterialDB`.
- **Law-of-the-wall boundary traction (`TurbulentWallLawBCForm`)**: For coarse boundary-layer meshes that do not resolve down to `y⁺ ~ 1`, omit tangential no-slip `DirichletBC` on wall patches and add `TurbulentWallLawBCForm("v", domains=..., y_wall=..., normal_penalty=...)`. At every boundary quadrature point, it solves Reichardt's smooth `C^∞` composite law of the wall ([*Reichardt, 1951*](./references.md#reichardt-1951)) across viscous sublayer, buffer layer, and log-law layer in 6 local Newton iterations for friction velocity `u_τ`:
  `u⁺(y⁺) = (1 / κ) ln(1 + κ y⁺) + 7.8 [ 1 - exp(-y⁺ / 11) - (y⁺ / 11) exp(-y⁺ / 3) ]`,   `y⁺ = u_τ y_wall / ν`,   `u_tang = u_τ u⁺`
  - **Terms applied**: tangential shear traction `τ_w = ρ u_τ² (v_tang / |v_tang|)` resisting flow, plus optional normal penalty `normal_penalty * (v · n) n` enforcing impermeability `v · n = 0` weakly while allowing tangential slip.

### Tier C: Coupled 1- and 2-Equation RANS (`RANSNavierStokesForm`, `SpalartAllmarasForm`, `KOmegaSSTForm`)

Pair `RANSNavierStokesForm("v", "p", turb_model=...)` additively on the same `Assembler` and `DOFManager` with its corresponding turbulence transport weak-form. `RANSNavierStokesForm` evaluates `μ_eff = μ + μ_t` (using nodal turbulence fields) inside momentum viscous diffusion and SUPG/PSPG/LSIC stabilization, assembling exact cross-coupling blocks `K_{v, turb}`.

#### 1. One-Equation Spalart–Allmaras (`SpalartAllmarasForm`, `turb_model="spalart_allmaras"`)

Implements the **SA-negative** formulation ([*Spalart & Allmaras, 1992*](./references.md#spalart-and-allmaras-1992); negative extension [*Allmaras, Johnson, & Spalart, 2012*](./references.md#allmaras-johnson-and-spalart-2012)), solving for kinematic eddy-viscosity working variable `ν_tilde`:

`∂ν_tilde/∂t + v · ∇ν_tilde - ∇·[ D(χ) ∇ν_tilde ] - (c_b2 / σ) |∇ν_tilde|² = P_ν - D_ν`

- **Positive branch (`χ = ν_tilde / ν >= 0`)**:
  - **Eddy viscosity**: `μ_t = ρ ν_tilde f_v1`, `f_v1 = χ³ / (χ³ + c_v1³)` (`c_v1 = 7.1`).
  - **Diffusion**: `D = (ν + ν_tilde) / σ` (`σ = 2/3`).
  - **Advection & cross-diffusion**: `v · ∇ν_tilde` and `-(c_b2 / σ) |∇ν_tilde|²` (`c_b2 = 0.622`).
  - **Production `P_ν`**: `c_b1 S_tilde ν_tilde`, with `S_tilde = Ω + S_bar` clipped cleanly for negative `S_bar` (`S_bar = ν_tilde f_v2 / (κ² d_w²)`), where `Ω = sqrt(2 W : W)` is vorticity magnitude and `c_b1 = 0.1355`, `κ = 0.41`.
  - **Near-wall destruction `D_ν`**: `c_w1 f_w (ν_tilde / d_w)²` (`c_w1 = c_b1/κ² + (1 + c_b2)/σ`, `c_w2 = 0.3`, `c_w3 = 2.0`).
- **Negative branch (`χ < 0`, [*Allmaras, Johnson, & Spalart, 2012*](./references.md#allmaras-johnson-and-spalart-2012))**:
  Uses `D = (ν + ν_tilde f_n) / σ` with `f_n = (c_n1 + χ³) / (c_n1 - χ³)` (`c_n1 = 16.0`), `P_ν = c_b1 Ω ν_tilde`, and `D_ν = -c_w1 (ν_tilde / d_w)²`, yielding a smooth `C¹` transition across `ν_tilde = 0` (`μ_t = 0` when `ν_tilde <= 0`). This prevents non-physical blow-ups in unconstrained `NewtonRaphsonSolver` updates near sharp corners.
- **Options**: `supg=True`, `supg_scale=1.0`, `wall_distance=None`, plus `compute_element_mass` for `TransientSolver` or pseudo-time continuation.

#### 2. Two-Equation Shear-Stress Transport `k–ω SST` (`KOmegaSSTForm`, `turb_model="k_omega_sst"`)

Implements the **Shear-Stress Transport (SST)** model ([*Menter, 1994*](./references.md#menter-1994); revised [*Menter, Kuntz, & Langtry, 2003*](./references.md#menter-kuntz-and-langtry-2003)) solving for turbulent kinetic energy `k` [m²/s²] and specific dissipation rate `ω` [1/s]:

- **Eddy viscosity with Bradshaw shear-stress limiter**:
  `μ_t = ρ a₁ k / max(a₁ ω, S F₂)`  (`a₁ = 0.31`), preventing overprediction of eddy viscosity in adverse pressure gradients, where `S = sqrt(2 ε : ε)` is strain-rate magnitude and `F₂ = tanh(arg₂²)` activates in boundary layers.
- **`k` transport equation**:
  `ρ ∂k/∂t + ρ v · ∇k - ∇·[ (μ + σ_k μ_t) ∇k ] = P_k - β* ρ ω k`
  - **Production `P_k`**: `min(μ_t S², 10 β* ρ k ω)` (`β* = 0.09`, Bradshaw/stagnation cap).
  - **Dissipation**: `β* ρ ω k`.
- **`ω` transport equation**:
  `ρ ∂ω/∂t + ρ v · ∇ω - ∇·[ (μ + σ_ω μ_t) ∇ω ] = P_ω - β ρ ω² + CD_kω`
  - **Production `P_ω`**: `γ ρ min(S², P_k,cap / (ρ ν_t))` — `μ_t` is cancelled algebraically against `1 / ν_t` so `ω`-production approaches clean `γ ρ S²` without `0/0` spikes near `k = 0` walls.
  - **Destruction**: `β ρ ω²`.
  - **Blended cross-diffusion `CD_kω`**: `2 (1 - F₁) ρ σ_ω2 (∇k · ∇ω) / ω`, smoothly switching between near-wall `k–ω` (`F₁ = 1`: `σ_k1=0.85, σ_ω1=0.50, β₁=0.075, γ₁=5/9`) and free-stream `k–ε` (`F₁ = 0`: `σ_k2=1.0, σ_ω2=0.856, β₂=0.0828, γ₂=0.44`).
- **Logarithmic `ω` formulation (`log_omega=True`)**: Optionally solves for `ω_tilde = ln(ω)` instead of raw `ω` (pass `log_omega=True` consistently to `KOmegaSSTForm`, `RANSNavierStokesForm`, and `evaluate_turbulence_eddy_viscosity`, and supply `ln(ω)` values in `DirichletBC` and `u0`). Transforming the PDE via `ω = exp(ω_tilde)` guarantees positivity `ω > 0` by construction and converts the `1/y²` near-wall singularity into a smooth `-2 ln(y)` profile:
  `ρ ∂ω_tilde/∂t + ρ v · ∇ω_tilde - ∇·(D_ω ∇ω_tilde) - D_ω |∇ω_tilde|² = P_ω / ω - β ρ ω + 2 (1 - F₁) ρ σ_ω2 (∇k · ∇ω_tilde) / ω`.
- **Rotation & Curvature Correction (`curvature_correction=True`, `SST-CC`)**: Implements the Smirnov–Menter sensitization of SST to streamline curvature and system rotation ([*Spalart & Shur, 1997*](./references.md#spalart-and-shur-1997); [*Smirnov & Menter, 2009*](./references.md#smirnov-and-menter-2009)). Multiplies both `P_k` and `P_ω` by `f_r1 = max(0, min(f_rotation, cc_max_factor))` (default `cc_max_factor=1.25`), where `f_rotation = (1 + c_r1) [2 r* / (1 + r*)] [1 - c_r3 atan(c_r2 r_tilde)] - c_r1` (`c_r1=1, c_r2=2, c_r3=1`, `r* = S / Ω`, `r_tilde = 2 Ω_ik S_jk (DS_ij/Dt) / (Ω D³)`, `D² = max(S², 0.09 ω²)`). To support linear (`hex8`/`quad4`/`tet4`) as well as quadratic meshes at negligible cost, the steady material derivative `DS_ij/Dt = (v · ∇) S_ij` is evaluated via a strictly positive lumped `L²` nodal projection of `S_ij` followed by `grad_N` differentiation. Pass optional `frame_omega=(ω_x, ω_y, ω_z)` when solving in a rotating reference frame.
- **Options & Usage Notes**: `k_reg`, `omega_min`, `log_omega=False`, `curvature_correction=False`, `frame_omega=None`, `cc_max_factor=1.25`, `supg=True`, `wall_distance`. On no-slip walls, set `k = 0` (or `1e-8`) and use Menter's smooth wall relation `ω_wall = 60 ν / (β₁ d₁²)` (or `6 ν / (β₁ d₁²)` on coarser `Q1` FEM boundary layers to avoid linear-interpolation undershoot).

#### 3. Wallin–Johansson Baseline Explicit Algebraic Reynolds Stress Model (`WJBSLEARSMForm`, `turb_model="wj_bsl_earsm"`)

Implements the 3D/2D **WJ-BSL-EARSM** model ([*Wallin & Johansson, 2000*](./references.md#wallin-and-johansson-2000); Menter BSL $k$–$\omega$ [*Menter, 1994*](./references.md#menter-1994)), replacing the linear Boussinesq hypothesis with a closed-form nonlinear Reynolds stress anisotropy tensor `a(S*, Ω*)` without solving 6 extra RSM transport equations:

- **Realizable time scale**: `τ = max(1 / (β* ω), C_τ sqrt(ν / (β* k ω)))` (`β* = 0.09`, `C_τ = 6.0`).
- **Closed-form cubic solution for `N(II_S, II_Ω)`** (`c₁ = 1.8`, `c₂ = 5/9`), yielding effective eddy-viscosity coefficient `C_μ,eff = -0.5 (β₁ + II_Ω β₆)` (`μ_t,eff = ρ k τ C_μ,eff`) and symmetric trace-free extra-anisotropy tensor `a^(ex)` capturing normal-stress anisotropy, streamline curvature, swirl, and secondary flows.
- **Momentum & transport coupling**: Pair `RANSNavierStokesForm("v", "p", turb_model="wj_bsl_earsm", log_omega=True)` (which places `μ_t,eff` implicitly in the viscous/stabilization operator and adds `-∫ ρ k a^(ex) : ∇w dΩ` to the momentum residual) with `WJBSLEARSMForm("v", "k", "omega", log_omega=True)` (which uses Menter BSL constants `σ_k1 = 0.50` and exact EARSM production `P_k = -ρ k (a : S)`). Supports `frame_omega` for rotating frames and `earsm_anisotropy_scale` for optional continuation ramping.

### Segregated Solver & Postprocessing (`SegregatedCoupledSolver`, `evaluate_turbulence_eddy_viscosity`)

- **`SegregatedCoupledSolver(assembler, field_groups, backends=..., relaxations=..., pseudo_dts=..., inner_iters=..., field_bounds=..., adaptive_relaxation=..., relaxation_ramp_iters=..., warmup_groups=..., warmup_iters=...)`**: Iterates outer block Gauss–Seidel Newton steps over `field_groups` (e.g. `[("v", "p"), ("nu_tilde",)]` or `[("v", "p"), ("k",), ("omega",)]`) sharing one monolithic `Assembler`:
  - `backends`: Optional per-group linear backends matching `field_groups` (e.g., iterative `PETScBackend(ksp_type="gmres", pc_type="asm")` for `("v", "p")` paired with direct `PETScBackend(ksp_type="preonly", pc_type="lu")` for stiff wall-resolved scalar `("k",)` and `("omega",)` blocks).
  - `pseudo_dts` adds `(1 / Δt_p) M` to each block matrix, keeping `(k)` and `(ω)` M-matrices diagonally dominant when `-∂P_k/∂k < 0`.
  - `adaptive_relaxation=True`, `relaxation_ramp_iters`, and `warmup_groups`/`warmup_iters` automatically damp warm-start/BC-transition overshoots via residual backtracking, pseudo-time halving on linear-solve failure, relaxation ramping, and frozen-field warm-up sweeps.
  - `field_bounds` enforces positivity (e.g. `{"k": (1e-8, None), "omega": (1e-2, None)}`) between sweeps.
  - Commonly used as a fast startup before switching to `NewtonRaphsonSolver(..., line_search=True)` for quadratic polish.
- **`evaluate_turbulence_eddy_viscosity(model, geometry, dof_manager, solution, rho=..., mu=...)`**: Returns nodal `"eddy_viscosity"` (`μ_t`) and `"viscosity_ratio"` (`μ_t / μ`) dictionaries ready for `write_vtu`.
- **Vortex & Eddy Identification (`compute_vortex_criteria`, `vortex_criteria_from_gradient`)**: Projects the quadrature-point velocity gradient $\nabla \mathbf{v}$ to mesh nodes via AWKT's positive-weight element-$L^2$ projection (safe for all linear and quadratic 2D/3D elements) and computes local Galilean-invariant vortex criteria ready for ParaView `.vtu` export:
  - `Q`: **Q-criterion** (Hunt, Wray, & Moin, 1988) $Q = \frac{1}{2}(\|\Omega\|_F^2 - \|S\|_F^2)$ (vortex core: $Q > 0$).
  - `lambda2`: **$\lambda_2$-criterion** (Jeong & Hussain, 1995), middle eigenvalue of $S^2 + \Omega^2$ (vortex core: $\lambda_2 < 0$).
  - `delta`: **$\Delta$-criterion** (Chong, Perry, & Cantwell, 1990), cubic discriminant of the deviatoric velocity gradient $\tilde{J}$ (vortex core: $\Delta > 0$).
  - `swirling_strength` ($\lambda_{ci}$; Zhou et al., 1999), `vorticity` ($\nabla \times \mathbf{v}$), `vorticity_magnitude`, and 3D `helicity` ($\mathbf{v} \cdot \boldsymbol{\omega}$).
  - Accepts either a nodal velocity array `(n_nodes, dim)` or a global solution vector `u` + `dof_manager`.
  - Use `compute_vortex_criteria_from_vtu(vtu_path)` to append `Q`, `lambda2`, `delta`, `swirling_strength`, `vorticity`, and `helicity` directly onto an existing `.vtu` file without re-solving.
- **Finite-Time Lyapunov Exponents (`compute_ftle`, `compute_ftle_from_vtu`)**: Numba-parallel 2D/3D Lagrangian coherent structure (LCS) postprocessing supporting both **transient** velocity snapshots (`.pvd` or `(times, velocities)`) and **steady** streamline integration, forward ($T > 0$, repelling LCS) or backward ($T < 0$, attracting LCS), with adaptive **`integrator="rkf45"`** (Runge–Kutta–Fehlberg 4(5), default) or fixed-step **`"rk4"`**, and exact simplex-hash lookup on non-convex meshes. Call `compute_ftle_from_vtu("solution.vtu", T=0.5)` (or `.pvd`) to append `"FTLE"` directly onto an existing `.vtu` via `append_vtu_fields` without re-solving.
- **Worked Turbulence Examples**: See [08 — Turbulence Examples (3D WALE LES & High-Re RANS Backward-Facing Step)](./examples/08_turbulence_examples.md).

---

| [← Previous: 01 — Core Architecture](./01_toolbox_architecture.md) | [↑ Docs Index](./README.md) | [Next: 03 — Heat Transfer & Boiling →](./03_thermal_boiling_and_radiation.md) |
| --- | --- | --- |
