# 03 — Heat Transfer, Two-Phase Boiling (`CoolProp`) & Thermal Radiation

AWKT covers linear/nonlinear conduction, stabilized advection–diffusion, constant-pressure enthalpy boiling backed by **CoolProp**, fully coupled low-Mach boiling fluid flow, surface radiation, and participating-media P1 radiative transfer.

![Thermal Transport, Two-Phase CoolProp Boiling & Participating-Media P1 Radiation](./assets/03_thermal_boiling_radiation.svg)

---

## How Thermal Modules Stack in an AWKT Script (Hierarchy)

1. **Layer 1 — Material Properties (`MaterialDB`)**:
   - Standard solids/fluids define `k` (or tensor `k`), `rho`, `cp`, or field-dependent callables `k(T)`.
   - Real-fluid & two-phase properties **do live inside `MaterialDB`** via `add_coolprop_material(...)` and `add_coolprop_boiling_material(...)` (which populate `rho`, `mu`, `k`, `cp`, `h`, and phase diagnostics as functions of `(T, p)` or `(h, p)`).
   - Radiation adds optical properties `"emissivity"`, `"T_inf"` (surface radiation) or `"kappa"`, `"sigma_s"`, `"refractive_index"` (participating media) in `MaterialDB` or inline on the boundary/radiation weak forms.
2. **Layer 2 — Additive Weak Forms (`WeakForm`) & Primary Field Choice**:
   - Single-phase heat transfer solves for temperature `T` (`DiffusionForm`, `ConvectionDiffusionForm`, `ThermalRadiationBCForm`, `RobinBCForm`, `NeumannFluxForm`).
   - Constant-pressure phase change switches the energy field to **specific enthalpy `h`** (`EnthalpyTransportForm` or `LowMachBoilingFlowForm` on `(v, p, h)`), avoiding the infinite specific-heat singularity `c_p → ∞` inside the liquid–vapor saturation dome.
   - Participating-media radiation couples `(rad_field, temp_field)` = `(G, T)` via `P1RadiationForm` + `MarshakRadiationBCForm`, stacking additively onto the conduction/convection form on `T`.
3. **Layer 3 — Solvers (`awkt.solvers`)**:
   - Linear conduction/advection: `LinearStaticSolver` or `TransientSolver`.
   - Nonlinear `k(T)`, radiation `T⁴`, or two-phase boiling `h`: `NewtonRaphsonSolver(..., line_search=True)`.

---

## 1. Conduction & Convection–Diffusion (`diffusion.py`, `boundary.py`)

- **`DiffusionForm`**: `-∇·(k(T) ∇T) = Q` supporting scalar, field-dependent (`k(T)`), or anisotropic 2nd-order tensor conductivity `k`, plus inertial thermal capacity mass matrix `ρ c_p ∂T/∂t` via `compute_element_mass`.
- **`ConvectionDiffusionForm`**: `ρ ∂T/∂t + c T + v · ∇T - ∇·(k ∇T) = Q` with **SUPG stabilization** (`supg=True`, [*Brooks & Hughes, 1982*](./references.md#brooks-and-hughes-1982)) for advection-dominated flows (`Pe > 1`).
- **Thermal Boundary Forms**: `DirichletBC` (fixed `T`), `NeumannFluxForm` (prescribed inward flux `q_n`), and `RobinBCForm` (convective heat loss `-k ∇T · n = h_conv (T - T_∞)`).

---

## 2. Real Fluids & Two-Phase Boiling with `CoolProp` (`coolprop.py`, `thermal_flow.py`)

AWKT's thermodynamic backend builds on **CoolProp** ([*Bell, Wronski, Quoilin, & Lemort, 2014*](./references.md#bell-wronski-quoilin-and-lemort-2014)), querying Helmholtz-energy equations of state (`CoolProp.PropsSI`, e.g., `HEOS::Water`) through `MaterialDB`:

- **`MaterialDB.add_coolprop_material(name, fluid, ...)`**: Registers single-phase state-dependent properties (`rho`, `mu`, `k`, `cp`, `h`, `Pr`, etc.) in `(T, P)` space.
- **`MaterialDB.add_coolprop_boiling_material(name, fluid, pres_field=..., enthalpic_field="h", enthalpy_smoothing=..., mode="optimized")`**: Evaluates `(H, P)` space across subcooled liquid (`h < h_f`), two-phase liquid–vapor mixture (`h_f <= h <= h_g`, thermodynamic quality `x = (h - h_f) / (h_g - h_f)`), and superheated vapor (`h > h_g`).
  - Inside the two-phase dome, transport properties (`k`, `μ`, `c_p`) blend smoothly between saturated liquid `(Q=0)` and saturated vapor `(Q=1)` states, with optional `enthalpy_smoothing` (`tanh`/Hermite window around `h_f` and `h_g`) so nonlinear derivatives remain continuous across phase boundaries.
- **`EnthalpyTransportForm(enth_field="h", mass_flux=...)`** (fixed prescribed mass flux `G = ρ v`):
  `∇·(G h) - ∇·(α_h(h, p) ∇h) = Q`,    `α_h = k / c_p`
  - **Advective enthalpy flux** `G · ∇h` (or `∇·(G h)`): transports sensible + latent energy downstream.
  - **Effective enthalpy diffusion** `-∇·(α_h ∇h)`: recovers Fourier conduction `-∇·(k ∇T)` via `dh = c_p dT` away from saturation, stabilized by **SUPG** (`supg=True`).
- **`LowMachBoilingFlowForm(vel_field="v", pres_field="p", enth_field="h", ...)`**: Fully coupled steady low-Mach boiling flow + enthalpy balance ([*Majda & Sethian, 1985*](./references.md#majda-and-sethian-1985) zero-Mach variable-density formulation; acoustic pressure waves filtered out):
  - **Momentum**: `ρ(h, p) (v · ∇) v + ∇p - ∇·(2 μ(h, p) ε(v)) = f`
  - **Variable-density continuity**: `∇·(ρ(h, p) v) = ρ (∇·v) + (dρ/dh) (v · ∇h) = 0` — expansion source `(dρ/dh)(v · ∇h)` accelerates vapor directly as boiling density drops (`~1600×` for atmospheric water).
  - **Enthalpy transport**: `ρ(h, p) (v · ∇h) - ∇·(α_h(h, p) ∇h) = Q`
  with SUPG/PSPG/LSIC stabilization and consistent `d²ρ/dh²` Newton sensitivity across the boiling front.
- **`evaluate_boiling_diagnostics(...)`**: Postprocesses nodal `temperature`, `density`, `quality`, and discrete `phase` (`0 = liquid`, `1 = two-phase`, `2 = vapor`) for ParaView visualization.

### Evaluation Modes: `mode="optimized"` (Default) vs. `mode="verbose"`

| Aspect | `mode="optimized"` (Default) | `mode="verbose"` |
| --- | --- | --- |
| **`CoolProp` lookup strategy** | Lazily samples `(H, P)` bounds once and caches a `scipy.interpolate.PchipInterpolator` (1D isobaric when pressure span `<= 0.5%`, clustered around `h_f` and `h_g`) or 2D `RegularGridInterpolator`. | Direct vectorized `PropsSI` calls on every quadrature-point batch `(E * Q,)` with no caching. |
| **Weak-form derivatives** | Skips unused `k` pre-evaluation, skips Jacobian-only derivatives during residual-only line-search checks, and uses 1-sided forward FD for transport sensitivities while keeping central 2nd-order `d²ρ/dh²` for Newton convergence. | Central 2nd-order FD (`h ± step`) on every Jacobian & residual pass. |
| **Tradeoff** | Typically **100×–185× faster** while matching `"verbose"` within `~0.1%`. | Zero interpolation error; exact Helmholtz EOS at every quadrature point. |

---

## 3. Thermal Radiation (`radiation.py`)

AWKT implements surface-to-ambient radiation and participating-media diffusive radiation ([*Modest, 2013*](./references.md#modest-2013); [*Howell, Mengüç, Daun, & Siegel, 2021*](./references.md#howell-mengüç-daun-and-siegel-2021)):

### Surface Radiation (`ThermalRadiationBCForm`)

Applies the grey diffuse Stefan–Boltzmann emission/absorption law (`σ_SB = 5.670374419e-8 W/(m²·K⁴)`) on exterior boundary patches:

`-k ∇T · n = ε σ_SB (T⁴ - T_∞⁴)`

- Contributes boundary residual `+∫_Γ ε σ_SB (T⁴ - T_∞⁴) N_a dΓ` and exact Newton tangent `+∫_Γ 4 ε σ_SB T³ N_a N_b dΓ`.
- Options `emissivity` (`ε`) and `t_inf` (`T_∞` [K]) can be passed directly or read from `MaterialDB` (`"emissivity"`, `"T_inf"`).

### Participating Media P1 Approximation (`P1RadiationForm`, `MarshakRadiationBCForm`)

For emitting–absorbing–scattering media (hot gas, combustion chambers, glass/ceramics) where optical thickness `τ = (κ + σ_s) L` is moderate to large (`τ >= ~1`), the **P1 spherical-harmonics approximation** ([*Jeans, 1917*](./references.md#jeans-1917); [*Modest, 2013*](./references.md#modest-2013)) closes the radiative transfer equation using incident radiation `G(x) = ∫_{4π} I(x, s) dΩ` [W/m²]:

`-∇·(D_rad ∇G) + κ (G - 4 n² σ_SB T⁴) = 0`,     `D_rad = 1 / [ 3 (κ + σ_s) ]`

- **Radiative diffusion `-∇·(D_rad ∇G)`**: models photon diffusion across mean free path `1 / (κ + σ_s)` (`κ` = absorption coefficient, `σ_s` = scattering coefficient [1/m], `n` = refractive index).
- **Emission/absorption balance `κ (G - 4 n² σ_SB T⁴)`**: `G` equation balances absorbed vs. emitted radiant energy, while adding the exact opposite radiative heat flux source `+κ (4 n² σ_SB T⁴ - G)` into `temp_field` (composes additively with `DiffusionForm` or `ConvectionDiffusionForm`).
- **`MarshakRadiationBCForm`**: Boundary closure ([*Marshak, 1947*](./references.md#marshak-1947)) relating radiative flux to wall temperature `T_w` and emissivity `ε`:
  `-D_rad ∇G · n = [ ε / (2 (2 - ε)) ] (G - 4 n² σ_SB T⁴)`
- **Current scope**: Surface-to-ambient and P1 participating media are supported; vacuum surface-to-surface view-factor radiosity is out of scope for element-local sparse assembly.

---

| [← Previous: 02 — Fluid Dynamics](./02_fluid_dynamics.md) | [↑ Docs Index](./README.md) | [Next: 04 — Solid Mechanics & Structures →](./04_solid_mechanics_and_structures.md) |
| --- | --- | --- |
