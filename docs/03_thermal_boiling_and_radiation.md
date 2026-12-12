# 03 — Heat Transfer, Two-Phase Boiling (`CoolProp`) & Thermal Radiation

AWKT covers linear/nonlinear conduction, stabilized advection–diffusion, constant-pressure enthalpy boiling with `CoolProp`, fully coupled low-Mach boiling fluid flow, and boundary/participating-media thermal radiation.

---

## 1. Conduction & Convection–Diffusion (`diffusion.py`, `boundary.py`)

- **`DiffusionForm`**: Linear and field-dependent nonlinear heat conduction `-∇·(k(T) ∇T) = Q` (isotropic scalar `k` or anisotropic tensor `k`, plus consistent thermal capacity mass matrix `ρ c_p`).
- **`ConvectionDiffusionForm`**: Steady/transient advection–diffusion `-∇·(k ∇T) + v · ∇T + c T = Q` with optional **SUPG stabilization** (`supg=True`) for high-Péclet flows.
- **Boundary Conditions**: `DirichletBC` (fixed temperature), `NeumannFluxForm` (prescribed inward heat flux), and `RobinBCForm` (convective cooling `h (T - T_∞)`).

---

## 2. Two-Phase Boiling with `CoolProp` (`thermal_flow.py`, `coolprop.py`)

At constant pressure, temperature remains constant (`T = T_sat`) inside the liquid–vapor saturation dome, so AWKT uses **specific enthalpy `h`** (`J/kg`) as the primary field variable:

- **`MaterialDB.add_coolprop_boiling_material(...)`**: Queries `CoolProp.PropsSI` in `(H, P)` space cleanly across subcooled liquid (`phase = 0`), two-phase mixture (`phase = 1`, `quality x = (h - h_f)/(h_g - h_f)`), and superheated vapor (`phase = 2`), automatically blending saturated `(Q=0, Q=1)` transport properties (`k`, `mu`, `cp`) inside the dome and supporting `enthalpy_smoothing` for `C^∞` saturation crossings.
- **`EnthalpyTransportForm`**: Solves nonlinear enthalpy transport `G · ∇h - ∇·(α_h(h, p) ∇h) = Q` (`α_h = k / c_p`) on a prescribed mass flux `G = ρ v` with SUPG stabilization.
- **`LowMachBoilingFlowForm`**: Solves the fully coupled steady low-Mach Navier–Stokes + enthalpy system `(v, p, h)`:
  - `ρ(h, p) (v · ∇) v + ∇p - ∇·(2 μ(h, p) ε(v)) = f`
  - `∇·(ρ(h, p) v) = ρ (∇·v) + (dρ/dh) (v · ∇h) = 0`
  - `ρ(h, p) (v · ∇h) - ∇·(α_h(h, p) ∇h) = Q`
  capturing large liquid-to-vapor density drops and expansion-driven flow acceleration.
- **`evaluate_boiling_diagnostics`**: Recovers `temperature`, `density`, `quality`, and `phase` arrays for ParaView export.

### Evaluation Modes: `mode="optimized"` (Default) vs. `mode="verbose"`

Both the `CoolProp` material helpers (`add_coolprop_material`, `add_coolprop_boiling_material`, `two_phase_coolprop_property`, `coolprop_property`) and the boiling weak forms (`EnthalpyTransportForm`, `LowMachBoilingFlowForm`) expose a `mode` keyword defaulting to **`"optimized"`**:

| Aspect | `mode="optimized"` (Default) | `mode="verbose"` |
| --- | --- | --- |
| **`CoolProp` lookup strategy** | Caches a lazy `scipy.interpolate.PchipInterpolator` (1D when pressure span `<= 0.5%`, clustered around `h_f` / `h_g`) or 2D bilinear `RegularGridInterpolator` table built once over observed state bounds, plus fast saturation lookups. | Direct vectorized `PropsSI` calls on every quadrature-point batch `(E * Q,)` with no caching or interpolation. |
| **Weak-form derivatives (`thermal_flow.py`)** | Skips unused `k` pre-evaluation, skips Jacobian-only derivatives (`dmu/dh`, `d²rho/dh²`, `dalpha_h/dh`) during residual-only line-search passes, and uses 1-sided forward differences (`h + step`) for `dT/dh`, `dmu/dh`, `dalpha_h/dh` (retaining central `d²rho/dh²` during Jacobian assembly so Newton stays quadratic across steep `~1600×` boiling density drops). | Central 2nd-order finite differences (`h ± step`) on every Jacobian & residual pass (`drho/dh`, `d²rho/dh²`, `dmu/dh`, `dT/dh`, `dalpha_h/dh`). |
| **Accuracy vs. Speed** | Typically **100×–185× faster** on coupled `Water` boiling pipes while matching `"verbose"` within **`~0.1%`**, trading exact per-point `PropsSI` evaluation for smooth table interpolation and `O(step)` forward FD on transport sensitivities. | Zero tabulation/spline error; exact `CoolProp` EOS at every point, at the cost of hundreds of `(H, P)` Helmholtz inversions per Newton step. |

> **Selecting full EOS fidelity**: Pass `mode="verbose"` to `MaterialDB.add_coolprop_*` and `EnthalpyTransportForm` / `LowMachBoilingFlowForm` when benchmarking, validating novel fluids/operating pressures, or comparing directly against exact pointwise `PropsSI` evaluations.

---

## 3. Thermal Radiation (`radiation.py`)

- **`ThermalRadiationBCForm`**: Nonlinear Stefan–Boltzmann grey-surface radiation boundary flux `ε σ_SB (T⁴ - T_∞⁴)` with exact `4 ε σ_SB T³` Newton tangent (`STEFAN_BOLTZMANN = 5.670374419e-8` W/(m²·K⁴)).
- **`P1RadiationForm` & `MarshakRadiationBCForm`**: Coupled P1 participating-media radiative transfer on `(rad_field, temp_field)`:
  - `-∇·(D_rad ∇G) + κ (G - 4 n² σ_SB T⁴) = 0`, `D_rad = 1 / (3 (κ + σ_s))`
  - Additive radiative heat source/sink `+κ (4 n² σ_SB T⁴ - G)` on `temp_field` (composes directly with `DiffusionForm`, `ConvectionDiffusionForm`, etc.).
  - Marshak wall BC (`-D_rad ∇G · n = [ε / (2(2 - ε))] (G - 4 n² σ_SB T⁴)`).
- **Current scope**: Surface-to-ambient radiation and P1 participating media are supported; enclosure surface-to-surface view-factor radiosity (which requires ray-traced visibility and dense surface-coupling matrices) is out of scope for element-local sparse assembly.

---

| [← Previous: 02 — Fluid Dynamics](./02_fluid_dynamics.md) | [↑ Docs Index](./README.md) | [Next: 04 — Solid Mechanics & Structures →](./04_solid_mechanics_and_structures.md) |
| --- | --- | --- |
