# Heated 2D Pipe: Single-Phase Convection–Diffusion to CoolProp Boiling

## Engineering Background

Boiler tubes, nuclear fuel channels, and heat-exchanger evaporators heat subcooled liquid past saturation into a two-phase steam–water mixture and eventually superheated vapor. Because water's density drops by more than three orders of magnitude across the 1 atm boiling dome while temperature stays pinned at `T_sat = 373.15 K`, standard temperature-based constant-property models break down once boiling begins. This three-step progression builds from single-phase scalar convection–diffusion up to a coupled low-Mach variable-density Navier–Stokes boiling solver ([*Majda & Sethian, 1985*](../references.md#majda-and-sethian-1985)) backed by real `Water` equations of state from `CoolProp` ([*Bell, Wronski, Quoilin, & Lemort, 2014*](../references.md#bell-wronski-quoilin-and-lemort-2014)).

![Heated 2D pipe progression schematic showing subcooled, boiling, and superheated vapor zones](../../assets/heated_pipe_boiling_schematic.svg)

This progression showcases AWKT thermal and thermo-fluid transport on **the exact same 2D straight rectangular pipe** (`[0, 2.0] x [0, 0.1]` m, structured `quad4` mesh built by `build_heated_pipe_mesh` in [`pipe_convection_diffusion.py`](../../examples/pipe_convection_diffusion.py)) subjected to a sinusoidal wall heat flux `q''(x) = q_0 sin²(π x / L)` along `bottom` and `top`:

1. [`pipe_convection_diffusion.py`](../../examples/pipe_convection_diffusion.py) — **Single-Phase Convection–Diffusion with Constant Properties** (`ConvectionDiffusionForm`, thermal solve only on a known velocity field).
2. [`pipe_boiling_enthalpy.py`](../../examples/pipe_boiling_enthalpy.py) — **Boiling Enthalpy Transport with Prescribed Mass Flux** (`EnthalpyTransportForm`, thermal solve only on a known uniform mass flux, with variable `CoolProp` phase-change properties).
3. [`pipe_boiling_coupled.py`](../../examples/pipe_boiling_coupled.py) — **Coupled Low-Mach Navier–Stokes Boiling Flow** (`LowMachBoilingFlowForm`, coupled fluid/thermal `(v, p, h)` solve with variable `CoolProp` properties).

| Model | Solved Unknowns | Governing Physics (`WeakForm`) | Flow / Velocity Specification | Material Properties |
| --- | --- | --- | --- | --- |
| 1. Single-phase convection–diffusion | `T` | Steady scalar convection–diffusion (`ConvectionDiffusionForm`) | **Known everywhere**: fixed parabolic `v(y)` | Constant liquid water (`MaterialDB.with_defaults`) |
| 2. Boiling enthalpy transport | `h` | Nonlinear enthalpy convection–diffusion (`EnthalpyTransportForm`) | **Known everywhere**: uniform plug mass flux `G = ρ v` (`v_x` varies as `1/ρ`) | Variable two-phase `Water` from `CoolProp` |
| 3. Coupled low-Mach boiling flow | `(v, p, h)` | Full steady variable-density Navier–Stokes + enthalpy energy (`LowMachBoilingFlowForm`) | **Known at boundaries**: parabolic inlet `v`, no-slip walls; internal `v, p` solved | Variable two-phase `Water` (`ρ, μ, k, c_p` from `CoolProp`) |

---

## Shared Geometry (`[0, 2.0] x [0, 0.1]` m)

All three examples reuse `build_heated_pipe_mesh(length=2.0, height=0.1, nx=..., ny=...)`:

- **Volume block**: `"fluid"` (`quad4` bilinear elements)
- **Boundaries**: `"inlet"` (`x = 0`), `"outlet"` (`x = 2.0`), `"bottom"` (`y = 0`), `"top"` (`y = 0.1`)

---

## Flow Knowledge & Low-Reynolds Modeling Note

- **Known flow vs. coupled Navier–Stokes**: Models **1** and **2** do not solve momentum or pressure—they solve only thermal convection–diffusion using a known, prescribed flow field across the pipe (parabolic velocity `v(y)` in Model 1; uniform plug mass flux `G = (10.0, 0.0) kg/(m²·s)` in Model 2). Model **3** is a **coupled fluid/thermal Navier–Stokes formulation**, not pure convection–diffusion: only the inlet velocity profile and no-slip walls are prescribed, while the internal velocity `v` and pressure `p` are solved jointly with enthalpy `h`.
- **Phase-change dependence of the low-Reynolds assumption**: None of the three weak forms include turbulence closure; Model 3 uses a laminar Newtonian viscous stress term (`2 μ ε(v)`). While the liquid inlet is specified at low flow speed (`U_mean = 0.015 m/s`), maintaining a low/laminar Reynolds regime throughout the pipe depends strongly on phase change: across boiling and superheating, density `ρ(h, p)` drops by orders of magnitude, dynamic viscosity `μ(h, p)` drops by more than an order of magnitude, and local velocity `|v|` rises from expansion, shifting the local Reynolds number `Re = ρ |v| D_h / μ` along the channel.

---

## 1. Single-Phase Convection–Diffusion with Constant Properties (`pipe_convection_diffusion.py`)

Solves the steady linear temperature equation without phase change using constant liquid water properties from `MaterialDB.with_defaults(["water"])`:

- **PDE**: `-∇·(α_th ∇T) + v · ∇T = 0`, where `α_th = k / (ρ c_p)` is constant thermal diffusivity (`m²/s`) and `v(y)` is the known, fixed laminar parabolic velocity profile (`U_mean = 0.02 m/s`, `U_max = 0.03 m/s`).
- **Stabilization**: `ConvectionDiffusionForm("T", domains=("fluid",), supg=True)` adds streamline-upwind Petrov–Galerkin (SUPG) stabilization for advection-dominated pipe flow.
- **Boundary conditions**: `T = 300.0 K` on `"inlet"` and inward sinusoidal flux `q''(x) / (ρ c_p)` with `q_0 = 4.0e3 W/m²` on `"bottom"` and `"top"`.

```bash
PYTHONPATH=.:src python examples/pipe_convection_diffusion.py
```

Observed output (`80 x 12` mesh, linear static solve):
- `Single-phase pipe T range: [298.95, 342.85] K` (strictly subcooled liquid `< 373.15 K`)
- Writes `examples/results/pipe_convection_diffusion/pipe_convection_diffusion.vtu` (`temperature`).

---

## 2. Boiling Enthalpy Transport with Prescribed Mass Flux (`pipe_boiling_enthalpy.py`)

Temperature cannot serve as the primary unknown through a constant-pressure boiling zone because `T = T_sat` remains flat across the two-phase dome (`h_f <= h <= h_g`) while latent heat enters the fluid. Using **specific enthalpy `h`** (`J/kg`) as the primary field gives a single monotone thermodynamic coordinate spanning subcooled liquid (`phase = 0`), two-phase mixture (`phase = 1`, vapor quality `x = (h - h_f)/(h_g - h_f)`), and superheated vapor (`phase = 2`).

- **PDE**: `G · ∇h - ∇·(α_h(h) ∇h) = 0`, where `G = ρ v` is a **known, uniform plug mass flux** `(10.0, 0.0) kg/(m²·s)` prescribed across the domain and `α_h = max(k(h) / c_p(h), min_diffusivity)` with `min_diffusivity = 1e-2`.
- **Two-phase CoolProp material**: `MaterialDB.add_coolprop_boiling_material(fluid="Water", ...)` uses `two_phase_coolprop_property`, which queries `PropsSI` directly in `(H, P)` space where single-phase and automatically blends saturated liquid (`Q=0`) and saturated vapor (`Q=1`) transport properties inside the dome where CoolProp does not support `(H, P)` lookups for `k`, `mu`, and `cp`.
- **Boundary conditions**: `h = 3.01e5 J/kg` (`~72 °C` subcooled water at `1 atm`) on `"inlet"` and sinusoidal heat flux `q''(x) = q_0 sin²(π x / L)` (`q_0 = 1.5e6 W/m²`) on `"bottom"` and `"top"`.

```bash
PYTHONPATH=.:src .venv/bin/python examples/pipe_boiling_enthalpy.py
```

Observed output (`80 x 12` mesh, CoolProp 8.1.0 `Water` at `1 atm`):
- Converges in 1 Newton step (`||R|| = 1.164e-09`)
- `Enthalpy range: [3.010e+05, 4.805e+06] J/kg`
- `Temperature range: [345.03, 1338.25] K`
- `Vapor quality: [0.000, 1.000]` (spans phases `0`, `1`, and `2`)
- Post-computed velocity `v_x = G_x / ρ(h)` reaches `60.953 m/s` from steam density reduction under the uniform mass flux
- Exports `enthalpy`, `velocity`, `temperature`, `density`, `quality`, and `phase` via `evaluate_boiling_diagnostics` to `examples/results/pipe_boiling_enthalpy/pipe_boiling_enthalpy.vtu`.

---

## 3. Coupled Low-Mach Navier–Stokes Boiling Flow (`pipe_boiling_coupled.py`)

Model 3 replaces the prescribed interior flow assumption with a **fully coupled low-Mach Navier–Stokes + enthalpy energy weak form** (`LowMachBoilingFlowForm(vel_field="v", pres_field="p", enthalpy_field="h", ...)`), so density reduction across boiling self-consistently drives velocity acceleration and pressure drop:

- **Momentum**: `ρ(h, p) (v · ∇) v + ∇p - ∇·(2 μ(h, p) ε(v)) = 0`
- **Variable-density low-Mach continuity**: `∇·(ρ(h, p) v) = ρ (∇·v) + (dρ/dh) (v · ∇h) = 0`
- **Enthalpy convection–diffusion**: `ρ(h, p) (v · ∇h) - ∇·(α_h(h, p) ∇h) = 0`
- **Stabilization & Jacobian**: SUPG, PSPG, LSIC, and energy-SUPG terms plus coupled Newton tangent blocks (`K_vp`, `K_vh`, `K_pv`, `K_ph`, `K_hv`, `K_hh`) computed from `drho/dh`, `d²rho/dh²`, `dmu/dh`, and `dalpha_h/dh`.
- **Two key numerical ingredients**:
  1. **Gauge-to-absolute pressure mapping**: `p` is solved as gauge pressure (`p = 0` at `outlet`) while `pressure_offset = 101325.0` shifts CoolProp lookups to `1 atm` absolute pressure.
  2. **Smooth boiling-onset regularization**: homogeneous equilibrium `ρ(h)` has a steep derivative jump at `h = h_f` (`dρ/dh` jumps from `0` to `~ -0.68 kg²/(m³·J)` at 1 atm). Setting `enthalpy_smoothing = 1.5e4` J/kg (`~0.6%` of water's latent heat) applies a C-infinity softplus regularization across saturation boundaries while leaving diagnostic `quality`, `temperature`, and `phase` exact.
- **Boundary conditions & continuation**: Known parabolic liquid inflow (`U_mean = 0.015 m/s`, `U_max = 0.0225 m/s`, `h_in = 4.05e5 J/kg`) on `"inlet"`, no-slip `v = (0, 0)` on `"bottom"` and `"top"`, gauge `p = 0 Pa` on `"outlet"`, and 2-stage sinusoidal wall heat flux continuation (`q_0 = 2.5e5 → 4.5e5 W/m²`).

```bash
PYTHONPATH=.:src .venv/bin/python examples/pipe_boiling_coupled.py
```

Observed output (`60 x 10` mesh, CoolProp 8.1.0 `Water` at `1 atm`):
- Stage 1 (`q_0 = 2.5e5 W/m²`): converges in 6 Newton iterations (`||R|| = 1.454e-04`)
- Stage 2 (`q_0 = 4.5e5 W/m²`): converges in 4 Newton iterations (`||R|| = 1.924e-03`)
- `Enthalpy range: [4.050e+05, 3.537e+06] J/kg`
- `Temperature range: [369.77, 795.95] K`
- `Vapor quality: [0.000, 1.000]` (spans subcooled liquid `0`, two-phase boiling `1`, and vapor `2`)
- `Velocity range: [0.0000, 13.8851] m/s` (internal flow accelerates strongly downstream of boiling onset relative to the `0.0225 m/s` peak inlet speed)
- `Pressure drop: 35.900 Pa`
- Exports `velocity`, `pressure`, `enthalpy`, `temperature`, `density`, `quality`, and `phase` to `examples/results/pipe_boiling_coupled/pipe_boiling_coupled.vtu`.

---

## Performance Note: `mode="optimized"` (Default) vs. `mode="verbose"`

By default (`mode="optimized"`), `add_coolprop_boiling_material`, `EnthalpyTransportForm`, and `LowMachBoilingFlowForm` use lazy PCHIP/bilinear property table caching and trimmed weak-form derivative passes (skipping Jacobian-only sensitivities on residual checks and using forward differences on secondary transport derivatives while keeping central `d²rho/dh²` for Newton convergence).

Passing `mode="verbose"` restores direct per-batch `CoolProp.PropsSI` calls and full central finite-difference property derivatives on every quadrature batch — exact against CoolProp's `HEOS` `(H, P) → (T, ρ)` flash solver at every point, at substantially higher runtime. Side-by-side timings observed with CoolProp 8.1.0 `Water` at `1 atm`:

| Benchmark (`examples/`) | `mode="optimized"` (Default) | `mode="verbose"` | Agreement (`opt` vs `verbose`) |
| --- | --- | --- | --- |
| **Model 2 (`pipe_boiling_enthalpy.py`, `80 x 12`)** | `0.22 s` (**~102× faster**) | `22.17 s` (`H_max = 4.8052e+06 J/kg`, `T_max = 1338.25 K`) | `H_max = 4.8052e+06 J/kg`, `T_max = 1338.25 K` |
| **Model 3 (`pipe_boiling_coupled.py`, `60 x 10`)** | `2.25 s` (**~187× faster**) | `420.11 s` (`7m 0s`, `T_max = 796.57 K`, `V_max = 13.9106 m/s`, `ΔP = 35.862 Pa`) | `T_max = 797.13 K`, `V_max = 13.9184 m/s`, `ΔP = 35.872 Pa` (`< 0.1%` diff) |

Pass `mode="verbose"` explicitly if you want zero table interpolation and full pointwise `PropsSI` checks for verification.

---

## Visualizing Boiling & Phase Change in ParaView

1. Open the exported `.vtu` file and click **Apply**.
2. Color by `phase` to inspect subcooled liquid (`0`), the two-phase boiling region (`1`), and dry vapor (`2`).
3. Add **Contour** filters on `phase` or `quality` (`x = 0.01`, `0.5`, `0.99`) to trace the boiling incipience and dryout fronts along the heated walls.
4. Color or warp/glyph by `velocity` alongside `density` to observe steam acceleration downstream of boiling in Model 3.

---

| [← Previous: 02 — Coupled Thermo-Elastic Plate](./02_example_thermoelastic_plate.md) | [↑ Examples Index](./README.md) | [Next: 04 — Navier–Stokes Examples →](./04_navier_stokes_examples.md) |
| --- | --- | --- |
