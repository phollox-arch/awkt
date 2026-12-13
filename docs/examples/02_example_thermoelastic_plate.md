# Example: Coupled Thermo-Elastic Plate (`thermoelastic_plate.py`)

This example demonstrates a monolithic nonlinear coupled thermo-elasticity simulation on a bonded two-material 2D plate using [`examples/thermoelastic_plate.py`](../../examples/thermoelastic_plate.py).

## Engineering Background

Dissimilar-metal joints—such as steel structural supports bonded to high-conductivity aluminum heat spreaders or electronic power-module substrates—experience both non-uniform temperature fields and differential thermal expansion (`α_Al ≈ 1.9 α_steel`). When one side generates strong volumetric heat while the opposite face is clamped and cooled, thermal strain mismatch drives bending and shear stresses across the material interface. Solving heat conduction and linear elasticity monolithically ([*Belytschko, Liu, & Moran, 2000*](../references.md#belytschko-liu-and-moran-2000); [*Hughes, 2000*](../references.md#hughes-2000)) captures the temperature-dependent conductivity `k(T)` and exact `u–T` Newton coupling in a single solve.

![Bonded bi-material thermo-elastic plate schematic](../../assets/thermoelastic_plate_schematic.svg)

## Geometry & Mesh

`build_two_domain_plate(nx=16, ny=8)` generates a structured `quad4` mesh on `[0, 2] x [0, 1]` m divided into two physical domains and four boundary groups:

| Physical Group | Type | Region |
| --- | --- | --- |
| `left_steel` | 2D domain | `[0, 1] x [0, 1]` m |
| `right_alum` | 2D domain | `[1, 2] x [0, 1]` m |
| `left` | 1D boundary | `x = 0` m |
| `right` | 1D boundary | `x = 2` m |
| `bottom` | 1D boundary | `y = 0` m |
| `top` | 1D boundary | `y = 1` m |

## Materials

Materials are bound to `(domain, weak_form)` pairs in `MaterialDB`:

| Material | Assigned Domain | `E` (Pa) | `nu` | `alpha` (1/K) | `T_ref` (K) | `k` (W/(m·K)) | `Q` (W/m³) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `steel` | `left_steel` | `210e9` | `0.30` | `1.2e-5` | `300.0` | `45.0 + 0.02 * (T - 300.0)` | `0.0` |
| `aluminum` | `right_alum` | `70e9` | `0.33` | `2.3e-5` | `300.0` | `200.0` | `5e5` |

Note that `steel` introduces nonlinearity through temperature-dependent thermal conductivity `k(T)`, while `aluminum` includes a strong volumetric heat source `Q = 5e5` W/m³ (500 kW per meter of out-of-plane depth over the `1 m x 1 m` region).

## Weak Forms & Boundary Conditions

- **Domain physics**: `ThermoElasticityForm("u", "T", domains=("left_steel", "right_alum"), plane_stress=True)` couples plane-stress mechanical equilibrium (with thermal strain `eps_th = alpha * (T - T_ref) * I`) and steady heat conduction `-div(k grad(T)) = Q`.
- **Boundary conditions**:
  - `left` (`x = 0`): clamped displacement `u = (0, 0)` m and fixed temperature `T = 350.0` K (`DirichletBC`).
  - `right` (`x = 2`) & `top` (`y = 1`): convective cooling via `RobinBCForm` with `h = 500.0` W/(m²·K) and `u_inf = 300.0` K; mechanically traction-free.
  - `bottom` (`y = 0`): no boundary form assigned, so it is thermally insulated (`dT/dy = 0`) and traction-free.

## Running & Expected Output

```bash
python examples/thermoelastic_plate.py
```

`NewtonRaphsonSolver` converges in 3 iterations (starting from `T = 300 K` initial guess):

- **Temperature range**: `[329.16, 1299.96] K`
  - **Hot spot (~1300 K)**: located along the insulated `bottom` edge of `right_alum`, where the `5e5` W/m³ volumetric heat source must conduct upward/outward to the `top` and `right` convective faces (`558–762 K` on those surfaces) and leftward into the steel.
  - **Cool spot (~329 K)**: located near the top-left of `left_steel`, where `u_inf = 300 K` convective cooling along `top` pulls the unheated steel below the `350 K` left boundary.
- **Max displacement magnitude**: `~2.974e-02 m`
- **Output file**: writes `examples/results/thermoelastic_plate/thermoelastic_plate.vtu` with point fields `displacement` and `temperature` (and `physical_tag` cell data) for inspection in ParaView.

---

| [← Previous: 01 — How to Run AWKT](./01_running_awkt.md) | [↑ Examples Index](./README.md) | [Next: 03 — Heated 2D Pipe & CoolProp Boiling →](./03_heated_pipe_convection_and_boiling.md) |
| --- | --- | --- |
