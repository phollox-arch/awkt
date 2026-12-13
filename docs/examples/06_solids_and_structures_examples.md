# Examples: Solid Mechanics Stress Analysis, Structural Pipes & Shells

1. [`bracket_stress_analysis.py`](../../examples/bracket_stress_analysis.py) — 2D plane-stress plate bending with Cauchy, principal, and von Mises stress recovery (`compute_stress_strain`).
2. [`beam_pipe_shell_structures.py`](../../examples/beam_pipe_shell_structures.py) — 3D pressurized circular pipe (`PipeStructuralForm`) and 3D aluminum plate (`MindlinShellForm`).
3. [`dome_crane_lift_shell.py`](../../examples/dome_crane_lift_shell.py) — hemispherical S235 steel roof dome lifted by 3 vs. 5 crane anchors (`MindlinShellForm` + `compute_shell_stress`).
4. [`planar_truss_beam.py`](../../examples/planar_truss_beam.py) — 6-bay planar Pratt steel bridge truss (`TimoshenkoBeamForm` + `compute_beam_stresses`).
5. [`pipe_thermal_expansion_loop.py`](../../examples/pipe_thermal_expansion_loop.py) — pressurized DN150 carbon-steel pipe under blocked thermal expansion vs. U-loop stress relief (`PipeStructuralForm`).

---

## 1. 2D Steel Cantilever Stress Analysis (`bracket_stress_analysis.py`)

**Engineering Background**: Cantilever brackets and lugs transfer transverse shear loads into heavy bending stresses at the clamped root. Evaluating this problem with quadratic `quad9` plane-stress elements ([*Hughes, 2000*](../references.md#hughes-2000); [*Belytschko, Liu, & Moran, 2000*](../references.md#belytschko-liu-and-moran-2000)) verifies both bending deflection against Timoshenko beam theory and consistent `L²`-projected Cauchy, principal, and von Mises stress recovery (`compute_stress_strain`).

![2D steel cantilever bracket schematic](../../assets/bracket_cantilever_schematic.svg)

- **Domain & Mesh**: `[0, 1.0] x [0, 0.2]` m quadratic `quad9` plate (`20 x 6` elements) clamped at `clamped` (`x = 0`) with downward shear traction `[0, -2.0e6]` Pa at `tip` (`x = 1.0`).
- **Physics & Recovery**: `LinearElasticityForm("u", domains=("steel_plate",), plane_stress=True)` with `MaterialDB.with_defaults(["steel"])` followed by `compute_stress_strain(...)` to recover L2-projected nodal `strain`, `stress`, `von_mises`, and `principal_stresses`.

```bash
PYTHONPATH=.:src .venv/bin/python examples/bracket_stress_analysis.py
```

Observed output:
- `Max tip deflection |u_y|: 1.027 mm`
- `Max von Mises stress: 66.64 MPa`
- Writes `examples/results/bracket_stress_analysis/bracket_stress_analysis.vtu`.

---

## 2. 3D Pressurized Pipe & 3D Mindlin Shell (`beam_pipe_shell_structures.py`)

**Engineering Background**: Slender industrial pipelines and thin structural plates have aspect ratios that make 3D solid meshing prohibitively expensive. Reduced-dimensional manifold elements—1D 6-DOF Timoshenko beams ([*Timoshenko, 1921*](../references.md#timoshenko-1921); [*Cowper, 1966*](../references.md#cowper-1966)) and 2D 6-DOF Mindlin–Reissner shells ([*Reissner, 1945*](../references.md#reissner-1945); [*Mindlin, 1951*](../references.md#mindlin-1951); [*Bathe & Dvorkin, 1985*](../references.md#bathe-and-dvorkin-1985))—capture bending, transverse shear, torsion, and internal-pressure hoop stresses directly on 1D/2D meshes embedded in 3D space.

![3D pressurized steel pipe and 3D MITC4 aluminum shell plate schematics](../../assets/beam_pipe_shell_schematic.svg)

Runs two structural manifold simulations on reduced-dimensional geometries (`manifold_dim = 1` and `manifold_dim = 2` embedded in 3D):

1. **3D Steel Pipe (`PipeStructuralForm`)**: `4.0` m `line2` cantilever along `x` (`outer_diameter = 0.15` m, `wall_thickness = 0.008` m, `internal_pressure = 5.0` MPa, `E = 200` GPa, `distributed_load = [0, 0, -1200]` N/m). Evaluates both bending deflection (`-21.343 mm` at tip) and Lamé hoop stress (`44.52 MPa`), writing `examples/results/beam_pipe_shell/pipe_3d.vtu`.
2. **3D Aluminum Shell Plate (`MindlinShellForm`)**: `2.0 x 0.8` m `quad4` plate in 3D (`thickness = 0.03` m, `E = 70` GPa, `nu = 0.33`) clamped along `x = 0` under uniform pressure `-2500` Pa. Recovers vertical tip deflection (`-30.173 mm`) using Bathe–Dvorkin MITC4 assumed transverse shear (locking-free and hourglass-free), writing `examples/results/beam_pipe_shell/shell_3d.vtu`.

```bash
PYTHONPATH=.:src .venv/bin/python examples/beam_pipe_shell_structures.py
```

---

## 3. Hemispherical Dome Crane Lift — 3 vs. 5 Anchors (`dome_crane_lift_shell.py`)

### Engineering Background
During refinery turnarounds, cyclone replacements, or large storage-tank erections, heavy hemispherical steel heads/roofs must be lifted by crane cables attached to discrete lifting lugs. Concentrating the entire dead weight of the shell (plus attached refractory/cladding) onto a small number of perimeter lugs causes severe local bending and rim ovalization—risking local yielding near the lugs or excessive base-rim out-of-roundness that complicates re-welding onto the cylindrical vessel body. Parametric FEA studies of hemispherical regenerator head lifting maneuvers—such as [*Garrido, Casanova, & Graciano, 2013*](../references.md#garrido-casanova-and-graciano-2013) and [*Graciano-Gallego & Casanova, 2022*](../references.md#graciano-gallego-and-casanova-2022)—demonstrate how increasing the number of lifting cables and relocating anchor points away from the free base edge dramatically reduces peak stresses and rim distortion.

![Hemispherical dome crane lift schematic showing rim vs. mid-ring anchors and 3 vs. 5 cable layouts](../../assets/dome_crane_lift_schematic.svg)

### Problem Setup
- **Geometry & Material**: `20.0` m diameter (`R = 10.0` m), `12` mm thick S235 structural steel hemisphere (`E = 200` GPa, `ν = 0.3`, yield strength `σ_y = 235` MPa).
- **Load**: `17.5` kN/m² total downward surface gravity load (steel shell self-weight plus `16.5` kN/m² insulated cladding/refractory dead load).
- **Mesh & Boundary Conditions**: `1440` `tri3` Mindlin–Reissner shell elements (`12` latitude rings × `60` circumferential divisions, divisible by `lcm(3, 5) = 15` so both 3- and 5-lug patterns land on exact mesh vertices). Pinned crane clevis constraints `(u_x, u_y, u_z) = 0` (rotations free) are compared across four lifting layouts:
  1. **`rim_3` (3 cables at base rim, `φ = 90°`, `120°` spacing)**: Long unsupported perimeter spans concentrate bending and membrane reactions at the 3 lugs, pushing peak outer-fiber von Mises stress to `231.61` MPa (`SF = 1.01`, critically close to yield).
  2. **`rim_5` (5 cables at base rim, `φ = 90°`, `72°` spacing)**: Adding two lifting cables cuts both individual lug reaction and circumferential span, reducing peak stress by ~44% (`128.92` MPa, `SF = 1.82`) and sag by ~73%.
  3. **`ring_3` (3 cables moved inward to `φ = 67.5°`)**: Relocating the same 3 lugs onto a mid-latitude lifting ring relieves free-edge rim bending (`122.36` MPa, `SF = 1.92`).
  4. **`ring_5` (5 cables on mid-latitude ring, `φ = 67.5°`)**: Optimal layout keeping peak stress well below yield (`67.92` MPa, `SF = 3.46`) with minimal sag (`1.66` mm).

```bash
PYTHONPATH=.:src .venv/bin/python examples/dome_crane_lift_shell.py
```

### Observed Comparison

| Configuration | Anchor Latitude (`φ`) | Cables (Spacing) | Peak von Mises | Safety Factor (`σ_y / σ_vm`) | Max Vertical Sag |
| --- | --- | --- | --- | --- | --- |
| `rim_3` | `90.0°` (base rim) | 3 (`120°`) | `231.61 MPa` | `1.01` (critical) | `11.29 mm` |
| `rim_5` | `90.0°` (base rim) | 5 (`72°`) | `128.92 MPa` | `1.82` | `3.05 mm` |
| `ring_3` | `67.5°` (mid-ring) | 3 (`120°`) | `122.36 MPa` | `1.92` | `7.68 mm` |
| `ring_5` | `67.5°` (mid-ring) | 5 (`72°`) | `67.92 MPa` | `3.46` (optimal) | `1.66 mm` |

Writes `dome_rim_3.vtu`, `dome_rim_5.vtu`, `dome_ring_3.vtu`, and `dome_ring_5.vtu` (each containing `displacement`, `membrane_stress`, `von_mises`, and `yield_utilization = von_mises / sigma_y`) to `examples/results/dome_crane_lift_shell/`.

---

## 4. 2D Planar Pratt Truss (`planar_truss_beam.py`)

**Engineering Background**: The Pratt truss—patented in 1844 for bridge spans—arranges diagonal web members sloping downward toward midspan so that gravity deck loads place the longer diagonals in pure tension (avoiding buckling) while shorter vertical posts and the top chord carry compression. Modeling the truss with continuous welded 2D `TimoshenkoBeamForm` elements (`[u_x, u_y, θ_z]`, [*Timoshenko, 1921*](../references.md#timoshenko-1921)) captures both primary truss axial forces and secondary joint-bending moments from the distributed deck load.

![6-bay planar Pratt bridge truss schematic](../../assets/planar_truss_schematic.svg)

### Problem Setup
- **Geometry**: 6-bay planar Pratt bridge truss (`L = 12.0` m total span, `2.0` m bays, height `H = 2.0` m), discretized into 89 nodes with 4 `line2` elements per member so bending moment distributions along loaded chords are clearly resolved.
- **Section & Material**: Structural steel RHS (`E = 200` GPa, `ν = 0.3`, `A = 2.5 × 10^-3` m², `I_z = 2.0 × 10^-6` m², outer fiber half-depth `0.05` m).
- **Loads & Supports**:
  - Bottom deck (`chord_bottom`): uniform vertical traffic load `q_y = -25.0` kN/m (`300` kN total).
  - Left support (`support_pin` at `(0, 0)`): `u_x = u_y = 0`, `θ_z` free.
  - Right support (`support_roller` at `(12, 0)`): `u_y = 0`, `u_x, θ_z` free.

### Observed Results
```text
Planar truss (89 nodes): midspan sag = 12.17 mm
Axial force range: [-228.5, +203.7] kN
Axial stress range: [-91.4, +81.5] MPa
Max combined von Mises stress: 165.8 MPa
```
Top chord members carry compressive axial forces while bottom chord and inward-sloping Pratt diagonals carry tension; local frame bending from the continuous deck load adds to the axial load on the bottom chord.

### Run
```bash
PYTHONPATH=.:src .venv/bin/python examples/planar_truss_beam.py
```
Writes `planar_truss_beam.vtu` (with `displacement`, `rotation_z`, `axial_force`, `axial_stress`, `bending_moment`, `bending_stress`, and `von_mises`) to `examples/results/planar_truss_beam/`.

---

## 5. Pressurized Pipe Thermal Stress & U-Loop Sizing (`pipe_thermal_expansion_loop.py`)

**Engineering Background**: High-temperature steam and process pipelines anchored between rigid equipment nozzles cannot expand freely when heated. Without geometric flexibility, blocked thermal strain (`ε = -α ΔT`) generates huge compressive axial stresses that quickly exceed yield or buckle the line. Piping engineers insert U-shaped expansion loops so that axial growth is absorbed harmlessly as gentle transverse bending in the vertical loop legs.

Models a pressurized DN150 Schedule 40 carbon-steel pipe (`OD = 0.1683` m, `t = 7.11` mm, `P = 4.0` MPa, yield strength `σ_y = 240` MPa, `E = 200` GPa, `α = 12 × 10^-6` K^-1) clamped rigidly at both anchors `A = (0, 0, 0)` and `B = (20, 0, 0)` (`L = 20.0` m) and heated by `ΔT = +120` K.

![Pressurized pipe thermal expansion loop schematic](../../assets/pipe_expansion_loop_schematic.svg)

### How to Size a Thermal Expansion Loop (Simple Intuition)

1. **Compute how much the pipe *wants* to grow (`ΔL`)**:
   - Unrestrained, heating a pipe of length `L` by `ΔT` lengthens it by:
     `ΔL = α · L · ΔT`
   - Here: `ΔL = 12×10^-6 × 20 × 120 = 0.0288` m (`28.8` mm).
   - If two rigid anchors refuse to let it grow, the pipe suffers blocked compressive strain `ε = -α · ΔT`, producing axial stress:
     `σ_axial = -E · α · ΔT = -200 GPa × 12×10^-6 × 120 = -288.0 MPa`
   - Combined with internal-pressure hoop stress (`σ_h ≈ 45.4` MPa) and closed-end longitudinal pressure tension (`σ_lp ≈ +20.8` MPa), total von Mises stress jumps to **`292.7` MPa**, exceeding the `240` MPa yield strength (`SF = 0.82` → yields/buckles).

2. **Turn axial blockage into gentle leg bending (`H` — leg height)**:
   - Adding a sideways U-loop inserts two vertical legs of height `H`. As the two straight horizontal runs expand inward toward the loop by `ΔL / 2` each, those two legs act like **guided cantilevers** whose tips deflect sideways by `δ = ΔL / 2` without rotating.
   - Standard beam theory gives the peak outer-wall bending stress at each elbow of a guided cantilever of length `H`, outer diameter `OD`, and tip deflection `δ = ΔL / 2`:
     `σ_bend ≈ (3 · E · OD · δ) / H^2 = (3 · E · OD · ΔL) / (2 · H^2)`
   - Rearranging for the minimum required leg height `H` to stay below an allowable bending stress `σ_allow` (say `40–80` MPa so plenty of margin remains for pressure stresses and safety factor):
     `H ≥ sqrt( (3 · E · OD · ΔL) / (2 · σ_allow) )`
   - Plugging in our pipe with a conservative `σ_allow = 50` MPa (ignoring elbow flexibility intensification, which makes real curved elbows slightly softer):
     `H_min ≈ sqrt( (3 × 200e9 × 0.1683 × 0.0288) / (2 × 50e6) ) ≈ sqrt(29.08) ≈ 5.4` m (or for rigid square-corner frame rule-of-thumb at `σ_allow = 120` MPa → `H ≈ 3.48` m; here **`H = 3.5` m** gives only **`20.3` MPa** bending stress in AWKT because the top bridge and horizontal runs share rotation and flex together!).

3. **Choose the loop width (`W`)**:
   - The top horizontal span `W` mainly relieves rotation at the upper elbows (`W ≈ 1.0–1.5 × H` is standard piping practice, here `W = 5.0` m for `H = 3.5` m). Making `H` taller has the strongest quadratic (`1 / H^2`) payoff on bending stress, while `W` softens the top corner constraint and provides elbow clearance.

### Observed Results
```text
Free thermal expansion DeltaL = 28.8 mm (L=20 m, DeltaT=120 K)
Straight pipe: axial=[-288.0, -288.0] MPa | hoop=45.4 MPa | max_vm=292.7 MPa (SF=0.82 -> YIELDS)
U-loop (W=5.0m, H=3.5m): axial=[-0.3, 0.0] MPa | max_bend=20.3 MPa | max_vm=45.4 MPa (SF=5.29 -> SAFE)
```

### Run
```bash
PYTHONPATH=.:src .venv/bin/python examples/pipe_thermal_expansion_loop.py
```
Writes `straight_pipe.vtu` and `expansion_loop_pipe.vtu` to `examples/results/pipe_thermal_expansion_loop/`.

---

| [← Previous: 05 — Linear Stability Analysis](./05_linear_stability_examples.md) | [↑ Examples Index](./README.md) | [Next: 07 — Non-Newtonian, Radiation, EM & Microwaves →](./07_non_newtonian_radiation_em_microwaves.md) |
| --- | --- | --- |
