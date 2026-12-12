# Examples: Solid Mechanics Stress Analysis, Structural Pipes & Shells

1. [`bracket_stress_analysis.py`](../../examples/bracket_stress_analysis.py) — 2D plane-stress plate bending with Cauchy, principal, and von Mises stress recovery (`compute_stress_strain`).
2. [`beam_pipe_shell_structures.py`](../../examples/beam_pipe_shell_structures.py) — 3D pressurized circular pipe (`PipeStructuralForm`) and 3D aluminum plate (`MindlinShellForm`).
3. [`dome_crane_lift_shell.py`](../../examples/dome_crane_lift_shell.py) — hemispherical S235 steel roof dome lifted by 3 vs. 5 crane anchors (`MindlinShellForm` + `compute_shell_stress`).

---

## 1. 2D Steel Cantilever Stress Analysis (`bracket_stress_analysis.py`)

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

Runs two structural manifold simulations on reduced-dimensional geometries (`manifold_dim = 1` and `manifold_dim = 2` embedded in 3D):

1. **3D Steel Pipe (`PipeStructuralForm`)**: `4.0` m `line2` cantilever along `x` (`outer_diameter = 0.15` m, `wall_thickness = 0.008` m, `internal_pressure = 5.0` MPa, `E = 200` GPa, `distributed_load = [0, 0, -1200]` N/m). Evaluates both bending deflection (`-21.343 mm` at tip) and Lamé hoop stress (`44.52 MPa`), writing `examples/results/beam_pipe_shell/pipe_3d.vtu`.
2. **3D Aluminum Shell Plate (`MindlinShellForm`)**: `2.0 x 0.8` m `quad4` plate in 3D (`thickness = 0.03` m, `E = 70` GPa, `nu = 0.33`) clamped along `x = 0` under uniform pressure `-2500` Pa. Recovers vertical tip deflection (`-30.209 mm`) using selective reduced 1-point shear integration, writing `examples/results/beam_pipe_shell/shell_3d.vtu`.

```bash
PYTHONPATH=.:src .venv/bin/python examples/beam_pipe_shell_structures.py
```

---

## 3. Hemispherical Dome Crane Lift — 3 vs. 5 Anchors (`dome_crane_lift_shell.py`)

- **Domain & Mesh**: `20` m diameter (`R = 10.0` m), `12` mm thick S235 steel hemisphere (`sigma_y = 235` MPa) carrying `17.5` kN/m² total surface weight (`1440` `tri3` Mindlin shell elements + `point` lug anchor sets on the rim `phi = 90°` and on a mid-latitude ring `phi = 67.5°`).
- **Physics & Stress Recovery**: `MindlinShellForm("u", domains=("dome",), ...)` with pinned crane clevis constraints `(u_x, u_y, u_z) = 0` at 3 (`120°` spacing) vs. 5 (`72°` spacing) anchor points, plus `compute_shell_stress` to recover outer-fiber von Mises lifting stress and yield utilization (`von_mises / sigma_y`).

```bash
PYTHONPATH=.:src .venv/bin/python examples/dome_crane_lift_shell.py
```

Observed comparison:
- **3 anchors @ rim (`phi = 90°`)**: `peak_vm = 231.61 MPa` (`SF = 1.01`, critically close to yield!), `max_sag = 11.29 mm`
- **5 anchors @ rim (`phi = 90°`)**: `peak_vm = 128.92 MPa` (`SF = 1.82`), `max_sag = 3.05 mm`
- **3 anchors @ mid-ring (`phi = 67.5°`)**: `peak_vm = 122.36 MPa` (`SF = 1.92`), `max_sag = 7.68 mm`
- **5 anchors @ mid-ring (`phi = 67.5°`)**: `peak_vm = 67.92 MPa` (`SF = 3.46`), `max_sag = 1.66 mm`

Writes `dome_rim_3.vtu`, `dome_rim_5.vtu`, `dome_ring_3.vtu`, and `dome_ring_5.vtu` to `examples/results/dome_crane_lift_shell/`.

---

## 4. 2D Planar Pratt Truss (`planar_truss_beam.py`)

Demonstrates 2D `TimoshenkoBeamForm` elements (`[u_x, u_y, θ_z]`) with continuous welded steel joints and cross-section stress recovery via `compute_beam_stresses`.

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

Models a pressurized DN150 Schedule 40 carbon-steel pipe (`OD = 0.1683` m, `t = 7.11` mm, `P = 4.0` MPa, yield strength `σ_y = 240` MPa, `E = 200` GPa, `α = 12 × 10^-6` K^-1) clamped rigidly at both anchors `A = (0, 0, 0)` and `B = (20, 0, 0)` (`L = 20.0` m) and heated by `ΔT = +120` K.

```text
Case 1 — Straight pipe (rigidly blocked expansion):
  Anchor A [fixed] ================ L = 20 m ================> [fixed] Anchor B
                    <--- ΔL = 28.8 mm wants to push out --->

Case 2 — U-shaped thermal expansion loop:
                        +--- W = 5 m ---+
                        |               |  H = 3.5 m
                        |               |  (legs bend sideways
  Anchor A [fixed] -----+               +----- [fixed] Anchor B
                    -> ΔL/2           <- ΔL/2
```

### How to Size a Thermal Expansion Loop (Simple Intuition)

1. **Compute how much the pipe *wants* to grow (`ΔL`)**:
   - Unrestrained, heating a pipe of length `L` by `ΔT` lengthens it by:
     `ΔL = α · L · ΔT`
   - Here: `ΔL = 12×10^-6 × 20 × 120 = 0.0288` m (`28.8` mm).
   - If two rigid anchors refuse to let it grow, the pipe suffers blocked compressive strain `ε = -α · ΔT`, producing axial stress:
     `σ_axial = -E · α · ΔT = -200 GPa × 12×10^-6 × 120 = -288.0 MPa`
   - Combined with internal-pressure hoop stress (`σ_h ≈ 45.4` MPa), total von Mises stress jumps to **`313.2` MPa**, exceeding the `240` MPa yield strength (`SF = 0.77` → yields/buckles).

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
Straight pipe: axial=[-288.0, -288.0] MPa | hoop=45.4 MPa | max_vm=313.2 MPa (SF=0.77 -> YIELDS)
U-loop (W=5.0m, H=3.5m): axial=[-0.3, 0.0] MPa | max_bend=20.3 MPa | max_vm=58.6 MPa (SF=4.10 -> SAFE)
```

### Run
```bash
PYTHONPATH=.:src .venv/bin/python examples/pipe_thermal_expansion_loop.py
```
Writes `straight_pipe.vtu` and `expansion_loop_pipe.vtu` to `examples/results/pipe_thermal_expansion_loop/`.

---

| [← Previous: 05 — Linear Stability Analysis](./05_linear_stability_examples.md) | [↑ Examples Index](./README.md) | [Next: 07 — Non-Newtonian, Radiation, EM & Microwaves →](./07_non_newtonian_radiation_em_microwaves.md) |
| --- | --- | --- |
