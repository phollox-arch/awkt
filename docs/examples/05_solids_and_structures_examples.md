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
