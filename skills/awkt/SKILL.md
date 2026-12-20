---
name: awkt
description: Run end-to-end multiphysics finite element simulations (CFD, turbulence, heat transfer, solid mechanics, beams/shells, electromagnetics, radiation, FTLE/vortex/LSA postprocessing) using AWKT without reading the codebase. Supports turning photos, sketches, or brief engineering prompts into Gmsh meshes, converged solutions, and phone/chat-friendly visual summaries.
---

# AWKT Engineering Simulation Skill

Use this skill to design, mesh, solve, and postprocess finite element simulations with **AWKT** (`Accelerated Weak-form Kernel Toolkit`).

## 0. Agent Roles & Permissions (`AWKT_AGENT_ROLE`)

Check the `AWKT_AGENT_ROLE` environment variable (defaults to `user` when unset):

- **`user` role (default — read-only AWKT):**
  - May read AWKT docs/templates/skills and run simulations via `.venv/bin/python` inside the user's own writable run directory.
  - **Must never** run `git`, `pip`, or modify files under `src/awkt/`, `skills/`, `scripts/`, or `.venv/`.
  - If a requested feature or bug fix requires updating AWKT, inform the user to ask the admin to run an update.
- **`admin` role (pull-only deployment manager):**
  - May update AWKT from GitHub and rebuild the skill API references by running:
    ```bash
    ./scripts/update_awkt.sh
    ```
    (Uses `git pull --ff-only`, syncs dependencies if `pyproject.toml` changed, runs `scripts/generate_skill_api.py`, and verifies with `pytest -q`.)
  - On deployed hosts (e.g. a VPS), keep the repo **pull-only** — do not edit `src/awkt/` directly on the server so fast-forward updates never conflict.

## 1. Field-to-Solution Agent Workflow (Photo / Sketch / Prompt → Result)

When a user sends a photo, hand sketch, or brief engineering description (e.g., over chat or Telegram):

1. **Extract & Sanity-Check First**
   - Extract geometry dimensions, material(s), operating conditions, and boundary types.
   - Ask **only** for missing critical inputs (overall scale/reference dimension, fluid/solid material, flow rate/velocity/pressure drop or load/temperature). State any reasonable assumptions explicitly.
   - Compute quick dimensionless numbers *before* meshing:
     - Fluids: $\mathrm{Re} = \rho U L / \mu$ (laminar if $\mathrm{Re} \lesssim 2300$ internal / $5\times 10^5$ external; otherwise RANS).
     - Natural convection / heat: $\mathrm{Ra}$, $\mathrm{Pr}$, $\mathrm{Bi}$.
     - Turbulence mesh sizing: estimate first-cell height $y_1$ for $y^+ \approx 30\text{–}100$ (wall functions, SA) or $y^+ \lesssim 1$ (wall-resolved `KOmegaSSTForm` with `log_omega=True`).
2. **Build & Verify the Mesh**
   - Generate the mesh in Python with `gmsh` (preferred for 2D/3D CAD-free geometry) or structured NumPy `ElementBlock` arrays. Assign clear `PhysicalGroup` names for every volume and boundary (`"fluid"`, `"inlet"`, `"outlet"`, `"walls"`, etc.).
   - Load via `geom = read_gmsh("mesh.msh")` and always run `geom.check_quality(raise_on_inverted=True)`.
   - For non-trivial geometry from a photo/sketch, render a quick **mesh + boundary-tag preview PNG** (`matplotlib`) to confirm the model matches the user's intent before running a long solve.
3. **Run the Simulation Robustly**
   - Execute using the project's virtual environment (e.g. `.venv/bin/python run_case.py`).
   - For nonlinear / turbulent / 3D runs, prefer `SegregatedCoupledSolver` with `pseudo_dts="auto"` (or `NewtonRaphsonSolver` with `pseudo_dt="auto"`) and attach `SolverMonitor` so progress is logged to `status.json` / `telemetry.jsonl`.
   - Always write results to `.vtu` (`write_vtu`) or `.pvd` (`write_pvd`) for full-fidelity archival.
4. **Deliver Chat/Phone-Friendly Output & Technical Reports** *(agent responsibility — keep reporting out of AWKT core)*
   - Never stop at a raw `.vtu` file. By default for mobile/chat workflows, reply with:
     - **Concise inline summary** (5–8 bullets, using clean Unicode like `ΔP`, `Re`, `y⁺`, `σ_vM` so any phone renders it cleanly): key quantities, mesh size, convergence status, and stated assumptions.
     - **Attached visuals (favor vector formats):** Prefer **vector formats (`SVG` / `PDF`)** for line plots, convergence histories, and geometry/BC schematics — they transfer faster and scale losslessly. Attach compact raster `PNG` (150–200 DPI) when the chat client requires inline raster previews (e.g. Telegram photos) or for dense 3D renders.
     - **Scientific colormaps** (following [Kenneth Moreland's color advice](https://www.kennethmoreland.com/color-advice/)): never use `jet`/rainbow.
       - *Sequential* (speed, $T$, $\sigma_{\mathrm{vM}}$, $y^+$, FTLE): `viridis`, `cividis`, `plasma`, or `inferno`.
       - *Diverging* (pressure $\Delta p$, signed vorticity, signed shear/error centered at 0): `coolwarm` (Moreland blue–red) or `RdBu_r` with a zero-centered norm (`TwoSlopeNorm(vcenter=0)`).
   - **When the user asks for a formal document:** Generate a `.md` report and scan [`docs/references.md`](../../docs/references.md) (plus the relevant topic primer in `docs/01_*.md`–`docs/05_*.md`) to cite AWKT's exact numerical formulations. If a PDF is also requested, convert via host PDF tools (e.g. `pandoc`) or pure-Python `fpdf2` (rendering LaTeX equations to vector SVGs via `matplotlib.mathtext` and embedding them with `pdf.image()`).

---

## 2. Core 6-Step AWKT Pipeline

Every AWKT simulation follows the same structure:

```python
import numpy as np
from awkt import (
    Assembler, DOFManager, DirichletBC, Field, MaterialDB,
    LinearStaticSolver, NewtonRaphsonSolver, SciPyBackend,
    read_gmsh, write_vtu,
)

# 1. Geometry (Gmsh .msh or structured Geometry(coords, blocks, physical_names))
geom = read_gmsh("case.msh")
geom.check_quality(raise_on_inverted=True)

# 2. Fields & DOFManager
dof = DOFManager(geom, [Field("v", n_comp=2), Field("p", n_comp=1)])

# 3. Materials (bound to (domain_tag, weak_form_name) or defaults)
mdb = MaterialDB()
mdb.register("fluid", "incompressible_navier_stokes", MaterialDB.preset("water"))

# 4. Weak Forms & Dirichlet BCs
forms = [...]
bcs = [DirichletBC("v", "inlet", [1.0, 0.0]), DirichletBC("v", "walls", [0.0, 0.0])]

# 5. Assemble & Solve
asm = Assembler(geom, dof, forms, mdb)
sol, info = NewtonRaphsonSolver(asm, backend=SciPyBackend()).solve(bcs=bcs)

# 6. Export & Postprocess
write_vtu("results/solution.vtu", geom, dof, sol)
```

---

## 3. Canonical Recipes

### A. Steady Laminar Navier–Stokes (2D/3D)
```python
from awkt import (
    Assembler, DOFManager, DirichletBC, Field, IncompressibleNavierStokesForm,
    MaterialDB, NewtonRaphsonSolver, SciPyBackend, write_vtu,
)

dof = DOFManager(geom, [Field("v", n_comp=2), Field("p", n_comp=1)])
ns = IncompressibleNavierStokesForm(vel_field="v", pres_field="p", domains=("fluid",))
mdb = MaterialDB()
mdb.register("fluid", ns.name, MaterialDB.preset("air"))

bcs = [
    DirichletBC("v", "inlet", [0.5, 0.0]),
    DirichletBC("v", "walls", [0.0, 0.0]),
    DirichletBC("p", "outlet", 0.0),
]
asm = Assembler(geom, dof, [ns], mdb)
u, info = NewtonRaphsonSolver(asm, backend=SciPyBackend()).solve(
    bcs=bcs, pseudo_dt="auto", max_iter=40, tol=1e-7,
)
write_vtu("results/flow.vtu", geom, dof, u)
```

### B. 3D Turbulent RANS (`SST` / `SST-CC` or `SA`) with Headless Monitor
```python
from awkt import (
    Assembler, DOFManager, DirichletBC, Field, KOmegaSSTForm,
    Material, MaterialDB, PETScBackend, RANSNavierStokesForm,
    SciPyBackend, SegregatedCoupledSolver, SolverMonitor,
    make_wall_distance_callable, write_vtu,
)

d_wall = make_wall_distance_callable(geom, wall_tags=("walls",))
dof = DOFManager(geom, [
    Field("v", n_comp=3), Field("p", n_comp=1),
    Field("k", n_comp=1), Field("omega", n_comp=1),
])
rans = RANSNavierStokesForm(
    turb_model="k_omega_sst", wall_distance=d_wall,
    domains=("fluid",), log_omega=True,
)
sst = KOmegaSSTForm(
    wall_distance=d_wall, domains=("fluid",),
    log_omega=True, curvature_correction=True,  # SST-CC for swirl/curvature
)
mdb = MaterialDB()
mat = Material("fluid", {"rho": 1.225, "mu": 1.81e-5})
mdb.register("fluid", rans.name, mat)
mdb.register("fluid", sst.name, mat)

asm = Assembler(geom, dof, [rans, sst], mdb)
monitor = SolverMonitor(monitor_dir="results/run_01", telemetry_format="both")
solver = SegregatedCoupledSolver(
    asm,
    field_groups=[("v", "p"), ("k", "omega")],
    backends=[SciPyBackend(), SciPyBackend()],  # or PETScBackend() for large 3D
    monitor=monitor,
)
u, info = solver.solve(
    u0=u0, bcs=bcs, max_outer_iter=80,
    pseudo_dts="auto", adaptive_relaxation=True,
)
write_vtu("results/run_01/solution.vtu", geom, dof, u)
```

### C. Adaptive Transient Solve
```python
from awkt import TransientSolver, write_pvd

solver = TransientSolver(asm, backend=SciPyBackend())
times, states, info = solver.solve(
    u0=u0, t_end=10.0, dt=0.05, bcs=bcs,
    adaptive=True, rtol=1e-3, atol=1e-5,
    error_estimator="predictor_corrector",  # DAE-safe for incompressible NS
)
write_pvd("results/transient.pvd", geom, dof, times, states)
```

### D. Thermoelasticity / Solid Mechanics with Built-In Temperature-Dependent Solids
```python
from awkt import (
    Assembler, DOFManager, DirichletBC, Field, MaterialDB,
    NewtonRaphsonSolver, ThermoElasticityForm,
    compute_stress_strain, list_solid_materials, make_solid_material,
)

# 20 NIST/Eurocode/TPRC T-dependent solids: list_solid_materials()
steel = make_solid_material("304L_stainless_steel")
dof = DOFManager(geom, [Field("u", n_comp=3), Field("T", n_comp=1)])
form = ThermoElasticityForm(disp_field="u", temp_field="T", domains=("solid",), T_ref=293.15)
mdb = MaterialDB()
mdb.register("solid", form.name, steel)

asm = Assembler(geom, dof, [form], mdb)
sol, info = NewtonRaphsonSolver(asm).solve(bcs=bcs, tol=1e-8)
stress, strain, vm = compute_stress_strain(geom, dof, sol, mdb, form)
```

### E. Postprocessing an Existing `.vtu` (Vortex Criteria, FTLE, Linear Stability)
```python
from awkt import (
    EigenSolver, compute_ftle_from_vtu, compute_vortex_criteria_from_vtu,
)

# Appends Q, lambda2, delta, swirling_strength, vorticity, helicity in-place
compute_vortex_criteria_from_vtu("results/flow.vtu", vel_field="v", append=True)

# Steady streamline FTLE (or pass a .pvd for transient FTLE) with RKF45
compute_ftle_from_vtu("results/flow.vtu", vel_field="v", T=2.0, integrator="rkf45", append=True)

# Linear stability analysis (use Taylor-Hood Q2-Q1 / P2-P1 with stabilization=False!)
evals, modes = EigenSolver(asm).solve_stability(u_base, n_modes=6, bcs=bcs, sigmas=(0.0j,))
```

---

## 4. Critical Numerical Guardrails & Gotchas

- **Taylor–Hood vs. PSPG for Hydrodynamic LSA:** Always use `Field("p", 1, order=1)` with `stabilization=False` on quadratic meshes (`tri6`/`quad9`/`tet10`/`hex27`) when running `EigenSolver.solve_stability()`. Equal-order PSPG adds artificial pressure diffusion that distorts eigenvalues (AWKT emits a `UserWarning`).
- **SST `log_omega=True`:** Strongly preferred for `KOmegaSSTForm` + `RANSNavierStokesForm` so $\omega = e^{\tilde{\omega}} > 0$ stays strictly positive. Remember that Dirichlet BCs and initial values for `"omega"` must then be $\ln(\omega)$, not $\omega$.
- **Moving/Rotating Walls (`bc_blend_radius`):** For `TurbulentWallLawBCForm`, pass `wall_velocity=...` on moving walls. At junctions between moving and stationary walls, set `bc_blend_radius` on `DirichletBC` to avoid singular shear jumps.
- **Warm-Starting Refined Meshes:** Use `build_initial_solution(geom, dof, sources={"v": "coarse.vtu", ...})` to interpolate a converged coarse solution onto a finer mesh (automatically checks geometric correlation).
- **Non-Negative Mesh Jacobians:** Always call `geom.check_quality(raise_on_inverted=True)` right after meshing/loading.
- **SI Units:** All built-in presets (`MaterialDB.preset(...)`), `CoolProp` wrappers, and `make_solid_material(...)` return strict SI units (`m`, `kg`, `s`, `K`, `Pa`, `W/(m·K)`).

---

## 5. Starter Templates, Technical Docs & Auto-Generated API References

### Copy-Paste Starter Templates (`templates/`)
Prefer starting from the nearest template in [`templates/README.md`](../../templates/README.md) rather than writing boilerplate from scratch:
- `templates/01_linear_static_template.py` — linear elliptic / elasticity / heat conduction
- `templates/02_steady_nonlinear_template.py` — steady nonlinear Navier–Stokes / Newton–Raphson
- `templates/03_transient_template.py` — transient BDF2 / adaptive PI time-stepping
- `templates/04_3d_petsc_template.py` — 3D large-scale PETSc KSP/AMG solve
- `templates/05_rans_warmstart_headless_template.py` — segregated RANS with warm-start, `pseudo_dts="auto"`, and `SolverMonitor`
- `templates/06_thermoelastic_solids_template.py` — coupled thermoelasticity with `awkt.materials.solids`

### Technical Literature & Theory (`docs/`)
- [`docs/references.md`](../../docs/references.md) — **scan this when writing technical reports** to cite the exact papers/formulations behind AWKT's stabilization, turbulence, wall-law, radiation, structural, and FTLE models.
- `docs/01_toolbox_architecture.md` through `docs/05_electromagnetics_and_microwaves.md` — concise domain primers and governing equations.

### Auto-Generated API References (`references/`)
Open only the reference file(s) needed for the current physics domain:

- [`references/api_core.md`](references/api_core.md) — `awkt.mesh`, `awkt.dof`, `awkt.assembly`, `awkt.io` (geometry, fields, BCs, assembler, Gmsh/VTU/PVD I/O, field transfer)
- [`references/api_fluids.md`](references/api_fluids.md) — Fluid, turbulence (LES/SA/SST/wall laws), MRF, Euler, non-Newtonian, boiling, and tensor-transport weak forms
- [`references/api_solids_physics.md`](references/api_solids_physics.md) — Elasticity, Neo-Hookean, thermoelasticity, Timoshenko beams, pipes, Mindlin shells, diffusion/heat, radiation, electromagnetics, and boundary forms
- [`references/api_solvers_materials.md`](references/api_solvers_materials.md) — All solvers (`LinearStatic`, `NewtonRaphson`, `Transient`, `SegregatedCoupled`, `EigenSolver`), backends (`SciPy`, `PETSc`), `SolverMonitor`, `MaterialDB`, `CoolProp`, 20 solids + CSV loaders, and postprocessing (`vortex`, `ftle`)

> To refresh the API references after modifying `src/awkt/`, run:
> `python scripts/generate_skill_api.py`
