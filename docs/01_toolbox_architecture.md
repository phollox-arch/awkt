# 01 — Core Architecture, Meshes, Materials & Solvers

AWKT separates **geometry**, **field discretization**, **material properties**, **physics weak forms**, **global assembly**, and **linear/nonlinear/transient/modal solvers** into clean, composable building blocks.

It is **multiplatform** (Windows, Linux, and macOS wherever Python `>= 3.10` is available) and **script/command-line oriented**: simulations are written as Python scripts in any syntax-highlighted editor (**VS Code**, **Spyder**, **Notepad++** + terminal, etc.) and run from the shell.

![AWKT End-to-End Finite-Element Pipeline & Monolithic Multiphysics Architecture](./assets/01_architecture_pipeline.svg)

---

## 1. Geometry & Reference Elements (`awkt.mesh`)

`Geometry` stores vertex coordinates `coords`, typed `ElementBlock` arrays (`connectivity`, `physical_tags`), and `physical_names` mapping human-readable group names (`"fluid"`, `"inlet"`, `"walls"`) to `(tag_id, ref_dim)` pairs.

Supported reference element topologies:
- **0D**: `point` (boundary pins and point loads on 1D structural meshes)
- **1D**: `line2`, `line3` (1D domains, 2D boundary edges, or embedded 3D beams/pipes via `manifold_dim=1`)
- **2D**: `tri3`, `tri6`, `quad4`, `quad8`, `quad9` (2D domains, 3D boundary surfaces, or embedded 3D shells via `manifold_dim=2`)
- **3D**: `tet4`, `tet10`, `hex8`, `hex20`, `hex27`

Meshes can be constructed programmatically or imported from Gmsh `.msh` files via `read_gmsh` (powered by `meshio`). `Geometry.check_quality(raise_on_inverted=...)` returns a `MeshQualityReport` verifying positive element Jacobian determinants (`min_det_j > 0`) and flagging inverted/degenerate cells before assembly.

---

## 2. Fields & DOF Management (`awkt.dof`)

`Field` and `DOFManager` allocate monolithic global DOF vectors across any combination of single-physics or multiphysics domains:

- **Nodal H¹ Lagrange (`location="nodal"`)**: Scalar (`n_components=1`), vector (`2` or `3`), or structural/multi-DOF (`3` in 2D frames, `6` in 3D beams/pipes/shells).
- **Piecewise-Constant Element DG0 (`location="element"`)**: Cell-centered fields, including 2nd-order tensors via `Field.tensor(name, dim, location="element", symmetric=...)`, packed/unpacked with `flat_to_tensor` and `tensor_to_flat`.
- **H(curl) Nédélec Whitney Edge Elements (`location="edge"`)**: Tangential edge circulation DOFs (`Field.edge(...)`) on `tri3` and `tet4` meshes for 3D magnetostatics and RF microwaves.
- **Embedded Manifolds (`manifold_dim`)**: Allows beams/pipes (`manifold_dim=1`) or 3D shells (`manifold_dim=2`) to live independently or alongside 3D solid blocks.
- **Dirichlet Conditions (`DirichletBC`)**: Accepts constants, vectors, or spatial/time callables `fn(coords, time)` on nodal boundaries (including per-component selection) as well as tangential circulation projections on edge fields.
- **Unified Initial Values & Mesh-to-Mesh Interpolation (`DOFManager.initialize_vector`, `awkt.io.build_initial_solution`)**: Builds an initial global vector `u0` for any physics from constants, analytic callables `fn(coords[, time])`, or a saved `.vtu`/`.vtk` solution file (`source_file=...`, with optional `field_map`, post-interpolation `transforms`, and `bcs`/`bc_blend_radius` to smoothly blend the interpolated interior into new Dirichlet BCs without a boundary step-shock). Before interpolating across meshes, `validate_mesh_correlation` enforces spatial-dimension agreement, bounding-box agreement, and bidirectional 99th-percentile nearest-neighbor coverage, rejecting shifted, scaled, or topologically mismatched geometries with a `ValueError`.

---

## 3. Material Database & `CoolProp` (`awkt.materials`)

`MaterialDB` binds `Material` definitions to `(domain, weak_form)` pairs (`mdb.assign(domain, wf, mat_name)`). Every property may be:
- A constant scalar, vector, or tensor; or
- A dynamic callable implementing `MaterialPropertyProtocol` of `(fields, coords, time)` with finite-difference field derivatives (`evaluate_derivative`) automatically propagated into analytical Jacobians.

Built-in presets via `MaterialDB.with_defaults([...])` cover `"water"`, `"air"`, `"steel"`, `"aluminum"`, and `"copper"`. When `CoolProp` is installed:
- `add_coolprop_material(...)` wraps single-phase `PropsSI` lookups in `(T, P)` or `(H, P)` space.
- `add_coolprop_boiling_material(...)` provides two-phase-safe `(H, P)` properties (`rho`, `mu`, `k`, `cp`, `T`, `quality`, `phase`) with optional `enthalpy_smoothing` across saturation boundaries.
- **Temperature-dependent solid catalog, N-D interpolators & CSV loader (`awkt.materials.solids`)**:
  - `add_solid_material(mdb, "stainless_steel_304", ...)` / `make_solid_material(...)` provides **20 cited, public-domain/open-standard engineering solids** (NIST Cryogenics, Eurocode 2/3 EN 1992-1-2 & EN 1993-1-2, Touloukian TPRC) with `k(T)`, `cp(T)`, `E(T)`, `alpha(T)`, `rho`, `nu`, and registered exact PCHIP `d/dT` derivatives for quadratic Newton convergence (or `constant_at_T=...` for linear/isothermal runs).
  - `TabulatedProperty` (1D monotone PCHIP / linear with `out_of_range="clamp_warn"|"clamp"|"raise"`) and `NDTabulatedProperty` (multidimensional rectilinear-grid `RegularGridInterpolator` or scattered `LinearNDInterpolator` with nearest-neighbor fallback).
  - `load_solid_material_csv(path, ...)` and `load_tabulated_property_csv(path, ...)` import custom 1D or N-D CSV property tables (with `# key: value` metadata headers) directly into `MaterialDB`.

---

## 4. Assembly & Weak Forms (`awkt.assembly`, `awkt.weak_forms`)

`Assembler` compiles per-`(weak_form, block, tag)` evaluation batches with parallel Numba isoparametric kinematics (`compute_volume_kinematics_numba`, `compute_boundary_kinematics_numba`, `compute_manifold_kinematics_numba`), greedy element coloring for race-free CSR scatter, and optional interior/boundary facet trace assembly (`FacetEvalContext`) for discontinuous/upwind methods.

Multiple `WeakForm` objects targeting the same field and domain are accumulated **additively** into `R` and `J`, making multiphysics couplings (conduction + radiation + Joule heating + boundary conditions) completely modular. Each `WeakForm` exposes `supports_transient` so time-dependent drivers reject steady-only forms upfront before stepping begins.

---

## 5. Solvers, Backends & Postprocessing (`awkt.solvers`, `awkt.io`)

- **`LinearStaticSolver`**: Direct/iterative solve of linear problems (`K u = f`), recording `LinearStaticInfo` diagnostics (`last_info`) and warning if an incompressible flow problem omits both pressure `DirichletBC` and `pressure_penalty`.
- **`NewtonRaphsonSolver`**: Full/modified Newton (`jacobian_rebuild_freq` with LU caching), backtracking line search, optional monolithic PTC/SER continuation (`pseudo_dt="auto"` or float), structured convergence `NewtonInfo` (`last_info`), headless `SolverMonitor` (`monitor_dir`, `telemetry_format="jsonl"|"csv"|"both"`, `qoi_fn`, `checkpoint_fn`, live `control.json`), and external progress `callback(it, norm, u)`.
- **`SegregatedCoupledSolver`**: Block Gauss–Seidel Newton over validated `field_groups` (e.g., `[("v", "p"), ("nu_tilde",)]` or `[("v", "p"), ("k",), ("omega",)]`) sharing one monolithic `Assembler`, with per-group `backends`, per-block under-relaxation (`relaxations`), auto or manual pseudo-time mass damping (`pseudo_dts="auto"` or per-group floats) driven by `ContinuationController` (persistent linear-failure shrinking, pre-emptive tightening from `LinearSolveStats`, SER growth, and overshoot backtracking), multi-sweep inner iterations (`inner_iters`), field positivity clamping (`field_bounds`), and headless `SolverMonitor` telemetry + live `control.json` steering.
- **`TransientSolver`**: Implicit theta-method (`theta=1.0` Backward Euler, `theta=0.5` Crank–Nicolson) supporting linear and nonlinear residual/Jacobian forms (`dt`, `u_prev`, optional `line_search`), **adaptive time-stepping & temporal error control** (`adaptive=True`, `dt_min`/`dt_max`, `time_rtol`/`time_atol`, Gresho `"predictor_corrector"` or Richardson `"step_doubling"` estimators, DAE-safe automatic differential-DOF filtering, Gustafsson PI controller, and automatic rejection/halving on nonlinear or linear failure), `supports_transient` pre-check, enforceable per-step nonlinear convergence (`strict_convergence=True`, exposing `TransientInfo` with `step_dts`/`step_errors`/`n_rejected_steps` via `last_info`), headless `SolverMonitor` telemetry + `control.json` (`dt_max`, `time_rtol`, `checkpoint_now`, `stop_gracefully`), and `callback`.
- **`EigenSolver`**: Generalized symmetric and non-symmetric modal/stability solver (`K φ = λ M φ` and `solve_stability(u0, ...)` for linearized DAE stability `(-J(u_0)) φ = λ M φ` via complex shift-invert Arnoldi).
- **Linear Backends, Telemetry & Logging**: `SciPyBackend` (`"spsolve"`, `"splu"`, `"gmres"`, `"cg"`, `"bicgstab"` with `"none"`, `"jacobi"`, or `"ilu"` preconditioners validated eagerly at construction via `SciPyMethod`/`SciPyPreconditioner` `Literal` types) and optional `PETScBackend`, both recording `last_solve_stats` (`LinearSolveStats`); solver diagnostics route through Python's `logging.getLogger("awkt.solvers")`, and `SolverMonitor` writes flushed `telemetry.jsonl` / `telemetry.csv` + atomic `status.json` for headless/VPS runs.
- **VTK / ParaView Output**: `write_vtu` exports nodal and cell data (auto-padding 2D coordinates to 3D VTK points) and `write_pvd` builds transient time-series collections. Requires an external viewer such as **[ParaView](https://www.paraview.org/)** (or **PyVista** / **VisIt**) installed on your system to inspect results visually.

---

| [↑ Toolbox Docs Index](./README.md) | [Next: 02 — Fluid Dynamics →](./02_fluid_dynamics.md) |
| --- | --- |
