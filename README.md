<div align="center">
  <h1>AWKT: Accelerated Weak-form Kernel Toolkit</h1>
  <img src="./assets/awkt_logo.svg" alt="AWKT logo" width="200">
  <p><i>Aguacate</i> is good for everyone.</p>
</div>

# AWKT

**AWKT** is a modular Python finite element solver for coupled multiphysics problems. Key capabilities include:

- Extensible and modular design (easy to add new solvers, materials, etc.)
- Flexible geometry and unstructured mesh support (Gmsh integration)
- High performance through Numba acceleration
- Support for both linear and nonlinear problems
- Scalable solver support via SciPy and PETSc

## Why "AWKT"?

**AWKT** is a phonetic, *technically-sounding* way of saying *Aguacate*—Spanish for avocado—because avocados are good for everyone.

As a backronym, **AWKT** stands for **A**ccelerated **W**eak-form **K**ernel **T**oolkit, reflecting its accelerated flexible and independent kernels, alongside a weak-form-driven multiphysics architecture.


## Features

- **Mesh & Geometry (`awkt.mesh`)**: 1D/2D/3D linear and quadratic Lagrange elements (`line2`/`line3`, `tri3`/`tri6`, `quad4`/`quad8`/`quad9`, `tet4`/`tet10`, `hex8`/`hex20`/`hex27`), extensible `ReferenceElement` and `QuadratureRule` abstractions (ready for spectral/GLL elements), and Gmsh physical tag support.
- **Materials (`awkt.materials`)**: `MaterialDB` associating materials to `(domain_tag, weak_form)` pairs rather than geometry directly, built-in SI presets (`water`, `air`, `steel`, `aluminum`, `copper`), constant tensors, field-dependent properties (e.g. `k(T)`), and `CoolProp`-backed thermodynamic/transport properties.
- **Weak Forms (`awkt.weak_forms`)**: Residual/Jacobian/Mass formulation for linear, nonlinear, transient, and eigenvalue problems, including coupled multiphysics (`ThermoElasticityForm`), steady/transient Navier–Stokes (`IncompressibleNavierStokesForm`), rotating-frame `MRFNavierStokesForm`, non-Newtonian rheology, turbulence modeling (`LESNavierStokesForm` Smagorinsky/WALE/Vreman, `RANSNavierStokesForm`, `SpalartAllmarasForm`, `KOmegaSSTForm`, `TurbulentWallLawBCForm`), per-element (DG0) 2nd-order tensor transport, structural beams/pipes/shells, radiation, electromagnetics, and mixed boundary conditions.
- **DOFs & Numba Assembly (`awkt.dof`, `awkt.assembly`)**: Monolithic `DOFManager` (nodal and element-wise DG0 DOFs) and Numba `@njit(parallel=True)` colored sparse CSR assembly + isoparametric Jacobian & facet kernels, with symmetric Dirichlet elimination.
- **Solvers, Postprocessing & I/O (`awkt.solvers`, `awkt.postprocess`, `awkt.io`)**: `LinearStaticSolver`, `NewtonRaphsonSolver`, `TransientSolver`, `SegregatedCoupledSolver`, `SciPyBackend` (`spsolve`, iterative Krylov, symmetric & non-symmetric shift-invert `EigenSolver` including DAE hydrodynamic stability `solve_stability`), and `PETScBackend` / `SLEPc` support behind a unified `LinearBackend`, vortex/eddy identification (`Q`, $\lambda_2$, $\Delta$, $\lambda_{ci}$, vorticity, helicity), mesh-to-mesh VTU field transfer, plus Gmsh `.msh` reader and VTK/VTU writer.

## Requirements & Platform Support

- **Operating System**: Cross-platform — runs natively on **Windows**, **Linux**, and **macOS** anywhere Python `>= 3.10` can execute (core solver uses pure Python + standard wheels; optional `[petsc]` / `[slepc]` extras require Linux/macOS or WSL2/conda on Windows).
- **Core dependencies**: `numpy`, `scipy`, `numba`, `meshio`, `CoolProp`, `pytest`
- **Optional extras**: `pytest-cov` (`[dev]`), `gmsh` (`[gmsh]`), `petsc4py` (`[petsc]`), `slepc4py` (`[slepc]`), and `matplotlib` (optional bifurcation diagrams in LSA examples)
- **Workflow & Recommended Editors**: AWKT is **command-line and script-driven** (simulations are written as `.py` scripts and launched from a terminal, with external GUIs such as Gmsh and ParaView used for meshing and visualization). Any Python editor with syntax highlighting works well:
  - **VS Code** (recommended — combines syntax highlighting with a built-in terminal),
  - **Spyder** (all-in-one scientific Python IDE with editor and console), or
  - **Notepad++** (or any lightweight editor) paired with **Command Prompt / PowerShell / Terminal**.
- **Visualization (external)**: Install **[ParaView](https://www.paraview.org/)** (recommended open-source viewer) to inspect exported `.vtu` / `.pvd` simulation results; `.vtu` files also open directly in **PyVista**, **VisIt**, or **ParaView Glance**.

## Quickstart

### 1. Get the code

- **Using Git**:
  ```bash
  git clone https://github.com/phollox-arch/awkt.git
  cd awkt
  ```
- **Without Git (ZIP download)**: Click **Code → Download ZIP** on GitHub, extract the archive (for example into `awkt-main`), and open a terminal inside the extracted folder.

### 2. Create a virtual environment, install AWKT, and run tests

**Windows (PowerShell or Command Prompt):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e .
pytest
```

**Linux / macOS (standard Python venv):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest
```

*(On Linux/macOS you can alternatively run the bundled helper script: `chmod +x scripts/setup_venv.sh && ./scripts/setup_venv.sh`.)*

See [`docs/README.md`](./docs/README.md) for the toolbox primer, [`docs/examples/README.md`](./docs/examples/README.md) for worked examples, and [`templates/README.md`](./templates/README.md) for copy-paste simulation starter scripts.

## Roadmap: features still to be included

Features are grouped by implementation horizon and rated by **Feasibility** (fit with AWKT's Numba/FEM/PETSc architecture) and **Effort** (scope across subsystems).

### Short-Term (Quick Wins)

| # | Feature | Feasibility | Effort | Scope & Technical Notes |
|---:|---|:---:|:---:|---|
| 1 | **Built-in solid material presets** (`awkt.materials.solids`) | 5/5 | 1/5 (Low) | Zero-dependency catalog of cited, $T$-dependent engineering solids (`k(T)`, `cp(T)`, `E(T)`, `nu`, `alpha(T)`, `rho` from NIST / Eurocode 3 / ASME II-D / Incropera & DeWitt) covering steels, copper, aluminum, titanium, Inconel, glass, PTFE, elastomers, concrete, and composites via a `CoolProp`-style helper (`add_solid_material(mdb, "steel_304", ...)`). |
| 2 | **Adaptive Continuation Controller, Live Telemetry & Headless Steering** | 5/5 | 2/5 (Low–Med) | Unified PTC/SER controller across `SegregatedCoupledSolver`, `NewtonRaphsonSolver`, and `TransientSolver` (`pseudo_dts="auto"`, backend `LinearSolveStats` pre-emptive diagonal-dominance control, persistent per-group adaptation, and limit-cycle/sanity checks), plus VPS-friendly `telemetry.jsonl` monitoring (for remote/mobile plotting) and hot-reloaded `control.json` steering (live parameter overrides, on-demand VTU checkpoints, graceful early stop). |
| 3 | **Adaptive time-stepping & temporal error control** (`TransientSolver`) | 5/5 | 2/5 (Low–Med) | Automatic `dt` selection with `dt_min`/`dt_max` bounds, PI / step-doubling or embedded temporal error estimation, and automatic step rejection/halving upon slow or failed nonlinear iterations. |

### Mid-Term Capabilities

| # | Feature | Feasibility | Effort | Scope & Technical Notes |
|---:|---|:---:|:---:|---|
| 4 | **Finite-Time Lyapunov Exponents (FTLE)** | 4/5 | 2.5/5 (Med) | Lagrangian RK4 particle advection over transient velocity snapshots + Cauchy–Green strain eigenvalues, with Numba-accelerated unstructured point location. |
| 5 | **IMEX / operator-splitting time integration** | 4/5 | 3/5 (Med) | Mixed implicit/explicit schemes and fractional-step Navier–Stokes (Chorin–Temam / rotational incremental pressure correction). |
| 6 | **Spectral elements (GLL)** | 4/5 | 3/5 (Med) | Arbitrary-order tensor-product Gauss–Lobatto–Legendre basis and quadrature built on AWKT's `ReferenceElement` and `QuadratureRule` abstractions, with optional sum-factorization. |
| 7 | **JIT-compiled materials & Numba weak-form kernels** | 4/5 | 3.5/5 (Med–High) | `@njit` / `@cfunc` protocol for user-defined field-dependent material laws and compiled quadrature-point weak-form loops to eliminate Python-side assembly overhead on large 3D meshes (extending the cached `CoolProp` table optimization). |
| 8 | **Discontinuous Galerkin (DG) for transport** | 4/5 | 3.5/5 (Med–High) | Higher-order ($p \ge 1$) element-local discontinuous `DOFManager` numbering, upwind / Lax–Friedrichs / SIPG interior-facet fluxes, and slope limiters for steep gradients/shocks. |

### Long-Term Milestones

| # | Feature | Feasibility | Effort | Scope & Technical Notes |
|---:|---|:---:|:---:|---|
| 9 | **Reacting flows & chemical kinetics** | 3.5/5 | 4/5 (High) | Multi-species transport, stoichiometric heat release via `chemicals` combustion/reaction data, Arrhenius rates, operator-split stiff ODE sub-stepping, and optional `Cantera` mechanisms. |
| 10 | **General N-phase multiphase, interface tracking & poro-viscoelasticity** | 3/5 | 4.5/5 (High) | Volume-fraction transport, interphase mass/heat/species transfer, Euler–Euler & Darcy–Brinkman coupling, VOF / Level-Set / phase-field swelling, finite-strain viscoelasticity, and continuum damage. |
| 11 | **Solution-driven AMR & dynamic remeshing** | 2.5/5 | 5/5 (Very High) | Error estimators, hanging-node constraints or conforming simplex bisection for shocks/steep gradients, ALE mesh motion, and dynamic remeshing with conservative field transfer. |


