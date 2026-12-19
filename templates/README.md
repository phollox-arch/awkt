# AWKT Simulation Script Templates

This directory contains **non-executable starter templates** that mirror the standard AWKT simulation workflow (`Geometry` -> `MaterialDB` -> `DOFManager` -> `WeakForm` -> `DirichletBC` -> `Assembler` -> `Solver` -> `ParaView` `.vtu`/`.pvd` output).

Copy the template closest to your problem into a new script, remove or fill in the commented `# TODO:` blocks for your mesh and physics, and run it with Python:

| Template | Solver Path | Typical Use Cases |
| --- | --- | --- |
| [`01_linear_static_template.py`](./01_linear_static_template.py) | `LinearStaticSolver` | Steady heat conduction (`k` constant), linear elasticity, electrostatics, 2D/3D magnetostatics, structural beams/pipes/shells |
| [`02_steady_nonlinear_template.py`](./02_steady_nonlinear_template.py) | `NewtonRaphsonSolver` / `SegregatedCoupledSolver` | Steady incompressible Navier–Stokes, non-Newtonian flow, RANS turbulence (SA / `k-ω SST`), Stefan–Boltzmann / P1 radiation, Neo-Hookean hyperelasticity, `CoolProp` boiling |
| [`03_transient_template.py`](./03_transient_template.py) | `TransientSolver` (`theta` method) | Transient heat diffusion, unsteady vortex shedding, 3D LES turbulence (`LESNavierStokesForm`), structural dynamics, `.pvd` snapshot series |
| [`04_3d_petsc_template.py`](./04_3d_petsc_template.py) | `PETScBackend` (`petsc4py` KSP/PC) | Large 3D tetrahedral/hexahedral meshes using iterative Krylov solvers (`gmres`, `cg`, `bicgstab`) with PETSc preconditioners (`ilu`, `hypre`, `gamg`) |
| [`05_rans_warmstart_headless_template.py`](./05_rans_warmstart_headless_template.py) | `SegregatedCoupledSolver` + `SolverMonitor` | 3D RANS (`SST-CC`, `log_omega=True`), VTU warm-starting (`initialize_vector`), per-group `ASM+ILU`/`LU` PETSc backends, `pseudo_dts="auto"`, headless `telemetry.jsonl`/`telemetry.csv`/`control.json`, and `Q`/`lambda2`/`Delta` vortex export |
| [`06_thermoelastic_solids_template.py`](./06_thermoelastic_solids_template.py) | `NewtonRaphsonSolver` (`pseudo_dt="auto"`) | Temperature-dependent solid mechanics & thermoelasticity using AWKT's 20-solid open-source catalog (`add_solid_material`) or custom CSV tables (`load_solid_material_csv`) + `compute_stress_strain` |

See [`docs/README.md`](../docs/README.md) for the toolbox physics primer and [`docs/examples/01_running_awkt.md`](../docs/examples/01_running_awkt.md) for the Gmsh-to-ParaView guide.
