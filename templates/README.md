# AWKT Simulation Script Templates

This directory contains **non-executable starter templates** that mirror the standard AWKT simulation workflow (`Geometry` -> `MaterialDB` -> `DOFManager` -> `WeakForm` -> `DirichletBC` -> `Assembler` -> `Solver` -> `ParaView` `.vtu`/`.pvd` output).

Copy the template closest to your problem into a new script, remove or fill in the commented `# TODO:` blocks for your mesh and physics, and run it with Python:

| Template | Solver Path | Typical Use Cases |
| --- | --- | --- |
| [`01_linear_static_template.py`](./01_linear_static_template.py) | `LinearStaticSolver` | Steady heat conduction (`k` constant), linear elasticity, electrostatics, 2D/3D magnetostatics, structural beams/pipes/shells |
| [`02_steady_nonlinear_template.py`](./02_steady_nonlinear_template.py) | `NewtonRaphsonSolver` / `SegregatedCoupledSolver` | Steady incompressible Navier–Stokes, non-Newtonian flow, RANS turbulence (SA / `k-ω SST`), Stefan–Boltzmann / P1 radiation, Neo-Hookean hyperelasticity, `CoolProp` boiling |
| [`03_transient_template.py`](./03_transient_template.py) | `TransientSolver` (`theta` method) | Transient heat diffusion, unsteady vortex shedding, 3D LES turbulence (`LESNavierStokesForm`), structural dynamics, `.pvd` snapshot series |
| [`04_3d_petsc_template.py`](./04_3d_petsc_template.py) | `PETScBackend` (`petsc4py` KSP/PC) | Large 3D tetrahedral/hexahedral meshes using iterative Krylov solvers (`gmres`, `cg`, `bicgstab`) with PETSc preconditioners (`ilu`, `hypre`, `gamg`) |

See [`docs/README.md`](../docs/README.md) for the toolbox physics primer and [`docs/examples/01_running_awkt.md`](../docs/examples/01_running_awkt.md) for the Gmsh-to-ParaView guide.
