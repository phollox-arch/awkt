# AWKT

**AWKT** is a modular Python finite element solver for coupled multiphysics problems, featuring:

- **Mesh & Geometry (`awkt.mesh`)**: 1D/2D/3D linear and quadratic Lagrange elements (`line2`/`line3`, `tri3`/`tri6`, `quad4`/`quad8`/`quad9`, `tet4`/`tet10`, `hex8`/`hex20`/`hex27`), extensible `ReferenceElement` and `QuadratureRule` abstractions (ready for spectral/GLL elements), and Gmsh physical tag support.
- **Materials (`awkt.materials`)**: `MaterialDB` associating materials to `(domain_tag, weak_form)` pairs rather than geometry directly, with support for constant tensors and field-dependent properties (e.g. $k(T)$).
- **Weak Forms (`awkt.weak_forms`)**: Residual/Jacobian/Mass formulation for linear, nonlinear, transient, and eigenvalue problems, including coupled multiphysics (`ThermoElasticityForm`) and mixed boundary conditions (`RobinBCForm`, `NeumannFluxForm`).
- **DOFs & Numba Assembly (`awkt.dof`, `awkt.assembly`)**: Monolithic `DOFManager` and Numba `@njit(parallel=True)` colored sparse CSR assembly + isoparametric Jacobian kernels, with symmetric Dirichlet elimination.
- **Solvers & I/O (`awkt.solvers`, `awkt.io`)**: `SciPyBackend` (`spsolve`, iterative Krylov, `eigsh`) and `PETScBackend` (`petsc4py`) behind a unified `LinearBackend`, plus Gmsh `.msh` reader and VTK/VTU writer.

## Quickstart

```bash
chmod +x scripts/setup_venv.sh
./scripts/setup_venv.sh
source .venv/bin/activate
pytest
```

## Why "AWKT"?

**AWKT** is a phonetic, technical way to say *Aguacate*—Spanish for avocado—because avocados are good for everyone.

As a backronym, **AWKT** stands for **A**ccelerated **W**eak-form **K**ernel **T**oolkit, reflecting its Numba-accelerated kernels and weak-form-driven multiphysics architecture.
