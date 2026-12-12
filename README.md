<div align="center">
  <img src="awkt_logo.png" alt="AWKT logo" width="200">
  <h1>AWKT: Accelerated Weak-form Kernel Toolkit</h1>
  <p><i>Aguacate</i> is good.</p>
</div>

# AWKT

**AWKT** is a modular Python finite element solver for coupled multiphysics problems, featuring:

- **Mesh & Geometry (`awkt.mesh`)**: 1D/2D/3D linear and quadratic Lagrange elements (`line2`/`line3`, `tri3`/`tri6`, `quad4`/`quad8`/`quad9`, `tet4`/`tet10`, `hex8`/`hex20`/`hex27`), extensible `ReferenceElement` and `QuadratureRule` abstractions (ready for spectral/GLL elements), and Gmsh physical tag support.
- **Materials (`awkt.materials`)**: `MaterialDB` associating materials to `(domain_tag, weak_form)` pairs rather than geometry directly, built-in SI presets (`water`, `air`, `steel`, `aluminum`, `copper`), constant tensors, field-dependent properties (e.g. `k(T)`), and `CoolProp`-backed thermodynamic/transport properties.
- **Weak Forms (`awkt.weak_forms`)**: Residual/Jacobian/Mass formulation for linear, nonlinear, transient, and eigenvalue problems, including coupled multiphysics (`ThermoElasticityForm`), steady incompressible Euler (`IncompressibleEulerForm`), per-element (DG0) 2nd-order tensor transport (`TensorTransportVolumeForm`, `TensorUpwindInterfaceForm`, `TensorBoundaryFluxForm`), and mixed boundary conditions (`RobinBCForm`, `NeumannFluxForm`).
- **DOFs & Numba Assembly (`awkt.dof`, `awkt.assembly`)**: Monolithic `DOFManager` (nodal and element-wise DG0 DOFs) and Numba `@njit(parallel=True)` colored sparse CSR assembly + isoparametric Jacobian & facet kernels, with symmetric Dirichlet elimination.
- **Solvers & I/O (`awkt.solvers`, `awkt.io`)**: `SciPyBackend` (`spsolve`, iterative Krylov, `eigsh`) and `PETScBackend` (`petsc4py`) behind a unified `LinearBackend`, plus Gmsh `.msh` reader and VTK/VTU writer.

## Requirements

- Python `>= 3.10`
- Core dependencies: `numpy`, `scipy`, `numba`, `meshio`, `CoolProp`
- Optional extras: `pytest` / `pytest-cov` (`[dev]`), `gmsh` (`[gmsh]`), `petsc4py` + `mpi4py` (`[petsc]`)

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
