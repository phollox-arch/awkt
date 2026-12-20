# Copyright 2026 Felix Salazar
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional integration tests for PETScBackend (petsc4py) and SLEPc (slepc4py)."""

from __future__ import annotations

import importlib
import warnings
import numpy as np
import pytest

from awkt import (
    Assembler,
    ConvectionDiffusionForm,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    EigenSolver,
    Field,
    IncompressibleNavierStokesForm,
    LinearStaticSolver,
    MaterialDB,
    NewtonRaphsonSolver,
    PETScBackend,
    SciPyBackend,
)
from tests.conftest import make_unit_square_mesh


_COMPILED_SUBMODULES = {
    "petsc4py": "petsc4py.PETSc",
    "slepc4py": "slepc4py.SLEPc",
}


def _require_optional_pkg(module_name: str, extra_name: str) -> None:
    """Warn and skip (never error) when an optional PETSc/SLEPc backend package or MPI runtime is unavailable."""
    target = _COMPILED_SUBMODULES.get(module_name, module_name)
    try:
        importlib.import_module(target)
    except (ImportError, OSError) as exc:
        msg = (
            f"Optional dependency '{target}' is unavailable in this environment ({exc}); "
            f"skipping {module_name} backend test (install via `pip install -e .[{extra_name}]`)."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        pytest.skip(msg)


def test_petsc_linear_and_nonlinear_navier_stokes() -> None:
    """Verify PETScBackend KSP linear static and Newton Navier-Stokes solves match SciPyBackend."""
    _require_optional_pkg("petsc4py", "petsc")

    # 1. Symmetric Poisson solve via CG + ILU
    geom = make_unit_square_mesh(8, 8, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("solid", k=2.0, Q=1.0, rho=1.0, cp=1.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "solid")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("T", boundaries=("left", "right", "bottom", "top"), value=0.0)]

    sol_scipy = LinearStaticSolver(asm, backend=SciPyBackend()).solve(bcs=bcs)
    sol_petsc = LinearStaticSolver(asm, backend=PETScBackend(ksp_type="cg", pc_type="ilu")).solve(
        bcs=bcs
    )
    np.testing.assert_allclose(sol_petsc, sol_scipy, rtol=1e-8, atol=1e-10)

    # 2. Nonlinear incompressible Navier-Stokes Poiseuille channel via GMRES + ILU
    geom_ns = make_unit_square_mesh(8, 4, cell_type="quad4")
    geom_ns.coords[:, 0] *= 2.0
    mdb_ns = MaterialDB()
    mdb_ns.define_material("fluid", rho=1.0, mu=0.1)
    wf_ns = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb_ns.assign("domain", wf_ns, "fluid")
    dm_ns = DOFManager(geom_ns, [Field("v", 2), Field("p", 1)])
    asm_ns = Assembler(geom_ns, dm_ns, mdb_ns, [wf_ns])

    def v_in(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Parabolic channel inflow profile."""
        y = coords[:, 1]
        return np.column_stack((4.0 * y * (1.0 - y), np.zeros_like(y)))

    bcs_ns = [
        DirichletBC("v", boundaries=("left",), value=v_in),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    u_scipy = NewtonRaphsonSolver(asm_ns, backend=SciPyBackend(), rtol=1e-9, verbose=False).solve(
        bcs=bcs_ns
    )
    u_petsc = NewtonRaphsonSolver(
        asm_ns, backend=PETScBackend(ksp_type="gmres", pc_type="ilu", rtol=1e-11), rtol=1e-9, verbose=False
    ).solve(bcs=bcs_ns)
    np.testing.assert_allclose(u_petsc, u_scipy, rtol=1e-6, atol=1e-8)


def test_slepc_symmetric_eigen_matches_scipy() -> None:
    """Verify SLEPc GHEP symmetric modal solve matches SciPyBackend on 2D Dirichlet Laplacian."""
    _require_optional_pkg("petsc4py", "petsc")
    _require_optional_pkg("slepc4py", "slepc")

    geom = make_unit_square_mesh(8, 8, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("dom", k=1.0, rho=1.0, cp=1.0)
    wf = DiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "dom")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("u", boundaries=("left", "right", "bottom", "top"), value=0.0)]

    evals_sci, _ = EigenSolver(asm, backend=SciPyBackend()).solve(n_modes=4, bcs=bcs, sigma=0.0)
    evals_sle, modes_sle = EigenSolver(asm, backend=PETScBackend()).solve(
        n_modes=4, bcs=bcs, sigma=0.0
    )
    np.testing.assert_allclose(evals_sle, evals_sci, rtol=1e-8, atol=1e-8)
    d_dofs, _, _ = dm.collect_dirichlet(bcs)
    np.testing.assert_allclose(modes_sle[d_dofs, :], 0.0, atol=1e-14)


def test_slepc_nonsymmetric_and_navier_stokes_stability() -> None:
    """Verify SLEPc GNHEP handles non-symmetric operators and Navier-Stokes DAE stability."""
    _require_optional_pkg("petsc4py", "petsc")
    _require_optional_pkg("slepc4py", "slepc")

    # 1. Non-symmetric advection-diffusion stability spectrum
    geom_cd = make_unit_square_mesh(16, 4, cell_type="quad4")
    mdb_cd = MaterialDB()
    mdb_cd.define_material("adv", k=0.2, v=[2.0, 0.0], rho=1.0, cp=1.0, Q=0.0)
    wf_cd = ConvectionDiffusionForm("u", domains=("domain",), supg=False)
    mdb_cd.assign("domain", wf_cd, "adv")
    asm_cd = Assembler(geom_cd, DOFManager(geom_cd, [Field("u", 1)]), mdb_cd, [wf_cd])
    bcs_cd = [DirichletBC("u", boundaries=("left", "right"), value=0.0)]

    ev_sci, _ = EigenSolver(asm_cd, backend=SciPyBackend()).solve(
        n_modes=3, bcs=bcs_cd, sigma=-6.0, sign=-1.0
    )
    ev_sle, _ = EigenSolver(asm_cd, backend=PETScBackend()).solve(
        n_modes=3, bcs=bcs_cd, sigma=-6.0, sign=-1.0
    )
    np.testing.assert_allclose(np.sort(np.real(ev_sle)), np.sort(np.real(ev_sci)), rtol=1e-6)

    # 2. Navier-Stokes DAE linear stability (handles complex shift gracefully on real-scalar SLEPc)
    geom_ns = make_unit_square_mesh(8, 4, cell_type="quad4")
    geom_ns.coords[:, 0] *= 2.0
    mdb_ns = MaterialDB()
    mdb_ns.define_material("fluid", rho=1.0, mu=0.1)
    wf_ns = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb_ns.assign("domain", wf_ns, "fluid")
    dm_ns = DOFManager(geom_ns, [Field("v", 2), Field("p", 1)])
    asm_ns = Assembler(geom_ns, dm_ns, mdb_ns, [wf_ns])
    bcs_ns = [
        DirichletBC(
            "v",
            boundaries=("left",),
            value=lambda c, _t=0.0: np.column_stack((4.0 * c[:, 1] * (1.0 - c[:, 1]), np.zeros(len(c)))),
        ),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    u0 = NewtonRaphsonSolver(asm_ns, backend=PETScBackend(), verbose=False).solve(bcs=bcs_ns)
    ev_ns, modes_ns = EigenSolver(asm_ns, backend=PETScBackend()).solve_stability(
        u0, n_modes=4, bcs=bcs_ns, sigmas=(0.0j, 2.0j)
    )
    assert ev_ns.size >= 2
    assert np.all(np.isfinite(ev_ns))
    assert np.real(ev_ns[0]) < 0.0
    d_dofs, _, _ = dm_ns.collect_dirichlet(bcs_ns)
    np.testing.assert_allclose(modes_ns[d_dofs, :], 0.0, atol=1e-14)


def test_slepc_complex_shift_exact_on_real_scalar_petsc() -> None:
    """PETScBackend.solve_eigen honors imaginary shifts even on real-scalar PETSc/SLEPc."""
    import scipy.sparse as sp

    _require_optional_pkg("petsc4py", "petsc")
    _require_optional_pkg("slepc4py", "slepc")

    # Block 2x2 real system with two complex-conjugate pairs: -0.1 +- 3.5j and -0.2 +- 10.0j
    K = sp.csr_matrix(
        np.array(
            [
                [-0.1, 3.5, 0.0, 0.0],
                [-3.5, -0.1, 0.0, 0.0],
                [0.0, 0.0, -0.2, 10.0],
                [0.0, 0.0, -10.0, -0.2],
            ],
            dtype=np.float64,
        )
    )
    M = sp.eye(4, format="csr", dtype=np.float64)
    sigma = 0.0 + 3.5j

    ev_sci, vec_sci = SciPyBackend().solve_eigen(K, M, n_modes=2, sigma=sigma, symmetric=False)
    ev_sle, vec_sle = PETScBackend().solve_eigen(K, M, n_modes=2, sigma=sigma, symmetric=False)

    assert ev_sle.size == 2
    # Must recover the -0.1 +- 3.5j pair targeted by sigma=3.5j rather than falling back to real sigma=0
    idx_sci = np.argsort(np.imag(ev_sci))
    idx_sle = np.argsort(np.imag(ev_sle))
    np.testing.assert_allclose(ev_sle[idx_sle], ev_sci[idx_sci], rtol=1e-10, atol=1e-10)
    for j in range(2):
        res = np.linalg.norm(K @ vec_sle[:, j] - ev_sle[j] * (M @ vec_sle[:, j]))
        assert res < 1e-10


def test_petsc_options_dict_isolation_and_solve() -> None:
    """PETScBackend accepts petsc_options, validates keys eagerly, and applies them cleanly."""
    import scipy.sparse as sp

    # Validation happens before petsc4py import
    try:
        PETScBackend(petsc_options={"": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty petsc_options key.")

    _require_optional_pkg("petsc4py", "petsc")
    A = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(20, 20), format="csr")
    b = np.ones(20, dtype=np.float64)
    be = PETScBackend(
        ksp_type="gmres",
        pc_type="ilu",
        rtol=1e-10,
        petsc_options={
            "ksp_gmres_restart": 50,
            "pc_factor_levels": 1,
            "pc_factor_mat_ordering_type": "rcm",
            "-pc_factor_shift_type": "nonzero",
        },
    )
    assert "pc_factor_shift_type" in be.petsc_options
    x = be.solve_linear(A, b)
    np.testing.assert_allclose(A @ x, b, rtol=1e-9, atol=1e-9)
