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

"""Tests for steady IncompressibleNavierStokesForm, SuperLU reuse, and BiCGSTAB."""

from __future__ import annotations

import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    SciPyBackend,
)
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _assert_jacobian_matches_fd(asm: Assembler, u: np.ndarray, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    """Verify assembled analytical Jacobian against central finite differences of residual."""
    J_ana, _ = asm.assemble_system(u=u)
    J_dense = J_ana.toarray()
    n = asm.dof_manager.n_dofs
    J_fd = np.zeros((n, n), dtype=np.float64)
    eps = 1e-7
    for j in range(n):
        du = np.zeros(n, dtype=np.float64)
        du[j] = eps
        Rp = asm.assemble_residual(u=u + du)
        Rm = asm.assemble_residual(u=u - du)
        J_fd[:, j] = (Rp - Rm) / (2.0 * eps)
    np.testing.assert_allclose(J_dense, J_fd, rtol=rtol, atol=atol)


def test_navier_stokes_jacobian_matches_fd() -> None:
    """Verify IncompressibleNavierStokesForm analytical tangent in 2D and 3D."""
    rng = np.random.default_rng(99)

    geom_2d = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb_2d = MaterialDB.with_defaults(["water"])
    wf_2d = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb_2d.assign("domain", wf_2d, "water")
    dof_2d = DOFManager(geom_2d, [Field("v", 2), Field("p", 1)])
    asm_2d = Assembler(geom_2d, dof_2d, mdb_2d, [wf_2d])
    _assert_jacobian_matches_fd(asm_2d, rng.standard_normal(dof_2d.n_dofs))

    geom_3d = make_unit_cube_mesh(1, 1, 1, cell_type="hex8")
    mdb_3d = MaterialDB()
    mdb_3d.define_material("viscous", rho=1.5, mu=0.25, body_force=np.array([0.2, -0.3, 0.1]))
    wf_3d = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb_3d.assign("domain", wf_3d, "viscous")
    dof_3d = DOFManager(geom_3d, [Field("v", 3), Field("p", 1)])
    asm_3d = Assembler(geom_3d, dof_3d, mdb_3d, [wf_3d])
    _assert_jacobian_matches_fd(asm_3d, rng.standard_normal(dof_3d.n_dofs))


def test_navier_stokes_couette_exact_from_zero() -> None:
    """Solve 2D Couette shear flow v=(y, 0), p=0 starting from u0=0."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.1)

    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb.assign("domain", wf, "fluid")
    dof_mgr = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    def v_couette(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact Couette shear velocity (y, 0)."""
        return np.column_stack((coords[:, 1], np.zeros(coords.shape[0])))

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_couette),
        DirichletBC("p", boundaries=("left",), value=0.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-11, atol=1e-11)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged

    np.testing.assert_allclose(dof_mgr.extract_field(sol, "v"), v_couette(geom.coords), atol=1e-11)
    np.testing.assert_allclose(dof_mgr.extract_field(sol, "p"), 0.0, atol=1e-11)


def test_navier_stokes_kovasznay_flow_and_modified_newton_lu_reuse() -> None:
    """Verify 2D Kovasznay flow MMS with full Newton, LU reuse, and BiCGSTAB+ILU."""
    re = 20.0
    rho = 1.0
    mu = 1.0 / re
    lam = 0.5 * re - np.sqrt(0.25 * re * re + 4.0 * np.pi * np.pi)

    def v_kov(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact 2D Kovasznay velocity field."""
        x, y = coords[:, 0], coords[:, 1]
        exp_lx = np.exp(lam * x)
        return np.column_stack((
            1.0 - exp_lx * np.cos(2.0 * np.pi * y),
            (lam / (2.0 * np.pi)) * exp_lx * np.sin(2.0 * np.pi * y),
        ))

    def p_kov(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact 2D Kovasznay pressure field."""
        return 0.5 * (1.0 - np.exp(2.0 * lam * coords[:, 0]))

    geom = make_unit_square_mesh(14, 14, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=mu)

    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb.assign("domain", wf, "fluid")
    dof_mgr = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_kov),
        DirichletBC("p", boundaries=("left",), value=p_kov),
    ]

    # 1. Full Newton with default spsolve (SuperLU)
    full_newton = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, max_iter=20)
    sol_full = full_newton.solve(bcs=bcs)
    assert full_newton.last_info is not None and full_newton.last_info.converged
    np.testing.assert_allclose(dof_mgr.extract_field(sol_full, "v"), v_kov(geom.coords), atol=8e-3)
    np.testing.assert_allclose(dof_mgr.extract_field(sol_full, "p"), p_kov(geom.coords), atol=5e-2)

    # 2. Modified Newton / Shamanskii with explicit SuperLU reuse (jacobian_rebuild_freq=3)
    mod_newton = NewtonRaphsonSolver(
        asm,
        backend=SciPyBackend(method="splu"),
        rtol=1e-10,
        atol=1e-10,
        max_iter=30,
        jacobian_rebuild_freq=3,
    )
    sol_mod = mod_newton.solve(bcs=bcs)
    assert mod_newton.last_info is not None and mod_newton.last_info.converged
    assert mod_newton.last_info.jacobian_builds < mod_newton.last_info.iterations
    np.testing.assert_allclose(sol_mod, sol_full, atol=1e-8)

    # 3. Iterative SciPy BiCGSTAB with ILU preconditioner
    iter_newton = NewtonRaphsonSolver(
        asm,
        backend=SciPyBackend(method="bicgstab", preconditioner="ilu", rtol=1e-10, maxiter=2000),
        rtol=1e-9,
        atol=1e-9,
        max_iter=20,
    )
    sol_iter = iter_newton.solve(bcs=bcs)
    assert iter_newton.last_info is not None and iter_newton.last_info.converged
    np.testing.assert_allclose(sol_iter, sol_full, atol=1e-7)
