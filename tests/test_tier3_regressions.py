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

"""Regression tests for Tier 3 curved facets, MITC4 shell, line3 shear, and P2/Q2 viscous SUPG/PSPG."""

from __future__ import annotations

import numpy as np

from awkt import (
    Assembler,
    DirichletBC,
    DOFManager,
    ElementBlock,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,
    MaterialDB,
    MindlinShellForm,
    NewtonRaphsonSolver,
    TimoshenkoBeamForm,
)
from awkt.mesh.facets import extract_boundary_facets
from tests.conftest import make_unit_square_mesh


def test_curved_quadratic_boundary_facet_arc_length_and_qp_coords() -> None:
    """Curved quad9 boundary facet integrates exact parabolic arc length and places QPs on the curve."""
    h = 0.2
    coords = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, -h],
            [1.0, 0.5],
            [0.5, 1.0],
            [0.0, 0.5],
            [0.5, 0.5],
        ],
        dtype=np.float64,
    )
    vol = ElementBlock("quad9", np.arange(9, dtype=np.int64)[None, :], np.array([1], dtype=np.int64))
    bnd = ElementBlock("line3", np.array([[0, 1, 4]], dtype=np.int64), np.array([12], dtype=np.int64))
    geom = Geometry(coords=coords, blocks=[vol, bnd], physical_names={"domain": (1, 2), "bottom": (12, 1)})

    batches = extract_boundary_facets(geom, boundary_domains=("bottom",), volume_domains=("domain",))
    assert len(batches) == 1
    s, w = np.polynomial.legendre.leggauss(60)
    length_exact = float(np.sum(w * np.sqrt(0.25 + (2.0 * h * s) ** 2)))
    np.testing.assert_allclose(batches[0].jxw.sum(), length_exact, rtol=1e-3)
    x = batches[0].qp_coords[..., 0]
    y = batches[0].qp_coords[..., 1]
    np.testing.assert_allclose(y, -h * (1.0 - (2.0 * x - 1.0) ** 2), atol=1e-12)


def test_mitc4_free_quad4_shell_has_exactly_six_rigid_body_modes() -> None:
    """MITC4 quad4 Mindlin shell has exactly 6 zero rigid-body modes (no w-hourglass mode) and K*u == R."""
    sq = make_unit_square_mesh(4, 4, cell_type="quad4")
    coords3 = np.column_stack((sq.coords, np.zeros(sq.n_nodes)))
    geom = Geometry(coords=coords3, blocks=sq.blocks, physical_names={"shell": (1, 2)})
    mdb = MaterialDB()
    mdb.define_material("plate", E=1.0, nu=0.3, thickness=0.2)
    wf = MindlinShellForm("u", domains=("shell",), thickness=0.2, E=1.0, nu=0.3)
    mdb.assign("shell", wf, "plate")
    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [wf])
    K = asm.assemble_jacobian().toarray()
    lam = np.linalg.eigvalsh(0.5 * (K + K.T))
    n_zero = int(np.sum(np.abs(lam) < 1e-9 * lam.max()))
    assert n_zero == 6

    # Verify exact linear residual-stiffness consistency R(u) == K @ u
    rng = np.random.default_rng(42)
    u = rng.standard_normal(dm.n_dofs)
    np.testing.assert_allclose(asm.assemble_residual(u=u), K @ u, rtol=1e-11, atol=1e-11)


def test_line3_timoshenko_beam_has_no_spurious_shear_mode() -> None:
    """Free 2D line3 Timoshenko beam with 2-point shear has exactly 3 rigid-body modes (no spurious mode)."""
    x = np.linspace(0.0, 2.0, 5)
    coords = np.column_stack((x, np.zeros_like(x)))
    # Two line3 elements: [0, 2, 1] and [2, 4, 3]
    conn = np.array([[0, 2, 1], [2, 4, 3]], dtype=np.int64)
    geom = Geometry(
        coords=coords,
        blocks=[ElementBlock("line3", conn, np.ones(2, dtype=np.int64))],
        physical_names={"beam": (1, 1)},
    )
    mdb = MaterialDB()
    mdb.define_material("steel", E=200e9, nu=0.3)
    wf = TimoshenkoBeamForm("u", domains=("beam",), area=0.01, I_z=1e-4, E=200e9, nu=0.3)
    mdb.assign("beam", wf, "steel")
    dm = DOFManager(geom, [Field("u", 3)])
    asm = Assembler(geom, dm, mdb, [wf])
    K = asm.assemble_jacobian().toarray()
    lam = np.linalg.eigvalsh(0.5 * (K + K.T))
    n_zero = int(np.sum(np.abs(lam) < 1e-9 * lam.max()))
    assert n_zero == 3

    rng = np.random.default_rng(5)
    u = rng.standard_normal(dm.n_dofs)
    np.testing.assert_allclose(asm.assemble_residual(u=u), K @ u, rtol=1e-11, atol=1e-7)


def test_stabilized_q2q2_navier_stokes_reproduces_poiseuille_and_exact_fd_jacobian() -> None:
    """Q2/Q2 Navier-Stokes with viscous strong residual reproduces parabolic Poiseuille and exact FD Jacobian."""
    mu = 1.0
    geom = make_unit_square_mesh(3, 3, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=mu)
    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb.assign("domain", wf, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    def v_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return np.column_stack((c[:, 1] ** 2, np.zeros(c.shape[0])))

    def p_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return 2.0 * mu * c[:, 0]

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_ex),
        DirichletBC("p", boundaries=("left",), value=p_ex),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-12, atol=1e-13, max_iter=30, verbose=False)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    np.testing.assert_allclose(dm.extract_field(sol, "v"), v_ex(geom.coords), atol=1e-8)
    np.testing.assert_allclose(dm.extract_field(sol, "p"), p_ex(geom.coords), atol=1e-8)

    # Check analytic Jacobian with viscous Hessian terms against central FD on a small quad9 mesh
    geom_fd = make_unit_square_mesh(1, 1, cell_type="quad9")
    dm_fd = DOFManager(geom_fd, [Field("v", 2), Field("p", 1)])
    asm_fd = Assembler(geom_fd, dm_fd, mdb, [wf])
    rng = np.random.default_rng(13)
    u = 0.5 + 0.3 * rng.standard_normal(dm_fd.n_dofs)
    J = asm_fd.assemble_jacobian(u=u).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm_fd.n_dofs):
        du = np.zeros(dm_fd.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm_fd.assemble_residual(u=u + du) - asm_fd.assemble_residual(u=u - du)) / (2.0 * eps)
    np.testing.assert_allclose(J, J_fd, rtol=1e-5, atol=1e-6)
