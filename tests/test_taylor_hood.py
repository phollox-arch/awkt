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

"""Verification tests for LBB-stable mixed-order Taylor-Hood elements (P2-P1, Q2-Q1, hex27-hex8)."""

from __future__ import annotations

import numpy as np

from awkt import (
    Assembler,
    DirichletBC,
    DOFManager,
    EigenSolver,
    ElementBlock,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    RANSNavierStokesForm,
)
from tests.conftest import make_unit_square_mesh


def _central_fd_jacobian(asm: Assembler, u: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute central finite-difference Jacobian for verification."""
    n = u.size
    J_fd = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        du = np.zeros(n, dtype=np.float64)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    return J_fd


def _make_hex27_cube_mesh(nx: int = 2, ny: int = 2, nz: int = 2) -> Geometry:
    """Build a structured 3D unit-cube mesh of ``hex27`` elements with boundary ``quad9`` patches."""
    xs = np.linspace(0.0, 1.0, 2 * nx + 1)
    ys = np.linspace(0.0, 1.0, 2 * ny + 1)
    zs = np.linspace(0.0, 1.0, 2 * nz + 1)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))

    ny1, nz1 = 2 * ny + 1, 2 * nz + 1

    def nid(i: int, j: int, k: int) -> int:
        return (i * ny1 + j) * nz1 + k

    # VTK hex27 node ordering matching awkt.mesh.reference_elements
    hex_rows = []
    for ix in range(nx):
        i0, im, i1 = 2 * ix, 2 * ix + 1, 2 * ix + 2
        for iy in range(ny):
            j0, jm, j1 = 2 * iy, 2 * iy + 1, 2 * iy + 2
            for iz in range(nz):
                k0, km, k1 = 2 * iz, 2 * iz + 1, 2 * iz + 2
                hex_rows.append([
                    # 8 corners
                    nid(i0, j0, k0), nid(i1, j0, k0), nid(i1, j1, k0), nid(i0, j1, k0),
                    nid(i0, j0, k1), nid(i1, j0, k1), nid(i1, j1, k1), nid(i0, j1, k1),
                    # 12 mid-edges
                    nid(im, j0, k0), nid(i1, jm, k0), nid(im, j1, k0), nid(i0, jm, k0),
                    nid(im, j0, k1), nid(i1, jm, k1), nid(im, j1, k1), nid(i0, jm, k1),
                    nid(i0, j0, km), nid(i1, j0, km), nid(i1, j1, km), nid(i0, j1, km),
                    # 6 face centers (x-, x+, y-, y+, z-, z+)
                    nid(i0, jm, km), nid(i1, jm, km),
                    nid(im, j0, km), nid(im, j1, km),
                    nid(im, jm, k0), nid(im, jm, k1),
                    # 1 volume center
                    nid(im, jm, km),
                ])

    def _q9(n0, n1, n2, n3, n4, n5, n6, n7, n8):
        return [n0, n1, n2, n3, n4, n5, n6, n7, n8]

    bnd_rows = []
    bnd_tags = []
    # x=0 (left, tag 10), x=1 (right, tag 11)
    for iy in range(ny):
        j0, jm, j1 = 2 * iy, 2 * iy + 1, 2 * iy + 2
        for iz in range(nz):
            k0, km, k1 = 2 * iz, 2 * iz + 1, 2 * iz + 2
            bnd_rows.append(_q9(nid(0, j0, k0), nid(0, j0, k1), nid(0, j1, k1), nid(0, j1, k0),
                                nid(0, j0, km), nid(0, jm, k1), nid(0, j1, km), nid(0, jm, k0), nid(0, jm, km)))
            bnd_tags.append(10)
            i_end = 2 * nx
            bnd_rows.append(_q9(nid(i_end, j0, k0), nid(i_end, j1, k0), nid(i_end, j1, k1), nid(i_end, j0, k1),
                                nid(i_end, jm, k0), nid(i_end, j1, km), nid(i_end, jm, k1), nid(i_end, j0, km), nid(i_end, jm, km)))
            bnd_tags.append(11)
    # y=0, y=1, z=0, z=1 (walls, tag 12)
    for ix in range(nx):
        i0, im, i1 = 2 * ix, 2 * ix + 1, 2 * ix + 2
        for iz in range(nz):
            k0, km, k1 = 2 * iz, 2 * iz + 1, 2 * iz + 2
            for jj in (0, 2 * ny):
                bnd_rows.append(_q9(nid(i0, jj, k0), nid(i1, jj, k0), nid(i1, jj, k1), nid(i0, jj, k1),
                                    nid(im, jj, k0), nid(i1, jj, km), nid(im, jj, k1), nid(i0, jj, km), nid(im, jj, km)))
                bnd_tags.append(12)
        for iy in range(ny):
            j0, jm, j1 = 2 * iy, 2 * iy + 1, 2 * iy + 2
            for kk in (0, 2 * nz):
                bnd_rows.append(_q9(nid(i0, j0, kk), nid(i1, j0, kk), nid(i1, j1, kk), nid(i0, j1, kk),
                                    nid(im, j0, kk), nid(i1, jm, kk), nid(im, j1, kk), nid(i0, jm, kk), nid(im, jm, kk)))
                bnd_tags.append(12)

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("hex27", np.array(hex_rows, dtype=np.int64), np.ones(len(hex_rows), dtype=np.int64)),
            ElementBlock("quad9", np.array(bnd_rows, dtype=np.int64), np.array(bnd_tags, dtype=np.int64)),
        ],
        physical_names={"domain": (1, 3), "left": (10, 2), "right": (11, 2), "walls": (12, 2)},
    )


def test_taylor_hood_q2q1_and_p2p1_exact_poiseuille_without_stabilization() -> None:
    """LBB-stable Q2-Q1 (quad9) and P2-P1 (tri6) reproduce quadratic Poiseuille with stabilization=False."""
    mu = 0.5
    for cell_type in ("quad9", "tri6"):
        nx, ny = 3, 3
        geom = make_unit_square_mesh(nx, ny, cell_type=cell_type)
        dm = DOFManager(geom, [Field("v", 2), Field("p", 1, order=1)])

        # Corner-only pressure DOF count == (nx + 1) * (ny + 1)
        p_slice = dm.field_slices["p"]
        assert (p_slice.stop - p_slice.start) == (nx + 1) * (ny + 1)
        v_slice = dm.field_slices["v"]
        assert (v_slice.stop - v_slice.start) == 2 * geom.n_nodes

        mdb = MaterialDB()
        mdb.define_material("fluid", rho=1.0, mu=mu)
        wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=False)
        mdb.assign("domain", wf, "fluid")
        asm = Assembler(geom, dm, mdb, [wf])

        def v_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
            return np.column_stack((c[:, 1] * (1.0 - c[:, 1]), np.zeros(c.shape[0])))

        def p_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
            return 2.0 * mu * (1.0 - c[:, 0])

        bcs = [
            DirichletBC("v", boundaries=("left", "bottom", "top"), value=v_ex),
            DirichletBC("v", boundaries=("right",), components=(1,), value=0.0),
            DirichletBC("p", boundaries=("right",), value=0.0),
        ]
        solver = NewtonRaphsonSolver(asm, rtol=1e-12, atol=1e-13, max_iter=15, verbose=False)
        sol = solver.solve(bcs=bcs)
        assert solver.last_info is not None and solver.last_info.converged

        v_sol = dm.extract_field(sol, "v")
        p_sol = dm.extract_field(sol, "p")  # linear interpolation onto all nodes including mid-edge/center
        np.testing.assert_allclose(v_sol, v_ex(geom.coords), atol=1e-10)
        np.testing.assert_allclose(p_sol, p_ex(geom.coords), atol=1e-10)


def test_taylor_hood_exact_fd_jacobians_and_lsa_without_pspg() -> None:
    """Verify Q2-Q1 exact FD Jacobian (unstabilized, SUPG-only, full stab, RANS) and PSPG-free LSA."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad9")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1, order=1)])
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.1)

    rng = np.random.default_rng(42)
    u = 0.3 + 0.2 * rng.standard_normal(dm.n_dofs)

    for stab, pspg in ((False, 0.0), (True, 0.0), (True, 1.0)):
        wf = IncompressibleNavierStokesForm(
            "v", "p", domains=("domain",), stabilization=stab, pspg_scale=pspg
        )
        mdb.assign("domain", wf, "fluid")
        asm = Assembler(geom, dm, mdb, [wf])
        J = asm.assemble_jacobian(u=u).toarray()
        J_fd = _central_fd_jacobian(asm, u)
        rel = float(np.linalg.norm(J - J_fd) / np.linalg.norm(J_fd))
        assert rel < 1e-7, f"Q2-Q1 (stab={stab}, pspg={pspg}) rel_err={rel:.3e}"

    # Verify RANSNavierStokesForm supports Taylor-Hood too
    dm_r = DOFManager(geom, [Field("v", 2), Field("p", 1, order=1), Field("nu_tilde", 1)])
    wf_r = RANSNavierStokesForm("v", "p", domains=("domain",), turb_model="spalart_allmaras", rho=1.0, mu=0.05, stabilization=False)
    mdb.assign("domain", wf_r, "fluid")
    asm_r = Assembler(geom, dm_r, mdb, [wf_r])
    u_r = 0.2 + 0.1 * rng.random(dm_r.n_dofs)
    Jr = asm_r.assemble_jacobian(u=u_r).toarray()
    Jr_fd = _central_fd_jacobian(asm_r, u_r)
    assert np.linalg.norm(Jr - Jr_fd) / np.linalg.norm(Jr_fd) < 1e-7

    # Verify PSPG-free Taylor-Hood Linear Stability Analysis on stable Poiseuille flow
    wf_lsa = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=False)
    mdb.assign("domain", wf_lsa, "fluid")
    asm_lsa = Assembler(geom, dm, mdb, [wf_lsa])
    bcs = [
        DirichletBC(
            "v",
            boundaries=("left", "bottom", "top"),
            value=lambda c, _t=0.0: np.column_stack((c[:, 1] * (1.0 - c[:, 1]), np.zeros(len(c)))),
        ),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    u0 = NewtonRaphsonSolver(asm_lsa, rtol=1e-11, verbose=False).solve(bcs=bcs)
    evals, modes = EigenSolver(asm_lsa).solve_stability(u0, n_modes=3, bcs=bcs, sigmas=(0.0j,))
    assert evals.size >= 2
    assert np.all(np.isfinite(evals))
    assert np.max(np.real(evals)) < 0.0
    d_dofs, _, _ = dm.collect_dirichlet(bcs)
    np.testing.assert_allclose(modes[d_dofs, :], 0.0, atol=1e-13)


def test_taylor_hood_3d_hex27_hex8_exact_poiseuille_and_fd_jacobian() -> None:
    """3D Taylor-Hood (hex27 velocity + hex8 corner pressure) solves exact duct flow without stabilization."""
    geom = _make_hex27_cube_mesh(2, 2, 1)
    assert geom.check_quality().is_valid
    dm = DOFManager(geom, [Field("v", 3), Field("p", 1, order=1)])
    assert (dm.field_slices["p"].stop - dm.field_slices["p"].start) == 3 * 3 * 2
    assert (dm.field_slices["v"].stop - dm.field_slices["v"].start) == 3 * geom.n_nodes

    mu = 0.25
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=mu)
    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=False)
    mdb.assign("domain", wf, "fluid")
    asm = Assembler(geom, dm, mdb, [wf])

    # Exact quadratic 3D Poiseuille solution: v_x = y(1-y), v_y = v_z = 0, p = 2*mu*(1-x)
    def v_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return np.column_stack((c[:, 1] * (1.0 - c[:, 1]), np.zeros(len(c)), np.zeros(len(c))))

    def p_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return 2.0 * mu * (1.0 - c[:, 0])

    bcs = [
        DirichletBC("v", boundaries=("left", "walls"), value=v_ex),
        DirichletBC("v", boundaries=("right",), components=(1, 2), value=0.0),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    sol = NewtonRaphsonSolver(asm, rtol=1e-11, atol=1e-12, verbose=False).solve(bcs=bcs)
    np.testing.assert_allclose(dm.extract_field(sol, "v"), v_ex(geom.coords), atol=1e-10)
    np.testing.assert_allclose(dm.extract_field(sol, "p"), p_ex(geom.coords), atol=1e-10)


def test_lsa_warns_on_pspg_stabilization() -> None:
    """EigenSolver.solve_stability warns when PSPG stabilization is active."""
    import pytest

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.2)
    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True, pspg_scale=1.0)
    mdb.assign("domain", wf, "fluid")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("v", boundaries=("left", "bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    u0 = np.zeros(dm.n_dofs, dtype=np.float64)
    with pytest.warns(UserWarning, match="PSPG"):
        EigenSolver(asm).solve_stability(u0, n_modes=2, bcs=bcs, sigmas=(0.0j,))

    # FD Jacobian check on 3D hex27-hex8
    rng = np.random.default_rng(11)
    u = 0.2 + 0.1 * rng.standard_normal(dm.n_dofs)
    J = asm.assemble_jacobian(u=u).toarray()
    J_fd = _central_fd_jacobian(asm, u)
    assert np.linalg.norm(J - J_fd) / np.linalg.norm(J_fd) < 1e-7
