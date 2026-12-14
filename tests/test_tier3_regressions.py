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
    LESNavierStokesForm,
    LowMachBoilingFlowForm,
    MaterialDB,
    MindlinShellForm,
    NewtonRaphsonSolver,
    NonNewtonianNavierStokesForm,
    RANSNavierStokesForm,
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


def _central_fd_jacobian(asm: Assembler, u: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute central finite-difference Jacobian for verification."""
    n = u.size
    J_fd = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        du = np.zeros(n, dtype=np.float64)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    return J_fd


def test_q2_variable_viscosity_les_and_bingham_exact_fd_jacobian() -> None:
    """Q2 Smagorinsky LES and Bingham have exact analytic FD Jacobians in both Option A and Option B2."""
    geom = make_unit_square_mesh(1, 1, cell_type="quad9")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    rng = np.random.default_rng(7)
    u = 0.5 + 0.3 * rng.standard_normal(dm.n_dofs)

    # Defaults: Option B2 (True) for LES and NonNewtonian, Option A (False) for constant-mu NS
    assert LESNavierStokesForm("v", "p", domains=("domain",), mu=0.01).variable_viscosity_stabilization is True
    assert NonNewtonianNavierStokesForm("v", "p", domains=("domain",)).variable_viscosity_stabilization is True
    assert IncompressibleNavierStokesForm("v", "p", domains=("domain",), mu=0.01).variable_viscosity_stabilization is False

    for var_visc in (False, True):
        # Smagorinsky LES on Q2
        mdb_les = MaterialDB()
        mdb_les.define_material("air", rho=1.0, mu=0.01)
        wf_les = LESNavierStokesForm(
            "v", "p", domains=("domain",), model="smagorinsky", cs=0.2, mu=0.01,
            stabilization=True, variable_viscosity_stabilization=var_visc,
        )
        mdb_les.assign("domain", wf_les, "air")
        asm_les = Assembler(geom, dm, mdb_les, [wf_les])
        J_les = asm_les.assemble_jacobian(u=u).toarray()
        J_les_fd = _central_fd_jacobian(asm_les, u)
        rel_les = float(np.linalg.norm(J_les - J_les_fd) / np.linalg.norm(J_les_fd))
        assert rel_les < 1e-7, f"Smagorinsky Q2 (var_visc={var_visc}) rel_err={rel_les:.3e}"

        # Bingham non-Newtonian on Q2
        mdb_b = MaterialDB()
        mdb_b.define_material("mud", rho=1.0)
        wf_b = NonNewtonianNavierStokesForm(
            "v", "p", domains=("domain",), model="bingham",
            yield_stress=0.5, plastic_viscosity=0.1, papanastasiou_m=10.0,
            stabilization=True, variable_viscosity_stabilization=var_visc,
        )
        mdb_b.assign("domain", wf_b, "mud")
        asm_b = Assembler(geom, dm, mdb_b, [wf_b])
        J_b = asm_b.assemble_jacobian(u=u).toarray()
        J_b_fd = _central_fd_jacobian(asm_b, u)
        rel_b = float(np.linalg.norm(J_b - J_b_fd) / np.linalg.norm(J_b_fd))
        assert rel_b < 1e-7, f"Bingham Q2 (var_visc={var_visc}) rel_err={rel_b:.3e}"


def test_q2_spatially_varying_mu_and_rans_and_boiling_variable_viscosity() -> None:
    """Option B2 vanishes for constant mu, activates for spatially varying mu(x), and has exact Q2 tangents for RANS and boiling."""
    geom = make_unit_square_mesh(1, 1, cell_type="quad9")
    dm_vp = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    rng = np.random.default_rng(29)
    u_vp = 0.5 + 0.3 * rng.standard_normal(dm_vp.n_dofs)

    # 1. Constant mu: Option A and Option B2 produce identical residuals
    mdb_c = MaterialDB()
    mdb_c.define_material("const", rho=1.0, mu=0.25)
    wf_a = IncompressibleNavierStokesForm("v", "p", domains=("domain",), variable_viscosity_stabilization=False)
    wf_b = IncompressibleNavierStokesForm("v", "p", domains=("domain",), variable_viscosity_stabilization=True)
    mdb_c.assign("domain", wf_a, "const")
    mdb_c.assign("domain", wf_b, "const")
    R_a = Assembler(geom, dm_vp, mdb_c, [wf_a]).assemble_residual(u=u_vp)
    R_b = Assembler(geom, dm_vp, mdb_c, [wf_b]).assemble_residual(u=u_vp)
    np.testing.assert_allclose(R_a, R_b, atol=1e-13, rtol=1e-13)

    # 2. Spatially varying mu(x, y): Option B2 modifies residual and matches FD Jacobian
    mdb_x = MaterialDB()
    mdb_x.define_material("var_mu", rho=1.0, mu=lambda coords: 0.1 + 0.8 * coords[..., 0] + 0.4 * coords[..., 1])
    wf_x_a = IncompressibleNavierStokesForm("v", "p", domains=("domain",), variable_viscosity_stabilization=False)
    wf_x_b = IncompressibleNavierStokesForm("v", "p", domains=("domain",), variable_viscosity_stabilization=True)
    mdb_x.assign("domain", wf_x_a, "var_mu")
    mdb_x.assign("domain", wf_x_b, "var_mu")
    asm_x_b = Assembler(geom, dm_vp, mdb_x, [wf_x_b])
    R_xa = Assembler(geom, dm_vp, mdb_x, [wf_x_a]).assemble_residual(u=u_vp)
    R_xb = asm_x_b.assemble_residual(u=u_vp)
    assert np.linalg.norm(R_xb - R_xa) > 1e-3
    J_xb = asm_x_b.assemble_jacobian(u=u_vp).toarray()
    J_xb_fd = _central_fd_jacobian(asm_x_b, u_vp)
    assert np.linalg.norm(J_xb - J_xb_fd) / np.linalg.norm(J_xb_fd) < 1e-7

    # 3. RANS Spalart-Allmaras on Q2 (v, p, nu_tilde): exact coupled Jacobian
    dm_rans = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    u_rans = np.zeros(dm_rans.n_dofs)
    u_rans[: dm_vp.n_dofs] = u_vp
    u_rans[dm_vp.n_dofs :] = 0.05 + 0.02 * rng.random(geom.n_nodes)
    mdb_r = MaterialDB()
    mdb_r.define_material("air", rho=1.0, mu=0.01)
    wf_r = RANSNavierStokesForm("v", "p", domains=("domain",), turb_model="spalart_allmaras", rho=1.0, mu=0.01)
    assert wf_r.variable_viscosity_stabilization is True
    mdb_r.assign("domain", wf_r, "air")
    asm_r = Assembler(geom, dm_rans, mdb_r, [wf_r])
    J_r = asm_r.assemble_jacobian(u=u_rans).toarray()
    J_r_fd = _central_fd_jacobian(asm_r, u_rans)
    rel_r = float(np.linalg.norm(J_r - J_r_fd) / np.linalg.norm(J_r_fd))
    assert rel_r < 1e-7, f"RANS SA Q2 rel_err={rel_r:.3e}"

    # 3b. RANS k-omega SST on Q2 (v, p, k, omega): exact coupled Jacobian including Bradshaw strain limiter
    dm_sst = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    u_sst = np.zeros(dm_sst.n_dofs)
    u_sst[: dm_vp.n_dofs] = u_vp
    u_sst[dm_vp.n_dofs : dm_vp.n_dofs + geom.n_nodes] = 0.1 + 0.05 * rng.random(geom.n_nodes)
    u_sst[dm_vp.n_dofs + geom.n_nodes :] = 1.0 + 0.5 * rng.random(geom.n_nodes)
    for stab_flag in (False, True):
        wf_sst = RANSNavierStokesForm(
            "v", "p", domains=("domain",), turb_model="k_omega_sst",
            rho=1.0, mu=0.01, wall_distance=0.1, stabilization=stab_flag,
        )
        mdb_r.assign("domain", wf_sst, "air")
        asm_sst = Assembler(geom, dm_sst, mdb_r, [wf_sst])
        J_sst = asm_sst.assemble_jacobian(u=u_sst).toarray()
        J_sst_fd = _central_fd_jacobian(asm_sst, u_sst)
        rel_sst = float(np.linalg.norm(J_sst - J_sst_fd) / np.linalg.norm(J_sst_fd))
        assert rel_sst < 1e-6, f"RANS SST Q2 (stab={stab_flag}) rel_err={rel_sst:.3e}"

    # 4. LowMachBoilingFlowForm on Q2 with h-dependent rho(h) and mu(h): exact coupled Jacobian
    dm_boil = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("h", 1)])
    u_boil = np.zeros(dm_boil.n_dofs)
    u_boil[: dm_vp.n_dofs] = u_vp
    u_boil[dm_vp.n_dofs :] = 1.0 + 0.5 * rng.random(geom.n_nodes)
    mdb_boil = MaterialDB()
    mdb_boil.define_material(
        "fluid_h",
        rho=lambda h: 1.0 + 0.3 / (1.0 + h * h),
        mu=lambda h: 0.05 + 0.2 * np.exp(-0.5 * h),
        k=0.1,
        cp=1.0,
    )
    wf_boil = LowMachBoilingFlowForm("v", "p", "h", domains=("domain",), mode="verbose")
    assert wf_boil.variable_viscosity_stabilization is True
    mdb_boil.assign("domain", wf_boil, "fluid_h")
    asm_boil = Assembler(geom, dm_boil, mdb_boil, [wf_boil])
    J_boil = asm_boil.assemble_jacobian(u=u_boil).toarray()
    J_boil_fd = _central_fd_jacobian(asm_boil, u_boil, eps=1e-6)
    rel_boil = float(np.linalg.norm(J_boil - J_boil_fd) / np.linalg.norm(J_boil_fd))
    assert rel_boil < 1e-5, f"LowMachBoiling Q2 rel_err={rel_boil:.3e}"
