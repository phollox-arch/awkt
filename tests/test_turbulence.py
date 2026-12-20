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

"""Tests for Phase A (LES), Phase B (wall distance & wall laws), and Phase C (SA, k-omega SST, Segregated)."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    KOmegaSSTForm,
    LESNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    RANSNavierStokesForm,
    SegregatedCoupledSolver,
    SpalartAllmarasForm,
    TransientSolver,
    TurbulentWallLawBCForm,
    compute_wall_distance,
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
)
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _assert_jacobian_matches_fd(
    asm: Assembler, u: np.ndarray, rtol: float = 1e-4, atol: float = 1e-5, eps: float = 1e-7
) -> None:
    """Verify assembled analytical/element Jacobian matches central FD of global residual."""
    J_ana, _ = asm.assemble_system(u=u)
    J_dense = J_ana.toarray()
    n = asm.dof_manager.n_dofs
    J_fd = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        du = np.zeros(n, dtype=np.float64)
        du[j] = eps
        rp = asm.assemble_residual(u=u + du)
        rm = asm.assemble_residual(u=u - du)
        J_fd[:, j] = (rp - rm) / (2.0 * eps)
    np.testing.assert_allclose(J_dense, J_fd, rtol=rtol, atol=atol)


def test_les_smagorinsky_jacobian_wale_and_vreman_couette() -> None:
    """Phase A: verify Smagorinsky FD Jacobian, Vreman laminar-shear property, and 3D WALE transient."""
    rng = np.random.default_rng(7)
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.2, mu=1e-3)
    # PSPG derivative wrt dtau/dmu is negligible cleanly or test without PSPG first, then full stab
    wf_smag = LESNavierStokesForm("v", "p", domains=("domain",), model="smagorinsky", stabilization=False)
    mdb.assign("domain", wf_smag, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf_smag])
    u = rng.standard_normal(dm.n_dofs)
    _assert_jacobian_matches_fd(asm, u, rtol=1e-5, atol=1e-6)

    # Vreman must return pure molecular viscosity mu on laminar planar Couette shear v = (y, 0)
    geom_sh = make_unit_square_mesh(4, 4, cell_type="quad4")
    wf_vr = LESNavierStokesForm("v", "p", domains=("domain",), model="vreman", mu=2.5e-3)
    mdb.assign("domain", wf_vr, "fluid")
    dm_sh = DOFManager(geom_sh, [Field("v", 2), Field("p", 1)])
    asm_sh = Assembler(geom_sh, dm_sh, mdb, [wf_vr])

    def v_couette(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact linear planar shear (y, 0)."""
        return np.column_stack((coords[:, 1], np.zeros(coords.shape[0])))

    bcs_sh = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_couette),
        DirichletBC("p", boundaries=("left",), value=0.0),
    ]
    u_sh = NewtonRaphsonSolver(
        asm_sh, rtol=1e-12, atol=1e-12, line_search=True, verbose=False
    ).solve(bcs=bcs_sh)
    np.testing.assert_allclose(dm_sh.extract_field(u_sh, "v"), v_couette(geom_sh.coords), atol=1e-9)

    # 3D WALE LES transient decay step on unit cube
    geom_3d = make_unit_cube_mesh(3, 3, 3, cell_type="hex8")
    wf_wale = LESNavierStokesForm("v", "p", domains=("domain",), model="wale", mu=1e-4)
    mdb.assign("domain", wf_wale, "fluid")
    dm_3d = DOFManager(geom_3d, [Field("v", 3), Field("p", 1)])
    asm_3d = Assembler(geom_3d, dm_3d, mdb, [wf_wale])
    bcs_3d = [
        DirichletBC("v", boundaries=("x0", "x1", "y0", "y1", "z0", "z1"), value=[0.0, 0.0, 0.0]),
        DirichletBC("p", boundaries=("x0",), value=0.0),
    ]
    u0_3d = np.zeros(dm_3d.n_dofs)
    # Interior perturbation decays smoothly under WALE + molecular viscosity
    v0 = np.sin(np.pi * geom_3d.coords[:, 0]) * np.sin(np.pi * geom_3d.coords[:, 1]) * np.sin(np.pi * geom_3d.coords[:, 2])
    dm_3d.insert_field(u0_3d, "v", np.column_stack((v0, -v0, np.zeros_like(v0))))
    times, snaps = TransientSolver(asm_3d, theta=1.0, nonlinear=True, verbose=False).solve(
        u0_3d, t_end=0.2, dt=0.1, bcs=bcs_3d
    )
    assert len(times) == 3
    v_init = dm_3d.extract_field(snaps[0], "v")
    v_final = dm_3d.extract_field(snaps[-1], "v")
    assert np.linalg.norm(v_final) < np.linalg.norm(v_init)


def test_wall_distance_and_reichardt_wall_law() -> None:
    """Phase B: verify KD-tree wall distance and Reichardt wall-law BC Jacobian & slip."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    d_nodes = compute_wall_distance(geom, wall_boundaries=("bottom",))
    np.testing.assert_allclose(d_nodes, geom.coords[:, 1], atol=1e-12)

    d_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom", "top"), min_dist=1e-9)
    d_qp = d_fn(geom.coords, 0.0)
    expected = np.maximum(np.minimum(geom.coords[:, 1], 1.0 - geom.coords[:, 1]), 1e-9)
    np.testing.assert_allclose(d_qp, expected, atol=1e-12)

    # Check TurbulentWallLawBCForm Jacobian matches central FD
    rng = np.random.default_rng(11)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-4)
    wf_flow = LESNavierStokesForm("v", "p", domains=("domain",), model="smagorinsky", mu=1e-4, stabilization=False)
    wf_wall = TurbulentWallLawBCForm("v", domains=("bottom",), y_wall=1e-3, rho=1.0, mu=1e-4, normal_penalty=1e3)
    mdb.assign("domain", wf_flow, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf_flow, wf_wall])
    u = 0.5 + 0.1 * rng.standard_normal(dm.n_dofs)
    _assert_jacobian_matches_fd(asm, u, rtol=1e-4, atol=1e-5, eps=1e-6)


def test_rans_sa_and_komega_sst_jacobians() -> None:
    """Phase C: verify coupled SA and k-omega SST Jacobians match central FD."""
    rng = np.random.default_rng(29)
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    d_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom", "top"), min_dist=1e-4)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-3, wall_distance=d_fn)

    # 1. Spalart-Allmaras coupled Jacobian
    wf_flow_sa = RANSNavierStokesForm("v", "p", turb_model="spalart_allmaras", domains=("domain",))
    wf_sa = SpalartAllmarasForm("v", "nu_tilde", domains=("domain",))
    mdb.assign("domain", wf_flow_sa, "fluid")
    mdb.assign("domain", wf_sa, "fluid")
    dm_sa = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    asm_sa = Assembler(geom, dm_sa, mdb, [wf_flow_sa, wf_sa])

    u_sa = 0.2 * rng.standard_normal(dm_sa.n_dofs)
    u_sa[dm_sa.field_slices["nu_tilde"]] = 0.02 + 0.005 * rng.random(geom.n_nodes)
    _assert_jacobian_matches_fd(asm_sa, u_sa, rtol=1e-4, atol=1e-5, eps=1e-6)

    # 2. Menter k-omega SST coupled Jacobian
    wf_flow_sst = RANSNavierStokesForm("v", "p", turb_model="k_omega_sst", domains=("domain",))
    wf_sst = KOmegaSSTForm("v", "k", "omega", domains=("domain",))
    mdb.assign("domain", wf_flow_sst, "fluid")
    mdb.assign("domain", wf_sst, "fluid")
    dm_sst = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm_sst = Assembler(geom, dm_sst, mdb, [wf_flow_sst, wf_sst])

    u_sst = 0.2 * rng.standard_normal(dm_sst.n_dofs)
    u_sst[dm_sst.field_slices["k"]] = 0.05 + 0.01 * rng.random(geom.n_nodes)
    u_sst[dm_sst.field_slices["omega"]] = 20.0 + 2.0 * rng.random(geom.n_nodes)
    _assert_jacobian_matches_fd(asm_sst, u_sst, rtol=1e-4, atol=1e-5, eps=1e-6)


def test_segregated_turbulent_channel_sa_and_sst() -> None:
    """Phase C: SegregatedCoupledSolver converges SA and k-omega SST turbulent channel flow."""
    geom = make_unit_square_mesh(12, 8, cell_type="quad4")
    geom.coords[:, 0] *= 4.0  # [0, 4] x [0, 1] channel
    # Stretch wall-normal grid slightly near walls for resolved boundary layer
    y = geom.coords[:, 1]
    geom.coords[:, 1] = 0.5 * (1.0 - np.cos(np.pi * y))

    d_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom", "top"), min_dist=1e-5)
    rho, mu = 1.0, 5e-5  # Re_H = 20,000 for U_mean = 1.0
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=mu, wall_distance=d_fn)

    def v_inlet(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Blunt 1/7th-power turbulent inflow profile with U_mean ~ 1.0."""
        yc = coords[:, 1]
        d_wall = np.maximum(np.minimum(yc, 1.0 - yc), 0.0)
        vx = 1.14 * np.power(2.0 * d_wall, 1.0 / 7.0)
        return np.column_stack((vx, np.zeros_like(yc)))

    # 1. Solve with Spalart-Allmaras via SegregatedCoupledSolver
    wf_flow_sa = RANSNavierStokesForm("v", "p", turb_model="spalart_allmaras", domains=("domain",))
    wf_sa = SpalartAllmarasForm("v", "nu_tilde", domains=("domain",))
    mdb.assign("domain", wf_flow_sa, "fluid")
    mdb.assign("domain", wf_sa, "fluid")
    dm_sa = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    asm_sa = Assembler(geom, dm_sa, mdb, [wf_flow_sa, wf_sa])

    nu_in = 3.0 * (mu / rho)
    bcs_sa = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
        DirichletBC("nu_tilde", boundaries=("left",), value=nu_in),
        DirichletBC("nu_tilde", boundaries=("bottom", "top"), value=0.0),
    ]
    u0_sa = np.zeros(dm_sa.n_dofs)
    dm_sa.insert_field(u0_sa, "v", v_inlet(geom.coords))
    u0_sa[dm_sa.field_slices["nu_tilde"]] = 2e-3

    sol_sa = SegregatedCoupledSolver(
        asm_sa,
        field_groups=[("v", "p"), ("nu_tilde",)],
        relaxations=[0.85, 0.85],
        field_bounds={"nu_tilde": (0.0, None)},
        max_iter=35,
        rtol=1e-4,
        atol=1e-7,
        verbose=False,
    ).solve(bcs=bcs_sa, u0=u0_sa)
    sol_sa = NewtonRaphsonSolver(asm_sa, rtol=1e-10, max_iter=10, line_search=True, verbose=False).solve(
        bcs=bcs_sa, u0=sol_sa
    )

    diag_sa = evaluate_turbulence_eddy_viscosity("spalart_allmaras", geom, dm_sa, sol_sa, rho=rho, mu=mu)
    assert diag_sa["viscosity_ratio"].max() > 5.0

    # 2. Solve with Menter k-omega SST via SegregatedCoupledSolver
    wf_flow_sst = RANSNavierStokesForm("v", "p", turb_model="k_omega_sst", domains=("domain",))
    wf_sst = KOmegaSSTForm("v", "k", "omega", domains=("domain",))
    mdb.assign("domain", wf_flow_sst, "fluid")
    mdb.assign("domain", wf_sst, "fluid")
    dm_sst = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm_sst = Assembler(geom, dm_sst, mdb, [wf_flow_sst, wf_sst])

    d1 = float(np.min(geom.coords[geom.coords[:, 1] > 1e-6, 1]))
    k_in, omega_in = 5e-3, 10.0
    omega_wall = 60.0 * (mu / rho) / (0.075 * d1 * d1)
    bcs_sst = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
        DirichletBC("k", boundaries=("left",), value=k_in),
        DirichletBC("k", boundaries=("bottom", "top"), value=0.0),
        DirichletBC("omega", boundaries=("left",), value=omega_in),
        DirichletBC("omega", boundaries=("bottom", "top"), value=omega_wall),
    ]
    u0_sst = np.zeros(dm_sst.n_dofs)
    dm_sst.insert_field(u0_sst, "v", v_inlet(geom.coords))
    u0_sst[dm_sst.field_slices["k"]] = k_in
    u0_sst[dm_sst.field_slices["omega"]] = omega_in

    sol_sst = SegregatedCoupledSolver(
        asm_sst,
        field_groups=[("v", "p"), ("k",), ("omega",)],
        relaxations=[0.5, 0.5, 0.5],
        pseudo_dts=[0.5, 0.2, 0.2],
        max_iter=100,
        rtol=1e-2,
        atol=1e-7,
        verbose=False,
    ).solve(bcs=bcs_sst, u0=u0_sst)
    sol_sst = NewtonRaphsonSolver(asm_sst, rtol=1e-2, atol=1e-2, max_iter=45, line_search=True, verbose=False).solve(
        bcs=bcs_sst, u0=sol_sst
    )

    diag_sst = evaluate_turbulence_eddy_viscosity("k_omega_sst", geom, dm_sst, sol_sst, rho=rho, mu=mu)
    assert diag_sst["viscosity_ratio"].max() > 5.0


def test_wall_offset_and_segregated_active_field_column_skipping() -> None:
    """Verify wall_offset shifts d_w cleanly and active_fields skips inactive FD columns identically."""
    geom = make_unit_square_mesh(3, 3, cell_type="quad4")

    # 1. wall_offset shifts exact wall distance everywhere and rejects negative values
    d_zero = compute_wall_distance(geom, wall_boundaries=("bottom",))
    d_off = compute_wall_distance(geom, wall_boundaries=("bottom",), wall_offset=0.025)
    np.testing.assert_allclose(d_off, d_zero + 0.025, rtol=1e-12, atol=1e-12)
    try:
        make_wall_distance_callable(geom, wall_boundaries=("bottom",), wall_offset=-0.01)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for negative wall_offset.")

    # 2. active_fields=('nu_tilde',) produces bit-for-bit identical diagonal block to full assembly
    mdb = MaterialDB()
    mdb.define_material("air", rho=1.0, mu=1e-3, wall_distance=make_wall_distance_callable(geom, ("bottom",), wall_offset=0.02))
    wf_sa = SpalartAllmarasForm("v", "nu_tilde", domains=("domain",))
    mdb.assign("domain", wf_sa, "air")
    dm_sa = DOFManager(geom, [Field("v", 2), Field("nu_tilde", 1)])
    asm_sa = Assembler(geom, dm_sa, mdb, [wf_sa])
    rng = np.random.default_rng(19)
    u_sa = 0.2 + 0.1 * rng.random(dm_sa.n_dofs)

    J_full, R_full = asm_sa.assemble_system(u=u_sa)
    J_act, R_act = asm_sa.assemble_system(u=u_sa, active_fields=("nu_tilde",))
    nt_dofs = np.arange(dm_sa.field_slices["nu_tilde"].start, dm_sa.field_slices["nu_tilde"].stop)
    v_dofs = np.arange(dm_sa.field_slices["v"].start, dm_sa.field_slices["v"].stop)
    np.testing.assert_allclose(R_act[nt_dofs], R_full[nt_dofs], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        J_act[nt_dofs][:, nt_dofs].toarray(),
        J_full[nt_dofs][:, nt_dofs].toarray(),
        rtol=1e-14,
        atol=1e-14,
    )
    # Off-diagonal velocity columns were skipped (strictly zero)
    assert np.max(np.abs(J_act[nt_dofs][:, v_dofs].toarray())) == 0.0

    # 3. Same check for KOmegaSSTForm with active_fields=('k', 'omega')
    wf_sst = KOmegaSSTForm("v", "k", "omega", domains=("domain",))
    mdb.assign("domain", wf_sst, "air")
    dm_sst = DOFManager(geom, [Field("v", 2), Field("k", 1), Field("omega", 1)])
    asm_sst = Assembler(geom, dm_sst, mdb, [wf_sst])
    u_sst = 0.5 + 0.2 * rng.random(dm_sst.n_dofs)

    J_sf, R_sf = asm_sst.assemble_system(u=u_sst)
    J_sa, R_sa = asm_sst.assemble_system(u=u_sst, active_fields=("k", "omega"))
    kw_dofs = np.concatenate([
        np.arange(dm_sst.field_slices["k"].start, dm_sst.field_slices["k"].stop),
        np.arange(dm_sst.field_slices["omega"].start, dm_sst.field_slices["omega"].stop),
    ])
    vs_dofs = np.arange(dm_sst.field_slices["v"].start, dm_sst.field_slices["v"].stop)
    np.testing.assert_allclose(R_sa[kw_dofs], R_sf[kw_dofs], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        J_sa[kw_dofs][:, kw_dofs].toarray(),
        J_sf[kw_dofs][:, kw_dofs].toarray(),
        rtol=1e-14,
        atol=1e-14,
    )
    assert np.max(np.abs(J_sa[kw_dofs][:, vs_dofs].toarray())) == 0.0


def test_k_omega_sst_log_omega_fd_jacobian_and_channel_solve() -> None:
    """Verify log_omega=True (ln(omega)) SST has exact FD Jacobian and solves turbulent channel."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    wall_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom", "top"), wall_offset=0.05)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-3, wall_distance=wall_fn)

    wf_flow = RANSNavierStokesForm("v", "p", turb_model="k_omega_sst", domains=("domain",), log_omega=True)
    wf_sst = KOmegaSSTForm("v", "k", "omega", domains=("domain",), log_omega=True)
    mdb.assign("domain", wf_flow, "fluid")
    mdb.assign("domain", wf_sst, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm = Assembler(geom, dm, mdb, [wf_flow, wf_sst])

    rng = np.random.default_rng(77)
    u = np.zeros(dm.n_dofs)
    u[dm.field_slices["v"]] = 0.5 + 0.2 * rng.standard_normal(2 * geom.n_nodes)
    u[dm.field_slices["p"]] = 0.1 * rng.standard_normal(geom.n_nodes)
    u[dm.field_slices["k"]] = 0.05 + 0.02 * rng.random(geom.n_nodes)
    u[dm.field_slices["omega"]] = 1.5 + 1.0 * rng.random(geom.n_nodes)  # ln(omega) in [1.5, 2.5]

    J = asm.assemble_jacobian(u=u).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    rel = float(np.linalg.norm(J - J_fd) / np.linalg.norm(J_fd))
    assert rel < 1e-6, f"log_omega SST FD Jacobian rel_err={rel:.3e}"

    # Turbulent channel solve with log_omega=True
    geom_c = make_unit_square_mesh(8, 6, cell_type="quad4")
    geom_c.coords[:, 0] *= 4.0
    wf_fc = RANSNavierStokesForm("v", "p", turb_model="k_omega_sst", domains=("domain",), log_omega=True)
    wf_sc = KOmegaSSTForm("v", "k", "omega", domains=("domain",), log_omega=True)
    mdb_c = MaterialDB()
    mdb_c.define_material(
        "fluid",
        rho=1.0,
        mu=1e-4,
        wall_distance=make_wall_distance_callable(geom_c, ("bottom", "top"), wall_offset=0.02),
    )
    mdb_c.assign("domain", wf_fc, "fluid")
    mdb_c.assign("domain", wf_sc, "fluid")
    dm_c = DOFManager(geom_c, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm_c = Assembler(geom_c, dm_c, mdb_c, [wf_fc, wf_sc])

    def v_inlet(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        y = c[:, 1]
        return np.column_stack((6.0 * y * (1.0 - y), np.zeros(len(c))))

    k_in = 5e-3
    lw_in = float(np.log(10.0))
    lw_wall = float(np.log(200.0))
    bcs = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
        DirichletBC("k", boundaries=("left",), value=k_in),
        DirichletBC("k", boundaries=("bottom", "top"), value=0.0),
        DirichletBC("omega", boundaries=("left",), value=lw_in),
        DirichletBC("omega", boundaries=("bottom", "top"), value=lw_wall),
    ]
    u0 = np.zeros(dm_c.n_dofs)
    dm_c.insert_field(u0, "v", v_inlet(geom_c.coords))
    u0[dm_c.field_slices["k"]] = k_in
    u0[dm_c.field_slices["omega"]] = lw_in

    sol = SegregatedCoupledSolver(
        asm_c,
        field_groups=[("v", "p"), ("k", "omega")],
        relaxations=[0.6, 0.6],
        pseudo_dts=[0.5, 0.2],
        field_bounds={"k": (0.0, None)},
        max_iter=40,
        rtol=1e-2,
        atol=1e-6,
        verbose=False,
    ).solve(bcs=bcs, u0=u0)
    sol = NewtonRaphsonSolver(asm_c, rtol=1e-8, atol=1e-9, max_iter=20, line_search=True, verbose=False).solve(
        bcs=bcs, u0=sol
    )
    diag = evaluate_turbulence_eddy_viscosity(
        "k_omega_sst", geom_c, dm_c, sol, rho=1.0, mu=1e-4, log_omega=True
    )
    assert diag["viscosity_ratio"].max() > 5.0


def test_turbulent_wall_law_moving_wall_velocity() -> None:
    """Verify Galilean invariance and FD Jacobian for TurbulentWallLawBCForm with wall_velocity."""
    geom = make_unit_square_mesh(3, 2, cell_type="quad4")
    dm = DOFManager(geom, [Field("v", 2)])
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.2, mu=1e-4)

    v_wall_const = np.array([2.5, 0.0], dtype=np.float64)
    wf_stat = TurbulentWallLawBCForm(
        "v", domains=("bottom",), y_wall=1e-3, rho=1.2, mu=1e-4, normal_penalty=25.0
    )
    wf_const = TurbulentWallLawBCForm(
        "v",
        domains=("bottom",),
        y_wall=1e-3,
        rho=1.2,
        mu=1e-4,
        normal_penalty=25.0,
        wall_velocity=v_wall_const,
    )
    wf_call = TurbulentWallLawBCForm(
        "v",
        domains=("bottom",),
        y_wall=1e-3,
        rho=1.2,
        mu=1e-4,
        normal_penalty=25.0,
        wall_velocity=lambda coords, _t=0.0: np.stack(
            (np.full(coords.shape[:-1], 2.5), np.zeros(coords.shape[:-1])), axis=-1
        ),
    )

    asm_stat = Assembler(geom, dm, mdb, [wf_stat])
    asm_const = Assembler(geom, dm, mdb, [wf_const])
    asm_call = Assembler(geom, dm, mdb, [wf_call])

    # 1. Exact zero traction when v == v_wall everywhere
    u_wall = np.zeros(dm.n_dofs)
    dm.insert_field(u_wall, "v", np.broadcast_to(v_wall_const, (geom.n_nodes, 2)).copy())
    np.testing.assert_allclose(asm_const.assemble_residual(u=u_wall), 0.0, atol=1e-13)
    np.testing.assert_allclose(asm_call.assemble_residual(u=u_wall), 0.0, atol=1e-13)

    # 2. Exact Galilean invariance: R(v_wall + dv, wall_velocity=v_wall) == R(dv, wall_velocity=None)
    rng = np.random.default_rng(19)
    dv = 0.6 * rng.standard_normal(dm.n_dofs)
    R_stat = asm_stat.assemble_residual(u=dv)
    R_const = asm_const.assemble_residual(u=u_wall + dv)
    R_call = asm_call.assemble_residual(u=u_wall + dv)
    np.testing.assert_allclose(R_const, R_stat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(R_call, R_stat, rtol=1e-12, atol=1e-12)

    # 3. Finite-difference Jacobian consistency with moving wall_velocity callable
    u_eval = u_wall + dv
    J = asm_call.assemble_jacobian(u=u_eval).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm.n_dofs):
        step = np.zeros(dm.n_dofs)
        step[j] = eps
        J_fd[:, j] = (
            asm_call.assemble_residual(u=u_eval + step) - asm_call.assemble_residual(u=u_eval - step)
        ) / (2.0 * eps)
    rel = float(np.linalg.norm(J - J_fd) / np.linalg.norm(J_fd))
    assert rel < 1e-6, f"Moving wall-law FD Jacobian rel_err={rel:.3e}"


def test_k_omega_sst_cc_curvature_correction_signs_and_jacobian() -> None:
    """Verify Smirnov-Menter (2009) SST-CC L2 projection signs, shear invariance, and (k,w) Jacobian."""
    from awkt.mesh.geometry import ElementBlock, Geometry
    from awkt.weak_forms.turbulence import (
        _project_strain_material_derivative,
        _smirnov_menter_curvature_factor,
    )

    # 1. Pure straight shear v = (y, 0): SST-CC must match standard SST identically (f_r1 == 1)
    geom_sq = make_unit_square_mesh(3, 3, cell_type="quad4")
    wall_sq = make_wall_distance_callable(geom_sq, ("bottom", "top"), wall_offset=0.05)
    mdb_sq = MaterialDB()
    mdb_sq.define_material("fluid", rho=1.0, mu=1e-3, wall_distance=wall_sq)
    dm_sq = DOFManager(geom_sq, [Field("v", 2), Field("k", 1), Field("omega", 1)])
    wf_std = KOmegaSSTForm("v", "k", "omega", domains=("domain",), log_omega=True, curvature_correction=False)
    wf_cc = KOmegaSSTForm("v", "k", "omega", domains=("domain",), log_omega=True, curvature_correction=True)
    mdb_sq.assign("domain", wf_std, "fluid")
    mdb_sq.assign("domain", wf_cc, "fluid")
    asm_std = Assembler(geom_sq, dm_sq, mdb_sq, [wf_std])
    asm_cc = Assembler(geom_sq, dm_sq, mdb_sq, [wf_cc])

    u_sh = np.zeros(dm_sq.n_dofs)
    dm_sq.insert_field(u_sh, "v", np.column_stack((geom_sq.coords[:, 1], np.zeros(geom_sq.n_nodes))))
    u_sh[dm_sq.field_slices["k"]] = 0.05
    u_sh[dm_sq.field_slices["omega"]] = 2.0
    np.testing.assert_allclose(
        asm_cc.assemble_residual(u=u_sh), asm_std.assemble_residual(u=u_sh), rtol=1e-12, atol=1e-12
    )

    # 2. Curved 2D annulus: verify L2-projected f_r1 > 1 (inner spinning, Rayleigh-unstable)
    #    and f_r1 < 1 (outer spinning, Rayleigh-stable)
    nr, nt = 6, 24
    ri, ro = 0.5, 1.0
    r_vals = np.linspace(ri, ro, nr + 1)
    th_vals = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
    coords = np.array(
        [[r * np.cos(th), r * np.sin(th)] for r in r_vals for th in th_vals], dtype=np.float64
    )
    quads = []
    for ir in range(nr):
        for it in range(nt):
            it1 = (it + 1) % nt
            quads.append([ir * nt + it, (ir + 1) * nt + it, (ir + 1) * nt + it1, ir * nt + it1])
    geom_ann = Geometry(
        coords=coords,
        blocks=[ElementBlock("quad4", np.asarray(quads, dtype=np.int64), np.ones(len(quads), dtype=np.int64))],
        physical_names={"domain": (1, 2)},
    )
    dm_ann = DOFManager(geom_ann, [Field("v", 2), Field("k", 1), Field("omega", 1)])
    mdb_ann = MaterialDB()
    mdb_ann.define_material("fluid", rho=1.0, mu=1e-3, wall_distance=0.1)
    wf_ann = KOmegaSSTForm("v", "k", "omega", domains=("domain",), log_omega=True, curvature_correction=True)
    mdb_ann.assign("domain", wf_ann, "fluid")
    asm_ann = Assembler(geom_ann, dm_ann, mdb_ann, [wf_ann])

    r_n = np.hypot(coords[:, 0], coords[:, 1])
    th_n = np.arctan2(coords[:, 1], coords[:, 0])
    # Inner spinning (w_i = 10, w_o = 0): Rayleigh-unstable -> f_r1 > 1
    v_th_in = (10.0 * ri * ri / (ro * ro - ri * ri)) * (ro * ro / r_n - r_n)
    v_in = np.column_stack((-v_th_in * np.sin(th_n), v_th_in * np.cos(th_n)))
    # Outer spinning (w_i = 0, w_o = 10): Rayleigh-stable -> f_r1 < 1
    v_th_out = (10.0 * ro * ro / (ro * ro - ri * ri)) * (r_n - ri * ri / r_n)
    v_out = np.column_stack((-v_th_out * np.sin(th_n), v_th_out * np.cos(th_n)))

    f_means = {}
    for label, v_field in (("inner_unstable", v_in), ("outer_stable", v_out)):
        u_a = np.zeros(dm_ann.n_dofs)
        dm_ann.insert_field(u_a, "v", v_field)
        u_a[dm_ann.field_slices["k"]] = 0.05
        u_a[dm_ann.field_slices["omega"]] = np.log(5.0)
        batch = asm_ann._batches[0]
        ctx = asm_ann._build_context(batch, u_a, time=0.0)
        gv = ctx.field_gradients["v"]
        eps = 0.5 * (gv + np.swapaxes(gv, -1, -2))
        ds_dt = _project_strain_material_derivative(ctx, ctx.field_values["v"], eps)
        f_r1 = _smirnov_menter_curvature_factor(gv, eps, ds_dt, np.full((ctx.n_elem, ctx.n_qp), 5.0))
        f_means[label] = float(np.mean(f_r1))

    assert f_means["inner_unstable"] > 1.05, f"Expected f_r1 > 1 for unstable Couette, got {f_means['inner_unstable']:.4f}"
    assert f_means["outer_stable"] < 0.90, f"Expected f_r1 < 1 for stable Couette, got {f_means['outer_stable']:.4f}"

    # 3. Exact (k, omega) FD Jacobian consistency with curvature_correction=True & log_omega=True
    rng = np.random.default_rng(101)
    u_j = np.zeros(dm_ann.n_dofs)
    dm_ann.insert_field(u_j, "v", v_in)
    u_j[dm_ann.field_slices["k"]] = 0.04 + 0.02 * rng.random(geom_ann.n_nodes)
    u_j[dm_ann.field_slices["omega"]] = 1.5 + 0.5 * rng.random(geom_ann.n_nodes)
    kw_dofs = np.concatenate([
        np.arange(dm_ann.field_slices["k"].start, dm_ann.field_slices["k"].stop),
        np.arange(dm_ann.field_slices["omega"].start, dm_ann.field_slices["omega"].stop),
    ])
    J_kw = asm_ann.assemble_jacobian(u=u_j, active_fields=("k", "omega")).toarray()[np.ix_(kw_dofs, kw_dofs)]
    eps_fd = 1e-6
    J_fd = np.zeros_like(J_kw)
    for col, dof in enumerate(kw_dofs):
        step = np.zeros(dm_ann.n_dofs)
        step[dof] = eps_fd
        J_fd[:, col] = (
            asm_ann.assemble_residual(u=u_j + step, active_fields=("k", "omega"))[kw_dofs]
            - asm_ann.assemble_residual(u=u_j - step, active_fields=("k", "omega"))[kw_dofs]
        ) / (2.0 * eps_fd)
    rel_kw = float(np.linalg.norm(J_kw - J_fd) / np.linalg.norm(J_fd))
    assert rel_kw < 1e-6, f"SST-CC (k, omega) FD Jacobian rel_err={rel_kw:.3e}"


def test_wj_bsl_earsm_closure_jacobian_and_channel_solve() -> None:
    """Verify WJ-BSL-EARSM closure physics, (k, omega) Jacobian, and 2D turbulent channel solve."""
    from awkt.weak_forms.turbulence import WJBSLEARSMForm, _earsm_wallin_johansson

    # 1. 2D simple shear equilibrium check: du/dy = gamma_dot => normal-stress anisotropy a_11 > 0 > a_22
    # Choose tau * gamma_dot = sqrt(2 * 5.73514) ~ 3.3868 so II_S = 5.73514, P/eps = 1
    k_eq = np.array([[0.1]])
    w_eq = np.array([[1.0 / 0.09]])  # tau_turb = 1.0
    rho_eq = np.array([[1.0]])
    mu_eq = np.array([[1e-6]])
    gdot = float(np.sqrt(2.0 * 5.73514))
    gv_2d = np.array([[[[0.0, gdot], [0.0, 0.0]]]])

    mu_t, a_ex, p_k, _kp, _wp, c_mu = _earsm_wallin_johansson(k_eq, w_eq, gv_2d, rho_eq, mu_eq)
    assert np.isclose(c_mu[0, 0], 0.08718, rtol=1e-2), f"Unexpected C_mu_eff={c_mu[0, 0]:.5f}"
    # In simple shear du/dy > 0, beta_4 < 0 gives a_11 > 0 (streamwise) and a_22 < 0 (wall-normal)
    assert a_ex[0, 0, 0, 0] > 0.05 and a_ex[0, 0, 1, 1] < -0.05
    assert np.isclose(a_ex[0, 0, 0, 0] + a_ex[0, 0, 1, 1], 0.0, atol=1e-12)
    assert p_k[0, 0] > 0.0

    # 2. 3D random gradient: a_ex must be symmetric and trace-free
    rng = np.random.default_rng(42)
    gv_3d = rng.standard_normal((2, 4, 3, 3))
    _, a_ex_3d, pk_3d, _, _, c_mu_3d = _earsm_wallin_johansson(
        np.full((2, 4), 0.2), np.full((2, 4), 10.0), gv_3d, np.ones((2, 4)), np.full((2, 4), 1e-4)
    )
    np.testing.assert_allclose(a_ex_3d, np.swapaxes(a_ex_3d, -1, -2), atol=1e-14)
    np.testing.assert_allclose(np.einsum("eqii->eq", a_ex_3d), 0.0, atol=1e-13)
    assert np.all(pk_3d >= 0.0) and np.all((c_mu_3d > 0.0) & (c_mu_3d <= 0.25))

    # 3. Exact (k, omega) FD Jacobian consistency for WJBSLEARSMForm (log_omega=True)
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    wall_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom", "top"), wall_offset=0.05)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-3, wall_distance=wall_fn)

    wf_flow = RANSNavierStokesForm("v", "p", turb_model="wj_bsl_earsm", domains=("domain",), log_omega=True)
    wf_earsm = WJBSLEARSMForm("v", "k", "omega", domains=("domain",), log_omega=True)
    mdb.assign("domain", wf_flow, "fluid")
    mdb.assign("domain", wf_earsm, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm = Assembler(geom, dm, mdb, [wf_flow, wf_earsm])

    u = np.zeros(dm.n_dofs)
    u[dm.field_slices["v"]] = 0.5 + 0.2 * rng.standard_normal(2 * geom.n_nodes)
    u[dm.field_slices["p"]] = 0.1 * rng.standard_normal(geom.n_nodes)
    u[dm.field_slices["k"]] = 0.05 + 0.02 * rng.random(geom.n_nodes)
    u[dm.field_slices["omega"]] = 1.5 + 1.0 * rng.random(geom.n_nodes)

    kw_dofs = np.concatenate([
        np.arange(dm.field_slices["k"].start, dm.field_slices["k"].stop),
        np.arange(dm.field_slices["omega"].start, dm.field_slices["omega"].stop),
    ])
    J_full = asm.assemble_jacobian(u=u).toarray()
    J_kw = J_full[:, kw_dofs]
    eps_fd = 1e-6
    J_fd = np.zeros_like(J_kw)
    for col, dof in enumerate(kw_dofs):
        step = np.zeros(dm.n_dofs)
        step[dof] = eps_fd
        J_fd[:, col] = (asm.assemble_residual(u=u + step) - asm.assemble_residual(u=u - step)) / (2.0 * eps_fd)
    rel_err = float(np.linalg.norm(J_kw - J_fd) / np.linalg.norm(J_fd))
    assert rel_err < 1e-5, f"WJ-BSL-EARSM dR/d(k,omega) FD Jacobian rel_err={rel_err:.3e}"

    # 4. 2D turbulent channel solve with SegregatedCoupledSolver + postprocessing
    geom_c = make_unit_square_mesh(8, 6, cell_type="quad4")
    geom_c.coords[:, 0] *= 4.0
    wf_fc = RANSNavierStokesForm("v", "p", turb_model="wj_bsl_earsm", domains=("domain",), log_omega=True)
    wf_ec = WJBSLEARSMForm("v", "k", "omega", domains=("domain",), log_omega=True)
    mdb_c = MaterialDB()
    mdb_c.define_material(
        "fluid",
        rho=1.0,
        mu=1e-4,
        wall_distance=make_wall_distance_callable(geom_c, ("bottom", "top"), wall_offset=0.02),
    )
    mdb_c.assign("domain", wf_fc, "fluid")
    mdb_c.assign("domain", wf_ec, "fluid")
    dm_c = DOFManager(geom_c, [Field("v", 2), Field("p", 1), Field("k", 1), Field("omega", 1)])
    asm_c = Assembler(geom_c, dm_c, mdb_c, [wf_fc, wf_ec])

    def v_inlet(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        y = c[:, 1]
        return np.column_stack((6.0 * y * (1.0 - y), np.zeros(len(c))))

    k_in = 5e-3
    lw_in = float(np.log(10.0))
    lw_wall = float(np.log(200.0))
    bcs = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
        DirichletBC("k", boundaries=("left",), value=k_in),
        DirichletBC("k", boundaries=("bottom", "top"), value=0.0),
        DirichletBC("omega", boundaries=("left",), value=lw_in),
        DirichletBC("omega", boundaries=("bottom", "top"), value=lw_wall),
    ]
    u0 = np.zeros(dm_c.n_dofs)
    dm_c.insert_field(u0, "v", v_inlet(geom_c.coords))
    u0[dm_c.field_slices["k"]] = k_in
    u0[dm_c.field_slices["omega"]] = lw_in

    sol = SegregatedCoupledSolver(
        asm_c,
        field_groups=[("v", "p"), ("k", "omega")],
        relaxations=[0.7, 0.7],
        pseudo_dts=[1.0, 0.5],
        field_bounds={"k": (0.0, None)},
        max_iter=80,
        rtol=1e-4,
        atol=1e-6,
        verbose=False,
    ).solve(bcs=bcs, u0=u0)
    assert np.all(np.isfinite(sol))
    diag = evaluate_turbulence_eddy_viscosity(
        "wj_bsl_earsm", geom_c, dm_c, sol, rho=1.0, mu=1e-4, log_omega=True
    )
    assert float(np.max(diag["viscosity_ratio"])) > 1.0
    assert float(np.mean(diag["c_mu_eff"])) > 0.01
