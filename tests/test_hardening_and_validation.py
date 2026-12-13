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

"""Tests for solver hardening, validation, mesh quality checks, and diagnostics."""

from __future__ import annotations

import logging
import sys
import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,
    LinearStaticInfo,
    LinearStaticSolver,
    MRFEulerForm,
    MRFNavierStokesForm,
    MaterialDB,
    MaterialPropertyProtocol,
    MeshQualityReport,
    PETScBackend,
    RobinBCForm,
    SciPyBackend,
    SegregatedCoupledSolver,
    TransientInfo,
    TransientSolver,
)
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _simple_nonlinear_diffusion_assembler() -> tuple[Geometry, DOFManager, Assembler]:
    """Build a small nonlinear diffusion problem with strongly varying conductivity."""
    geom = make_unit_square_mesh(3, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("nl", k=lambda T: 1.0 + 2.0 * T * T, Q=1.0, rho=1.0, cp=1.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "nl")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    return geom, dm, asm


def test_transient_solver_strict_convergence_and_diagnostics() -> None:
    """TransientSolver enforces nonlinear convergence by default and records TransientInfo."""
    _, dm, asm = _simple_nonlinear_diffusion_assembler()
    bcs = [
        DirichletBC("T", boundaries=("left",), value=0.0),
        DirichletBC("T", boundaries=("right",), value=2.0),
    ]
    u0 = np.zeros(dm.n_dofs, dtype=np.float64)

    # strict_convergence=True raises RuntimeError when max_newton_iter is insufficient
    solver_strict = TransientSolver(
        asm,
        nonlinear=True,
        max_newton_iter=1,
        rtol=1e-12,
        atol=1e-12,
        strict_convergence=True,
        verbose=False,
    )
    with pytest.raises(RuntimeError, match="failed to converge"):
        solver_strict.solve(u0, t_end=0.1, dt=0.1, bcs=bcs)
    assert isinstance(solver_strict.last_info, TransientInfo)
    assert solver_strict.last_info.converged is False
    assert solver_strict.last_info.failed_step == 1

    # strict_convergence=False allows completion and reports unconverged diagnostics
    solver_lenient = TransientSolver(
        asm,
        nonlinear=True,
        max_newton_iter=1,
        rtol=1e-12,
        atol=1e-12,
        strict_convergence=False,
        verbose=False,
    )
    times, snaps = solver_lenient.solve(u0, t_end=0.2, dt=0.1, bcs=bcs)
    assert len(times) == 3 and len(snaps) == 3
    assert solver_lenient.last_info is not None
    assert solver_lenient.last_info.converged is False
    assert solver_lenient.last_info.failed_step == 1

    # Sufficient iterations + backtracking line search converges cleanly
    solver_ok = TransientSolver(
        asm,
        nonlinear=True,
        max_newton_iter=15,
        rtol=1e-10,
        atol=1e-10,
        line_search=True,
        strict_convergence=True,
        verbose=False,
    )
    _, _ = solver_ok.solve(u0, t_end=0.2, dt=0.1, bcs=bcs)
    assert solver_ok.last_info is not None
    assert solver_ok.last_info.converged is True
    assert solver_ok.last_info.failed_step is None
    assert len(solver_ok.last_info.step_iterations) == 2
    assert len(solver_ok.last_info.step_residuals) == 2


def test_transient_solver_rejects_mrf_via_capability_flag() -> None:
    """MRFEulerForm and MRFNavierStokesForm advertise supports_transient=False."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.1)

    for wf in (
        MRFEulerForm("v", "p", domains=("domain",), angular_velocity=5.0),
        MRFNavierStokesForm("v", "p", domains=("domain",), angular_velocity=5.0),
    ):
        assert wf.supports_transient is False
        mdb.assign("domain", wf, "fluid")
        dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
        asm = Assembler(geom, dm, mdb, [wf])
        bcs = [
            DirichletBC("v", boundaries=("left",), value=[1.0, 0.0]),
            DirichletBC("p", boundaries=("right",), value=0.0),
        ]
        solver = TransientSolver(asm, nonlinear=True, verbose=False)
        with pytest.raises(NotImplementedError, match="supports_transient=False"):
            solver.solve(np.zeros(dm.n_dofs), t_end=0.1, dt=0.05, bcs=bcs)


def test_linear_static_info_and_backend_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """LinearStaticSolver exposes LinearStaticInfo; backends validate options before optional imports."""
    geom = make_unit_square_mesh(3, 3, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("solid", k=2.0, Q=1.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "solid")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("T", boundaries=("left", "right"), value=0.0)]

    solver = LinearStaticSolver(asm, backend=SciPyBackend(method="splu"))
    sol = solver.solve(bcs=bcs)
    assert sol.shape == (dm.n_dofs,)
    assert isinstance(solver.last_info, LinearStaticInfo)
    assert solver.last_info.converged is True
    assert solver.last_info.n_free_dofs > 0
    assert solver.last_info.n_dirichlet_dofs > 0
    assert solver.last_info.residual_norm < 1e-12

    with pytest.raises(ValueError, match="Unknown SciPy linear solver method"):
        SciPyBackend(method="bad_method")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown SciPy preconditioner"):
        SciPyBackend(preconditioner="bad_pc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rtol"):
        SciPyBackend(rtol=-1e-5)
    with pytest.raises(ValueError, match="maxiter"):
        SciPyBackend(maxiter=0)
    # Option ValueError checks must run before importing optional petsc4py
    monkeypatch.setitem(sys.modules, "petsc4py", None)
    with pytest.raises(ValueError, match="rtol"):
        PETScBackend(rtol=0.0)
    with pytest.raises(ValueError, match="ksp_type"):
        PETScBackend(ksp_type="  ")
    with pytest.raises(ValueError, match="pc_type"):
        PETScBackend(pc_type="")
    with pytest.raises(ValueError, match="max_it"):
        PETScBackend(max_it=0)
    with pytest.raises(ImportError, match="petsc4py is required"):
        PETScBackend()


def test_segregated_constructor_validation() -> None:
    """SegregatedCoupledSolver rejects empty/unknown field groups, bad lengths, and invalid bounds."""
    _, _, asm = _simple_nonlinear_diffusion_assembler()

    with pytest.raises(ValueError, match="at least one group"):
        SegregatedCoupledSolver(asm, field_groups=[])
    with pytest.raises(ValueError, match="Unknown field"):
        SegregatedCoupledSolver(asm, field_groups=[("missing",)])
    with pytest.raises(ValueError, match="Length of relaxations"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], relaxations=[0.5, 0.5])
    with pytest.raises(ValueError, match="Length of pseudo_dts"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], pseudo_dts=[0.1, 0.2])
    with pytest.raises(ValueError, match="Length of inner_iters"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], inner_iters=[1, 2])
    with pytest.raises(ValueError, match="relaxation factors"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], relaxations=[0.0])
    with pytest.raises(ValueError, match="pseudo_dts"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], pseudo_dts=[-0.1])
    with pytest.raises(ValueError, match="inner_iters"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], inner_iters=[0])
    with pytest.raises(ValueError, match="field_bounds"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], field_bounds={"missing": (0.0, 1.0)})
    with pytest.raises(ValueError, match="Invalid bounds"):
        SegregatedCoupledSolver(asm, field_groups=[("T",)], field_bounds={"T": (2.0, 1.0)})


def test_geometry_quality_check_valid_and_inverted() -> None:
    """Geometry.check_quality inspects Jacobian determinants across 2D/3D meshes and inverted cells."""
    geom_2d = make_unit_square_mesh(2, 2, cell_type="quad4")
    rep_2d = geom_2d.check_quality()
    assert isinstance(rep_2d, MeshQualityReport)
    assert rep_2d.is_valid is True
    assert rep_2d.n_volume_elements == 4
    assert rep_2d.n_inverted == 0
    assert rep_2d.min_det_j > 0.0

    geom_3d = make_unit_cube_mesh(2, 2, 2, cell_type="hex8")
    rep_3d = geom_3d.check_quality()
    assert rep_3d.is_valid is True
    assert rep_3d.n_volume_elements == 8

    # Intentionally invert element 0 by swapping vertices 1 and 3 in quad4 connectivity
    _, vol_blk = geom_2d.get_blocks_by_dim(2)[0]
    conn_bad = vol_blk.connectivity.copy()
    conn_bad[0, 1], conn_bad[0, 3] = conn_bad[0, 3], conn_bad[0, 1]
    geom_bad = Geometry(
        coords=geom_2d.coords.copy(),
        blocks=[ElementBlock(vol_blk.cell_type, conn_bad, vol_blk.physical_tags.copy())],
        physical_names={"domain": geom_2d.physical_names["domain"]},
    )
    rep_bad = geom_bad.check_quality()
    assert rep_bad.is_valid is False
    assert rep_bad.n_inverted == 1
    assert rep_bad.min_det_j < 0.0
    assert rep_bad.inverted_elements == ((0, 0),)

    with pytest.raises(ValueError, match="inverted/degenerate"):
        geom_bad.check_quality(raise_on_inverted=True)


def test_dof_insert_validation_material_protocol_and_logging(caplog: pytest.LogCaptureFixture) -> None:
    """DOFManager.insert_field validates shapes/types; solver logs warning on singular pressure."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    dm_v = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    u = np.zeros(dm_v.n_dofs)

    with pytest.raises(ValueError, match="expects nodal array shape"):
        dm_v.insert_field(u, "v", np.zeros(geom.n_nodes))
    with pytest.raises(ValueError, match="expects nodal array shape"):
        dm_v.insert_field(u, "p", np.zeros((geom.n_nodes, 2)))

    dm_e = DOFManager(geom, [Field("E", 1, location="edge")])
    with pytest.raises(ValueError, match="edge"):
        dm_e.insert_field(np.zeros(dm_e.n_dofs), "E", np.zeros(geom.n_nodes))

    def prop(fields=None, coords=None, time: float = 0.0) -> float:
        return 1.0 + 0.0 * time

    assert isinstance(prop, MaterialPropertyProtocol)

    # Pressure nullspace warning when neither pressure DirichletBC nor pressure_penalty is given
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.1)
    wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), pressure_penalty=0.0)
    mdb.assign("domain", wf, "fluid")
    asm = Assembler(geom, dm_v, mdb, [wf])
    bcs_no_p = [
        DirichletBC("v", boundaries=("left",), value=[1.0, 0.0]),
        DirichletBC("v", boundaries=("bottom", "top", "right"), value=[0.0, 0.0]),
    ]
    caplog.set_level(logging.INFO, logger="awkt.solvers")
    try:
        LinearStaticSolver(asm).solve(bcs=bcs_no_p)
    except RuntimeError:
        pass
    assert any("pressure gauge may be singular" in rec.message for rec in caplog.records)


def test_boundary_normals_strictly_outward_even_when_reversed() -> None:
    """Assembler orients ordinary boundary normals strictly outward in 1D, 2D, and 3D."""
    # 1. 2D unit square where left & top line2 boundaries naturally point inward before correction
    geom_2d = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb_2d = MaterialDB()
    mdb_2d.define_material("dom", k=1.0, h=1.0, T_inf=0.0)
    bcs_2d = [
        RobinBCForm("T", domains=("left",), name="rb_left"),
        RobinBCForm("T", domains=("right",), name="rb_right"),
        RobinBCForm("T", domains=("bottom",), name="rb_bottom"),
        RobinBCForm("T", domains=("top",), name="rb_top"),
    ]
    for wf in bcs_2d:
        mdb_2d.assign(wf.domains[0], wf, "dom")
    asm_2d = Assembler(geom_2d, DOFManager(geom_2d, [Field("T", 1)]), mdb_2d, bcs_2d)

    expected_2d = {
        "rb_left": np.array([-1.0, 0.0]),
        "rb_right": np.array([1.0, 0.0]),
        "rb_bottom": np.array([0.0, -1.0]),
        "rb_top": np.array([0.0, 1.0]),
    }
    for batch in asm_2d._batches:
        n_exp = expected_2d[batch.weak_form.name]
        assert batch.normals is not None
        np.testing.assert_allclose(batch.normals, np.broadcast_to(n_exp, batch.normals.shape), atol=1e-14)

    # 2. 3D cube with intentionally reversed face node order still gives outward normals
    geom_3d = make_unit_cube_mesh(1, 1, 1, cell_type="hex8")
    vol_blk = geom_3d.blocks[0]
    bnd_blk = geom_3d.blocks[1]
    rev_conn = bnd_blk.connectivity[:, ::-1].copy()
    geom_rev = Geometry(
        coords=geom_3d.coords.copy(),
        blocks=[vol_blk, ElementBlock(bnd_blk.cell_type, rev_conn, bnd_blk.physical_tags.copy())],
        physical_names=dict(geom_3d.physical_names),
    )
    mdb_3d = MaterialDB()
    mdb_3d.define_material("dom", h=1.0, T_inf=0.0)
    wf_x0 = RobinBCForm("T", domains=("x0",), name="rb_x0")
    wf_x1 = RobinBCForm("T", domains=("x1",), name="rb_x1")
    mdb_3d.assign("x0", wf_x0, "dom")
    mdb_3d.assign("x1", wf_x1, "dom")
    asm_3d = Assembler(geom_rev, DOFManager(geom_rev, [Field("T", 1)]), mdb_3d, [wf_x0, wf_x1])
    for batch in asm_3d._batches:
        assert batch.normals is not None
        target = np.array([-1.0, 0.0, 0.0]) if batch.weak_form.name == "rb_x0" else np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(batch.normals, np.broadcast_to(target, batch.normals.shape), atol=1e-14)

    # 3. 1D mesh with 'point' boundary elements gets (-1,) on left and (+1,) on right
    geom_1d = Geometry(
        coords=np.array([[0.0], [0.5], [1.0]], dtype=np.float64),
        blocks=[
            ElementBlock("line2", np.array([[0, 1], [1, 2]], dtype=np.int64), np.array([1, 1], dtype=np.int64)),
            ElementBlock("point", np.array([[0], [2]], dtype=np.int64), np.array([10, 11], dtype=np.int64)),
        ],
        physical_names={"domain": (1, 1), "left": (10, 0), "right": (11, 0)},
    )
    mdb_1d = MaterialDB()
    mdb_1d.define_material("dom", h=1.0, T_inf=0.0)
    wf_1d_l = RobinBCForm("T", domains=("left",), name="rb_1d_l")
    wf_1d_r = RobinBCForm("T", domains=("right",), name="rb_1d_r")
    mdb_1d.assign("left", wf_1d_l, "dom")
    mdb_1d.assign("right", wf_1d_r, "dom")
    asm_1d = Assembler(geom_1d, DOFManager(geom_1d, [Field("T", 1)]), mdb_1d, [wf_1d_l, wf_1d_r])
    for batch in asm_1d._batches:
        assert batch.normals is not None
        val = -1.0 if batch.weak_form.name == "rb_1d_l" else 1.0
        np.testing.assert_allclose(batch.normals, np.array([[[val]]]), atol=1e-14)


def test_volume_kinematics_rejects_inverted_and_zero_jacobian() -> None:
    """Assembler and compute_volume_kinematics_numba reject inverted or degenerate volume cells."""
    geom_2d = make_unit_square_mesh(2, 2, cell_type="quad4")
    _, vol_blk = geom_2d.get_blocks_by_dim(2)[0]
    conn_inv = vol_blk.connectivity.copy()
    conn_inv[0, 1], conn_inv[0, 3] = conn_inv[0, 3], conn_inv[0, 1]
    geom_inv = Geometry(
        coords=geom_2d.coords.copy(),
        blocks=[ElementBlock(vol_blk.cell_type, conn_inv, vol_blk.physical_tags.copy())],
        physical_names={"domain": geom_2d.physical_names["domain"]},
    )
    mdb = MaterialDB()
    mdb.define_material("solid", k=1.0, Q=0.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "solid")
    with pytest.raises(ValueError, match="Degenerate or inverted volume element"):
        Assembler(geom_inv, DOFManager(geom_inv, [Field("T", 1)]), mdb, [wf])

    # Zero-area collapsed 2D quad4 (collinear nodes)
    coords_deg = geom_2d.coords.copy()
    coords_deg[vol_blk.connectivity[0, 2]] = coords_deg[vol_blk.connectivity[0, 0]]
    coords_deg[vol_blk.connectivity[0, 3]] = coords_deg[vol_blk.connectivity[0, 1]]
    geom_deg = Geometry(
        coords=coords_deg,
        blocks=[ElementBlock(vol_blk.cell_type, vol_blk.connectivity.copy(), vol_blk.physical_tags.copy())],
        physical_names={"domain": geom_2d.physical_names["domain"]},
    )
    with pytest.raises(ValueError, match="Degenerate or inverted volume element"):
        Assembler(geom_deg, DOFManager(geom_deg, [Field("T", 1)]), mdb, [wf])


def test_rans_transient_no_double_inertia_and_mass_shape() -> None:
    """SA/SST Galerkin residuals exclude M*(u-u_prev)/dt; RANSNavierStokesForm mass matches DOF width."""
    from awkt import KOmegaSSTForm, RANSNavierStokesForm, SpalartAllmarasForm

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fl", rho=1.5, mu=1e-3, wall_distance=0.1)

    wf_rans_sa = RANSNavierStokesForm("v", "p", turb_model="spalart_allmaras", domains=("domain",))
    wf_sa = SpalartAllmarasForm("v", "nu_tilde", domains=("domain",), supg=False)
    mdb.assign("domain", wf_rans_sa, "fl")
    mdb.assign("domain", wf_sa, "fl")
    dm_sa = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    asm_sa = Assembler(geom, dm_sa, mdb, [wf_rans_sa, wf_sa])

    # RANSNavierStokesForm mass matrix must match full (v, p, nu_tilde) element DOF width (16)
    batch_rans = asm_sa._batches[0]
    Me_rans = wf_rans_sa.compute_element_mass(asm_sa._build_context(batch_rans, u=np.zeros(dm_sa.n_dofs), time=0.0))
    assert Me_rans.shape == (4, batch_rans.elem_dofs.shape[1], batch_rans.elem_dofs.shape[1])

    # With supg=False, SA Galerkin residual must not double-add (u - u_prev)/dt
    u0 = np.zeros(dm_sa.n_dofs)
    u1 = np.zeros(dm_sa.n_dofs)
    u0[dm_sa.field_slices["nu_tilde"]] = 1.0
    u1[dm_sa.field_slices["nu_tilde"]] = 2.0
    asm_sa_only = Assembler(geom, dm_sa, mdb, [wf_sa])
    np.testing.assert_allclose(
        asm_sa_only.assemble_residual(u=u1, u_prev=u0, dt=0.5),
        asm_sa_only.assemble_residual(u=u1),
        atol=1e-14,
    )

    # Same check for KOmegaSSTForm with supg=False
    wf_sst = KOmegaSSTForm("v", "k", "omega", domains=("domain",), supg=False)
    mdb.assign("domain", wf_sst, "fl")
    dm_sst = DOFManager(geom, [Field("v", 2), Field("k", 1), Field("omega", 1)])
    u0_s = np.zeros(dm_sst.n_dofs)
    u1_s = np.zeros(dm_sst.n_dofs)
    u0_s[dm_sst.field_slices["k"]] = 0.2
    u1_s[dm_sst.field_slices["k"]] = 0.5
    u0_s[dm_sst.field_slices["omega"]] = 2.0
    u1_s[dm_sst.field_slices["omega"]] = 3.0
    asm_sst_only = Assembler(geom, dm_sst, mdb, [wf_sst])
    np.testing.assert_allclose(
        asm_sst_only.assemble_residual(u=u1_s, u_prev=u0_s, dt=0.5),
        asm_sst_only.assemble_residual(u=u1_s),
        atol=1e-14,
    )


def test_material_vector_broadcast_and_callable_defaults() -> None:
    """Material.evaluate preserves vector shape when n_elem == d and honors callable defaults."""
    from awkt import Material

    def k_with_default(T: np.ndarray, k0: float = 2.5) -> np.ndarray:
        return k0 + 0.5 * T

    mat = Material("m", {"v": [1.0, 0.0], "bf3": [0.0, 0.0, -9.81], "k": k_with_default})
    v_eval = mat.evaluate("v", n_elem=2, n_qp=4)
    assert v_eval.shape == (2, 4, 2)
    np.testing.assert_allclose(v_eval[..., 0], 1.0)
    np.testing.assert_allclose(v_eval[..., 1], 0.0)

    bf3_eval = mat.evaluate("bf3", n_elem=3, n_qp=2)
    assert bf3_eval.shape == (3, 2, 3)
    np.testing.assert_allclose(bf3_eval[..., 2], -9.81)

    T_vals = np.full((2, 4), 2.0)
    k_eval = mat.evaluate("k", n_elem=2, n_qp=4, fields={"T": T_vals})
    np.testing.assert_allclose(k_eval, 3.5)


def test_transient_state_dependent_mass_and_theta_warning(caplog: pytest.LogCaptureFixture) -> None:
    """TransientSolver evaluates field-dependent mass at u_curr and warns on theta<1 stabilized NS."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    # Zero conduction (k=0), uniform source Q=10, cp(T) = 1 + T -> at T0=1, cp=2 so dT/dt = 5 -> T(0.1) = 1.5
    mdb.define_material("var_cp", k=0.0, Q=10.0, rho=1.0, cp=lambda T: 1.0 + T)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "var_cp")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    u0 = np.ones(dm.n_dofs, dtype=np.float64)
    _, snaps = TransientSolver(asm, nonlinear=True, theta=1.0, verbose=False).solve(u0, t_end=0.1, dt=0.1)
    # If M had been frozen at u=0 (cp=1), T(0.1) would be 2.0 instead of 1.5
    np.testing.assert_allclose(snaps[-1], 1.5, rtol=1e-10)

    # Stabilized Navier-Stokes with theta < 1.0 emits warning
    mdb_ns = MaterialDB()
    mdb_ns.define_material("fl", rho=1.0, mu=0.1)
    wf_ns = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
    mdb_ns.assign("domain", wf_ns, "fl")
    dm_ns = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm_ns = Assembler(geom, dm_ns, mdb_ns, [wf_ns])
    bcs_ns = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    caplog.set_level(logging.WARNING, logger="awkt.solvers")
    TransientSolver(asm_ns, theta=0.5, nonlinear=True, verbose=False).solve(
        np.zeros(dm_ns.n_dofs), t_end=0.1, dt=0.1, bcs=bcs_ns
    )
    assert any("theta < 1.0" in rec.message for rec in caplog.records)


def test_dof_extract_edge_manifold_and_gmsh_vertex_roundtrip(tmp_path) -> None:
    """DOFManager handles edge/manifold element fields; read_gmsh preserves tagged 0D point groups."""
    import meshio
    from awkt import read_gmsh, write_vtu

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    # 1. Edge field extraction
    dm_e = DOFManager(geom, [Field("E", 1, location="edge")])
    vec_e = np.arange(dm_e.n_dofs, dtype=np.float64)
    np.testing.assert_allclose(dm_e.extract_field(vec_e, "E"), vec_e)

    # 2. Lower-dimensional manifold element field insert & extract (1D edges in 2D mesh)
    dm_m = DOFManager(geom, [Field("flux_b", 1, location="element", manifold_dim=1)])
    n_b_elems = sum(blk.n_elements for _i, blk in geom.get_blocks_by_dim(1))
    vals_b = np.linspace(1.0, 2.0, n_b_elems)
    u_m = np.zeros(dm_m.n_dofs, dtype=np.float64)
    dm_m.insert_field(u_m, "flux_b", vals_b)
    np.testing.assert_allclose(dm_m.extract_field(u_m, "flux_b"), vals_b)

    # 3. 1D Gmsh mesh with tagged 0D vertex endpoints roundtrips through read_gmsh and write_vtu
    msh_path = tmp_path / "bar_1d.msh"
    pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    cells = [
        ("line", np.array([[0, 1], [1, 2]], dtype=np.int64)),
        ("vertex", np.array([[0], [2]], dtype=np.int64)),
    ]
    cell_data = {
        "gmsh:physical": [np.array([1, 1], dtype=np.int64), np.array([10, 11], dtype=np.int64)],
        "gmsh:geometrical": [np.array([1, 1], dtype=np.int64), np.array([10, 11], dtype=np.int64)],
    }
    field_data = {
        "bar": np.array([1, 1], dtype=np.int64),
        "left": np.array([10, 0], dtype=np.int64),
        "right": np.array([11, 0], dtype=np.int64),
    }
    meshio.Mesh(points=pts, cells=cells, cell_data=cell_data, field_data=field_data).write(
        str(msh_path), file_format="gmsh22"
    )
    geom_1d = read_gmsh(msh_path, spatial_dim=1)
    assert geom_1d.get_nodes_by_tags(["left"], ref_dim=0).tolist() == [0]
    assert geom_1d.get_nodes_by_tags(["right"], ref_dim=0).tolist() == [2]
    vtu_path = write_vtu(tmp_path / "bar_1d.vtu", geom_1d, min_dim=0)
    assert vtu_path.exists()


def test_edge_cases_thermal_newton_sst_and_beam(tmp_path) -> None:
    """Verify steady-only thermal guard, Newton validation, SST a1 limiter, beam ref_vec, and VTK/edge checks."""
    from awkt import (
        EnthalpyTransportForm,
        LowMachBoilingFlowForm,
        MicrowaveFrequencyForm,
        NewtonRaphsonSolver,
        TimoshenkoBeamForm,
        compute_microwave_heating,
        evaluate_turbulence_eddy_viscosity,
        write_pvd,
        write_vtu,
    )

    # 1. Steady-only thermal flow forms advertise supports_transient=False
    wf_h = EnthalpyTransportForm("h", domains=("domain",))
    wf_lm = LowMachBoilingFlowForm("v", "p", "h", domains=("domain",))
    assert wf_h.supports_transient is False
    assert wf_lm.supports_transient is False

    # 2. NewtonRaphsonSolver validates max_iter, rtol, atol
    _, _, asm_nl = _simple_nonlinear_diffusion_assembler()
    with pytest.raises(ValueError, match="max_iter"):
        NewtonRaphsonSolver(asm_nl, max_iter=0)
    with pytest.raises(ValueError, match="rtol"):
        NewtonRaphsonSolver(asm_nl, rtol=0.0)
    with pytest.raises(ValueError, match="atol"):
        NewtonRaphsonSolver(asm_nl, atol=-1e-5)

    # 3. SST evaluate_turbulence_eddy_viscosity applies a1 limiter when wall_distance is supplied
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    dm_sst = DOFManager(geom, [Field("v", 2), Field("k", 1), Field("omega", 1)])
    u_sst = np.zeros(dm_sst.n_dofs, dtype=np.float64)
    # High shear dv_x/dy = 100 so S*F2 >> a1*omega triggers the SST a1 cap
    dm_sst.insert_field(u_sst, "v", np.column_stack((100.0 * geom.coords[:, 1], np.zeros(geom.n_nodes))))
    dm_sst.insert_field(u_sst, "k", np.full(geom.n_nodes, 1.0))
    dm_sst.insert_field(u_sst, "omega", np.full(geom.n_nodes, 1.0))
    res_unlim = evaluate_turbulence_eddy_viscosity("k_omega_sst", geom, dm_sst, u_sst, rho=1.0, mu=1e-4)
    res_lim = evaluate_turbulence_eddy_viscosity(
        "k_omega_sst", geom, dm_sst, u_sst, rho=1.0, mu=1e-4, wall_distance=np.full(geom.n_nodes, 0.05)
    )
    assert float(np.max(res_lim["eddy_viscosity"])) < 0.1 * float(np.min(res_unlim["eddy_viscosity"]))

    # 4. TimoshenkoBeamForm ref_vec validation
    with pytest.raises(ValueError, match="ref_vec"):
        TimoshenkoBeamForm("u", domains=("beam",), ref_vec=[0.0, 0.0, 0.0])
    beam_ok = TimoshenkoBeamForm("u", domains=("beam",), E=1e9, nu=0.3, area=1e-3, I_z=1e-6, ref_vec=[0.0, 1.0, 0.0])
    assert beam_ok.ref_vec is not None and np.isclose(np.linalg.norm(beam_ok.ref_vec), 1.0)

    # 5. compute_microwave_heating resolves custom-named MicrowaveFrequencyForm
    geom_rf = make_unit_square_mesh(2, 2, cell_type="tri3")
    dm_rf = DOFManager(geom_rf, [Field("E_re", 1, location="edge"), Field("E_im", 1, location="edge")])
    mdb_rf = MaterialDB()
    mdb_rf.define_material("lossy", eps_r=2.0, eps_imag=0.5, sigma_e=0.1)
    wf_rf = MicrowaveFrequencyForm("E_re", "E_im", domains=("domain",), frequency=2.45e9, name="custom_rf")
    mdb_rf.assign("domain", wf_rf, "lossy")
    u_rf = np.ones(dm_rf.n_dofs, dtype=np.float64)
    mw = compute_microwave_heating(geom_rf, dm_rf, u_rf, frequency=2.45e9, material_db=mdb_rf, weak_form=wf_rf)
    assert float(np.max(mw["Q_microwave"])) > 0.0

    # 6. Ambiguous nonzero vector DirichletBC on multi-component edge field raises ValueError
    dm_e2 = DOFManager(geom_rf, [Field("E", 2, location="edge")])
    with pytest.raises(ValueError, match="Ambiguous vector DirichletBC"):
        dm_e2.collect_dirichlet([DirichletBC("E", boundaries=("left",), value=[1.0, 0.0])])
    # Homogeneous zero vector still works on all components
    d_dofs, d_vals, _ = dm_e2.collect_dirichlet([DirichletBC("E", boundaries=("left",), value=[0.0, 0.0])])
    assert d_dofs.size > 0 and np.all(d_vals == 0.0)

    # 7. write_vtu validates cell_data length and write_pvd emits portable relative paths
    with pytest.raises(ValueError, match="block array"):
        write_vtu(tmp_path / "bad.vtu", geom, cell_data={"c": [np.zeros(1), np.zeros(1)]})
    vtu_ok = write_vtu(tmp_path / "sub" / "step_0.vtu", geom)
    pvd_ok = write_pvd(tmp_path / "series.pvd", [(0.0, vtu_ok.resolve())])
    assert 'file="sub/step_0.vtu"' in pvd_ok.read_text(encoding="utf-8")


def test_architecture_contracts_transient_filtering_and_manifold_degeneracy() -> None:
    """Verify transient contract, active_fields segregated filtering, and degenerate manifold rejection."""
    from awkt import (
        ConvectionDiffusionForm,
        IncompressibleEulerForm,
        MindlinShellForm,
        RANSNavierStokesForm,
        SpalartAllmarasForm,
        TimoshenkoBeamForm,
    )

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("m", k=1.0, rho=1.2, cp=2.0, mu=0.05, v=[1.0, 0.2], wall_distance=0.1)

    # 1. Transient Galerkin contract: unstabilized forms must not add M*(u-u_prev)/dt in compute_element_residual
    for wf, flds in (
        (DiffusionForm("T", domains=("domain",)), [Field("T", 1)]),
        (ConvectionDiffusionForm("T", domains=("domain",), supg=False), [Field("T", 1)]),
        (IncompressibleEulerForm("v", "p", domains=("domain",), stabilization=False), [Field("v", 2), Field("p", 1)]),
        (
            IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=False),
            [Field("v", 2), Field("p", 1)],
        ),
    ):
        mdb.assign("domain", wf, "m")
        dm = DOFManager(geom, flds)
        asm = Assembler(geom, dm, mdb, [wf])
        rng = np.random.default_rng(7)
        u0 = rng.standard_normal(dm.n_dofs)
        u1 = rng.standard_normal(dm.n_dofs)
        np.testing.assert_allclose(
            asm.assemble_residual(u=u1, u_prev=u0, dt=0.25),
            asm.assemble_residual(u=u1),
            atol=1e-13,
        )

    # 2. active_fields group-filtered assembly matches full monolithic subblocks identically
    wf_rans = RANSNavierStokesForm("v", "p", turb_model="spalart_allmaras", domains=("domain",))
    wf_sa = SpalartAllmarasForm("v", "nu_tilde", domains=("domain",))
    mdb.assign("domain", wf_rans, "m")
    mdb.assign("domain", wf_sa, "m")
    dm_r = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    asm_r = Assembler(geom, dm_r, mdb, [wf_rans, wf_sa])
    u_r = np.linspace(0.1, 0.5, dm_r.n_dofs)
    J_full, R_full = asm_r.assemble_system(u=u_r)
    J_vp, R_vp = asm_r.assemble_system(u=u_r, active_fields=("v", "p"))
    J_nt, R_nt = asm_r.assemble_system(u=u_r, active_fields=("nu_tilde",))

    vp_idx = np.concatenate([
        np.arange(dm_r.field_slices["v"].start, dm_r.field_slices["v"].stop),
        np.arange(dm_r.field_slices["p"].start, dm_r.field_slices["p"].stop),
    ])
    nt_idx = np.arange(dm_r.field_slices["nu_tilde"].start, dm_r.field_slices["nu_tilde"].stop)
    np.testing.assert_allclose(R_vp[vp_idx], R_full[vp_idx], atol=1e-14)
    np.testing.assert_allclose(R_vp[nt_idx], 0.0, atol=1e-14)
    np.testing.assert_allclose(J_vp[vp_idx, :][:, vp_idx].toarray(), J_full[vp_idx, :][:, vp_idx].toarray(), atol=1e-14)
    np.testing.assert_allclose(R_nt[nt_idx], R_full[nt_idx], atol=1e-14)
    np.testing.assert_allclose(R_nt[vp_idx], 0.0, atol=1e-14)
    np.testing.assert_allclose(J_nt[nt_idx, :][:, nt_idx].toarray(), J_full[nt_idx, :][:, nt_idx].toarray(), atol=1e-14)

    # 3. Degenerate zero-length beam and zero-area shell rejected by compute_manifold_kinematics_numba
    geom_bad_beam = Geometry(
        coords=np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        blocks=[ElementBlock("line2", np.array([[0, 1]], dtype=np.int64), np.array([1], dtype=np.int64))],
        physical_names={"beam": (1, 1)},
    )
    wf_b = TimoshenkoBeamForm("u", domains=("beam",), E=1e9, nu=0.3, area=1e-3, I_z=1e-6)
    with pytest.raises(ValueError, match="Degenerate manifold element"):
        Assembler(geom_bad_beam, DOFManager(geom_bad_beam, [Field("u", 3, manifold_dim=1)]), mdb, [wf_b])

    geom_bad_shell = Geometry(
        coords=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64),
        blocks=[ElementBlock("tri3", np.array([[0, 1, 2]], dtype=np.int64), np.array([1], dtype=np.int64))],
        physical_names={"shell": (1, 2)},
    )
    wf_sh = MindlinShellForm("u", domains=("shell",), E=1e9, nu=0.3, thickness=0.01)
    with pytest.raises(ValueError, match="Degenerate manifold element"):
        Assembler(geom_bad_shell, DOFManager(geom_bad_shell, [Field("u", 6, manifold_dim=2)]), mdb, [wf_sh])


def test_nan_coords_linear_time_capacity_small_per_elem_and_active_row_mask() -> None:
    """Verify NaN coordinate rejection, linear time-dependent capacity, small per-elem callable, and row masking."""
    from awkt import Material, RANSNavierStokesForm

    # 1. NaN mesh coordinate must fail check_quality() and Assembler
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    coords_nan = geom.coords.copy()
    coords_nan[0, 0] = np.nan
    geom_nan = Geometry(coords=coords_nan, blocks=geom.blocks, physical_names=dict(geom.physical_names))
    rep_nan = geom_nan.check_quality()
    assert rep_nan.is_valid is False
    assert rep_nan.n_inverted >= 1
    assert np.isnan(rep_nan.min_det_j)
    with pytest.raises(ValueError, match="Mesh quality check failed"):
        geom_nan.check_quality(raise_on_inverted=True)

    mdb_nan = MaterialDB()
    mdb_nan.define_material("s", k=1.0, Q=0.0)
    wf_nan = DiffusionForm("T", domains=("domain",))
    mdb_nan.assign("domain", wf_nan, "s")
    with pytest.raises(ValueError, match="Degenerate or inverted volume element"):
        Assembler(geom_nan, DOFManager(geom_nan, [Field("T", 1)]), mdb_nan, [wf_nan])

    # 2. Linear transient solve refreshes time-dependent cp(time) = 1 + time at each step
    mdb_t = MaterialDB()
    mdb_t.define_material("var_t", k=0.0, Q=10.0, rho=1.0, cp=lambda time: 1.0 + time)
    wf_t = DiffusionForm("T", domains=("domain",))
    mdb_t.assign("domain", wf_t, "var_t")
    dm_t = DOFManager(geom, [Field("T", 1)])
    asm_t = Assembler(geom, dm_t, mdb_t, [wf_t])
    _, snaps = TransientSolver(asm_t, nonlinear=False, theta=1.0, verbose=False).solve(
        np.zeros(dm_t.n_dofs), t_end=0.2, dt=0.1
    )
    # Backward Euler: step 1 (t=0.1, cp=1.1): +1/1.1; step 2 (t=0.2, cp=1.2): +1/1.2 -> 1.742424...
    expected_T = 1.0 / 1.1 + 1.0 / 1.2
    np.testing.assert_allclose(snaps[-1], expected_T, rtol=1e-10)

    # 3. Small per-element callable (n_elem=2) broadcasts to (2, n_qp) instead of (2, n_qp, 2)
    mat_pe = Material("pe", {"k": lambda coords: np.array([2.0, 3.0])})
    k_pe = mat_pe.evaluate("k", n_elem=2, n_qp=4, coords=np.zeros((2, 4, 2)))
    assert k_pe.shape == (2, 4)
    np.testing.assert_allclose(k_pe[0], 2.0)
    np.testing.assert_allclose(k_pe[1], 3.0)

    # 4. active_fields=("v",) restricts rows strictly to velocity even inside coupled (v, p) form
    mdb_r = MaterialDB()
    mdb_r.define_material("fl", rho=1.0, mu=0.1, wall_distance=0.1)
    wf_r = RANSNavierStokesForm("v", "p", turb_model="spalart_allmaras", domains=("domain",))
    mdb_r.assign("domain", wf_r, "fl")
    dm_r = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("nu_tilde", 1)])
    asm_r = Assembler(geom, dm_r, mdb_r, [wf_r])
    u_r = np.linspace(0.1, 0.5, dm_r.n_dofs)
    J_full, R_full = asm_r.assemble_system(u=u_r)
    J_v, R_v = asm_r.assemble_system(u=u_r, active_fields=("v",))

    v_sl = dm_r.field_slices["v"]
    p_sl = dm_r.field_slices["p"]
    np.testing.assert_allclose(R_v[v_sl], R_full[v_sl], atol=1e-14)
    np.testing.assert_allclose(R_v[p_sl], 0.0, atol=1e-14)
    np.testing.assert_allclose(J_v[v_sl, :].toarray(), J_full[v_sl, :].toarray(), atol=1e-14)
    np.testing.assert_allclose(J_v[p_sl, :].toarray(), 0.0, atol=1e-14)
