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
