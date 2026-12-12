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


def test_linear_static_info_and_backend_validation() -> None:
    """LinearStaticSolver exposes LinearStaticInfo; SciPyBackend validates options eagerly."""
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
    with pytest.raises(ValueError, match="rtol"):
        PETScBackend(rtol=0.0)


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
