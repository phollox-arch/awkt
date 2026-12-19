"""Unit tests for LinearSolveStats, ContinuationController, and headless SolverMonitor."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from awkt import (
    Assembler,
    ContinuationController,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    LinearSolveStats,
    MaterialDB,
    NewtonRaphsonSolver,
    SciPyBackend,
    SegregatedCoupledSolver,
    SolverMonitor,
    TransientSolver,
    estimate_auto_pseudo_dt,
)


def _make_1d_rod(n_elem: int = 10) -> Geometry:
    xs = np.linspace(0.0, 1.0, n_elem + 1)
    conn = np.column_stack([np.arange(n_elem), np.arange(1, n_elem + 1)]).astype(np.int64)
    vol = ElementBlock("line2", conn, np.ones(n_elem, dtype=np.int64))
    pts = ElementBlock("point", np.array([[0], [n_elem]], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    return Geometry(
        coords=xs[:, None],
        blocks=[vol, pts],
        physical_names={"rod": (1, 1), "left": (2, 0), "right": (3, 0)},
    )


def test_scipy_backend_records_linear_solve_stats() -> None:
    """SciPyBackend records LinearSolveStats for both direct and iterative solves."""
    n = 12
    A = sp.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    b = np.ones(n, dtype=np.float64)

    be_dir = SciPyBackend(method="spsolve")
    x_dir = be_dir.solve_linear(A, b)
    assert be_dir.last_solve_stats is not None
    assert be_dir.last_solve_stats.converged
    assert not be_dir.last_solve_stats.is_iterative
    assert be_dir.last_solve_stats.iterations == 1
    assert be_dir.last_solve_stats.effort_ratio == 0.0

    be_cg = SciPyBackend(method="cg", rtol=1e-10, maxiter=200, preconditioner="jacobi")
    x_cg = be_cg.solve_linear(A, b)
    assert np.allclose(x_cg, x_dir, rtol=1e-8)
    assert be_cg.last_solve_stats is not None
    assert be_cg.last_solve_stats.converged
    assert be_cg.last_solve_stats.is_iterative
    assert be_cg.last_solve_stats.iterations >= 1
    assert 0.0 < be_cg.last_solve_stats.effort_ratio < 1.0


def test_continuation_controller_logic() -> None:
    """ContinuationController estimates auto dt0, persists shrinks, tightens on strain, and grows via SER."""
    J = sp.diags([100.0] * 5, format="csr")
    M = sp.diags([2.0] * 5, format="csr")
    dt0 = estimate_auto_pseudo_dt(J, M, c0=0.5)
    assert np.isclose(dt0, 0.5 * 2.0 / 100.0, rtol=1e-12)

    ctrl = ContinuationController(
        n_groups=2,
        pseudo_dts=[None, 0.1],
        relaxations=[0.6, 0.6],
        auto_init=[True, False],
    )
    assert np.isclose(ctrl.initialize_group_dt(0, J, M), dt0)
    assert not ctrl.auto_init[0]

    # Pre-emptive tightening on high iterative effort (> 60%)
    strained = LinearSolveStats("petsc", "gmres+asm", True, 800, 1000, "ksp_2", 0.5, is_iterative=True)
    msg = ctrl.on_linear_success(0, strained)
    assert msg is not None
    assert np.isclose(ctrl.pseudo_dts[0], dt0 * 0.70)

    # Persistent shrink on linear failure
    new_dt, can_retry = ctrl.on_linear_failure(1)
    assert can_retry and np.isclose(new_dt, 0.025)
    assert np.isclose(ctrl.pseudo_dts[1], 0.025)

    # SER growth when residual drops cleanly and linear effort is low
    easy = LinearSolveStats("petsc", "gmres+asm", True, 50, 1000, "ksp_2", 0.1, is_iterative=True)
    direct = LinearSolveStats("petsc", "preonly+lu", True, 1, 1, "ksp_4", 0.05, is_iterative=False)
    tag = ctrl.on_nonlinear_step(1.0, 0.5, [easy, direct])
    assert tag == "grow"
    assert ctrl.pseudo_dts[0] > dt0 * 0.70
    assert ctrl.pseudo_dts[1] > 0.025

    # Limit-cycle detection
    for r in (0.30, 0.31, 0.295, 0.305, 0.30):
        ctrl.on_nonlinear_step(0.30, r, [easy, direct])
    assert ctrl.detect_limit_cycle(window=5, band_rel=0.08)


@pytest.mark.parametrize("fmt", ["jsonl", "csv", "both"])
def test_monitor_telemetry_formats_and_qoi(tmp_path: Path, fmt: str) -> None:
    """SolverMonitor respects telemetry_format ('jsonl', 'csv', 'both') and logs custom QoIs."""
    geom = _make_1d_rod(8)
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    mdb.define_material("nl_mat", rho=1.0, cp=1.0, k=lambda T: 1.0 + 0.2 * T, dk_dT=lambda T: 0.2 + 0.0 * T)
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "nl_mat")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=0.0),
        DirichletBC("T", boundaries=("right",), value=2.0),
    ]

    mon_dir = tmp_path / f"run_{fmt}"
    solver = NewtonRaphsonSolver(
        asm,
        pseudo_dt="auto",
        rtol=1e-9,
        atol=1e-11,
        max_iter=20,
        monitor_dir=mon_dir,
        telemetry_format=fmt,  # type: ignore[arg-type]
        qoi_fn=lambda u: {"T_mid": float(dm.extract_field(u, "T")[4])},
        verbose=False,
    )
    u = solver.solve(bcs=bcs, u0=np.ones(dm.n_dofs))
    assert solver.last_info is not None and solver.last_info.converged
    assert (mon_dir / "status.json").exists()
    status = json.loads((mon_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "converged"
    assert "T_mid" in status["qois"]

    has_jsonl = (mon_dir / "telemetry.jsonl").exists()
    has_csv = (mon_dir / "telemetry.csv").exists()
    assert has_jsonl == (fmt in ("jsonl", "both"))
    assert has_csv == (fmt in ("csv", "both"))
    if has_csv:
        with (mon_dir / "telemetry.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) >= 2 and "qoi_T_mid" in rows[0]
    assert np.isfinite(u).all()


def test_segregated_auto_pdt_and_live_control_steering(tmp_path: Path) -> None:
    """SegregatedCoupledSolver supports pseudo_dts='auto', malformed control.json safety, checkpoint & stop_gracefully."""
    geom = _make_1d_rod(6)
    dm = DOFManager(geom, [Field("u", 1), Field("w", 1)])
    mdb = MaterialDB()
    mdb.define_material("m_u", rho=1.0, cp=1.0, k=lambda u: 1.0 + 0.1 * u, Q=1.0)
    mdb.define_material("m_w", rho=1.0, cp=1.0, k=lambda w: 1.0 + 0.1 * w, Q=2.0)
    wf_u = DiffusionForm(field_name="u", domains=("rod",), name="diff_u")
    wf_w = DiffusionForm(field_name="w", domains=("rod",), name="diff_w")
    mdb.assign("rod", wf_u, "m_u")
    mdb.assign("rod", wf_w, "m_w")
    asm = Assembler(geom, dm, mdb, [wf_u, wf_w])
    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0),
        DirichletBC("u", boundaries=("right",), value=1.0),
        DirichletBC("w", boundaries=("left",), value=0.0),
        DirichletBC("w", boundaries=("right",), value=2.0),
    ]

    # 1. Full convergence with pseudo_dts="auto" + adaptive_relaxation
    mon_dir_1 = tmp_path / "seg_auto"
    solver = SegregatedCoupledSolver(
        asm,
        field_groups=[("u",), ("w",)],
        pseudo_dts="auto",
        adaptive_relaxation=True,
        max_iter=25,
        rtol=1e-7,
        monitor_dir=mon_dir_1,
        telemetry_format="both",
        verbose=False,
    )
    u_sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert (mon_dir_1 / "telemetry.jsonl").exists() and (mon_dir_1 / "telemetry.csv").exists()

    # 2. Live control.json: malformed JSON ignored, then checkpoint_now + stop_gracefully
    mon_dir_2 = tmp_path / "seg_ctrl"
    checkpoints: list[int] = []
    ctrl_file = mon_dir_2 / "control.json"

    def _on_iter(it: int, _res: float, _u: np.ndarray) -> None:
        if it == 0:
            ctrl_file.write_text("{broken json", encoding="utf-8")
        elif it == 1:
            ctrl_file.write_text(
                json.dumps({"checkpoint_now": True, "stop_gracefully": True}),
                encoding="utf-8",
            )

    solver_ctrl = SegregatedCoupledSolver(
        asm,
        field_groups=[("u",), ("w",)],
        relaxations=(0.3, 0.3),
        max_iter=50,
        rtol=1e-12,
        monitor_dir=mon_dir_2,
        telemetry_format="jsonl",
        checkpoint_fn=lambda _u, step: checkpoints.append(step),
        verbose=False,
    )
    u_early = solver_ctrl.solve(bcs=bcs, callback=_on_iter)
    assert solver_ctrl.last_info is not None
    assert solver_ctrl.last_info.stopped_gracefully
    assert not solver_ctrl.last_info.converged
    assert checkpoints == [2]
    assert np.isfinite(u_early).all()
    assert json.loads((mon_dir_2 / "status.json").read_text(encoding="utf-8"))["state"] == "stopped_gracefully"


def test_transient_solver_monitor_and_graceful_stop(tmp_path: Path) -> None:
    """TransientSolver streams telemetry and honors control.json stop_gracefully."""
    geom = _make_1d_rod(6)
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    mdb.define_material("mat", rho=1.0, cp=1.0, k=0.1)
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "mat")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=0.0),
        DirichletBC("T", boundaries=("right",), value=1.0),
    ]

    mon_dir = tmp_path / "trans_ctrl"
    ctrl_file = mon_dir / "control.json"

    def _cb(step: int, _t: float, _u: np.ndarray) -> None:
        if step == 3:
            ctrl_file.write_text(json.dumps({"stop_gracefully": True}), encoding="utf-8")

    ts = TransientSolver(
        asm,
        theta=1.0,
        nonlinear=False,
        monitor_dir=mon_dir,
        telemetry_format="both",
        qoi_fn=lambda u: {"T_max": float(np.max(u))},
        verbose=False,
    )
    times, snaps = ts.solve(u0=np.zeros(dm.n_dofs), t_end=1.0, dt=0.1, bcs=bcs, callback=_cb)
    assert ts.last_info is not None and ts.last_info.stopped_gracefully
    assert len(times) == 4  # t0 + 3 completed steps
    assert len(snaps) == 4
    assert (mon_dir / "telemetry.csv").exists()
    assert (mon_dir / "telemetry.jsonl").exists()
