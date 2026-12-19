"""Unit tests for adaptive time-stepping & temporal error control in TransientSolver."""

from __future__ import annotations

import csv
from pathlib import Path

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
    MaterialDB,
    TransientSolver,
    add_solid_material,
)


def _make_1d_rod(n_elem: int = 20) -> Geometry:
    xs = np.linspace(0.0, 1.0, n_elem + 1)
    conn = np.column_stack([np.arange(n_elem), np.arange(1, n_elem + 1)]).astype(np.int64)
    vol = ElementBlock("line2", conn, np.ones(n_elem, dtype=np.int64))
    pts = ElementBlock("point", np.array([[0], [n_elem]], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    return Geometry(
        coords=xs[:, None],
        blocks=[vol, pts],
        physical_names={"rod": (1, 1), "left": (2, 0), "right": (3, 0)},
    )


@pytest.mark.parametrize("estimator", ["predictor_corrector", "step_doubling"])
def test_adaptive_transient_heat_decay_accuracy_and_dt_growth(estimator: str) -> None:
    """Adaptive CN matches exact 1D heat decay and grows dt as the solution flattens."""
    geom = _make_1d_rod(24)
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    alpha_diff = 0.05
    mdb.define_material("mat", rho=1.0, cp=1.0, k=alpha_diff)
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "mat")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left", "right"), value=0.0),
    ]

    x = geom.coords[:, 0]
    u0 = np.sin(np.pi * x)
    t_end = 2.0
    solver = TransientSolver(
        asm,
        theta=0.5,
        nonlinear=False,
        adaptive=True,
        dt_min=1e-4,
        dt_max=0.5,
        time_rtol=2e-3,
        time_atol=1e-5,
        error_estimator=estimator,  # type: ignore[arg-type]
        verbose=False,
    )
    times, snaps = solver.solve(u0, t_end=t_end, dt=0.02, bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert np.isclose(times[-1], t_end, atol=1e-12)
    # dt should grow well above initial 0.02 as exponential decay slows down
    assert max(solver.last_info.step_dts) > 0.05

    u_exact = np.sin(np.pi * x) * np.exp(-(np.pi ** 2) * alpha_diff * t_end)
    rel_err = np.linalg.norm(snaps[-1] - u_exact) / np.linalg.norm(u_exact)
    assert rel_err < 2e-2


def test_adaptive_transient_rejects_and_refines_on_fast_pulse() -> None:
    """Fast boundary pulse forces step rejection & dt refinement when starting with coarse dt."""
    geom = _make_1d_rod(16)
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    mdb.define_material("mat", rho=1.0, cp=1.0, k=0.2)
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "mat")
    asm = Assembler(geom, dm, mdb, [wf])

    def pulse_bc(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        val = float(np.exp(-((time - 0.35) / 0.04) ** 2))
        return np.full(coords.shape[0], val, dtype=np.float64)

    bcs = [
        DirichletBC("T", boundaries=("left",), value=pulse_bc),
        DirichletBC("T", boundaries=("right",), value=0.0),
    ]
    solver = TransientSolver(
        asm,
        theta=0.5,
        nonlinear=False,
        adaptive=True,
        dt_min=1e-4,
        dt_max=0.2,
        time_rtol=1e-3,
        time_atol=1e-5,
        error_estimator="step_doubling",
        verbose=False,
    )
    times, snaps = solver.solve(np.zeros(dm.n_dofs), t_end=0.8, dt=0.15, bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert solver.last_info.n_rejected_steps >= 1
    assert min(solver.last_info.step_dts) < 0.05
    assert np.isclose(times[-1], 0.8, atol=1e-12)
    assert np.isfinite(snaps[-1]).all()


def test_adaptive_nonlinear_transient_with_monitor(tmp_path: Path) -> None:
    """Nonlinear transient conduction with T-dependent solid logs time_error and adaptive dt."""
    geom = _make_1d_rod(10)
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    add_solid_material(mdb, "stainless_steel_304")
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "stainless_steel_304")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=300.0),
        DirichletBC("T", boundaries=("right",), value=600.0),
    ]
    mon_dir = tmp_path / "nl_trans"
    solver = TransientSolver(
        asm,
        theta=1.0,
        nonlinear=True,
        adaptive=True,
        dt_min=1.0,
        dt_max=500.0,
        time_rtol=5e-3,
        time_atol=1e-2,
        monitor_dir=mon_dir,
        telemetry_format="csv",
        verbose=False,
    )
    times, snaps = solver.solve(np.full(dm.n_dofs, 300.0), t_end=1000.0, dt=20.0, bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert np.isclose(times[-1], 1000.0, atol=1e-9)
    with (mon_dir / "telemetry.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    step_rows = [r for r in rows if r["phase"] == "transient_adaptive"]
    assert len(step_rows) == len(times) - 1
    assert "time_error" in step_rows[0] and float(step_rows[0]["dt"]) > 0.0


def test_adaptive_transient_dae_navier_stokes_excludes_pressure() -> None:
    """Adaptive TransientSolver works on incompressible NS (zero mass on pressure DOFs)."""
    nx = ny = 4
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    conn = []
    for i in range(nx):
        for j in range(ny):
            n0 = i * (ny + 1) + j
            conn.append([n0, n0 + (ny + 1), n0 + (ny + 1) + 1, n0 + 1])
    vol = ElementBlock("quad4", np.asarray(conn, dtype=np.int64), np.ones(len(conn), dtype=np.int64))
    # Boundary edges: lid (top, tag 2), walls (bottom/left/right, tag 3), p_ref (point, tag 4)
    lid_edges = [[i * (ny + 1) + ny, (i + 1) * (ny + 1) + ny] for i in range(nx)]
    wall_edges = (
        [[i * (ny + 1), (i + 1) * (ny + 1)] for i in range(nx)]
        + [[j, j + 1] for j in range(ny)]
        + [[nx * (ny + 1) + j, nx * (ny + 1) + j + 1] for j in range(ny)]
    )
    bnd = ElementBlock(
        "line2",
        np.asarray(lid_edges + wall_edges, dtype=np.int64),
        np.array([2] * len(lid_edges) + [3] * len(wall_edges), dtype=np.int64),
    )
    pref = ElementBlock("point", np.array([[0]], dtype=np.int64), np.array([4], dtype=np.int64))
    geom = Geometry(
        coords=coords,
        blocks=[vol, bnd, pref],
        physical_names={"fluid": (1, 2), "lid": (2, 1), "walls": (3, 1), "p_ref": (4, 0)},
    )
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.1)
    wf = IncompressibleNavierStokesForm("v", "p", domains=("fluid",), stabilization=True)
    mdb.assign("fluid", wf, "fluid")
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("v", boundaries=("lid",), value=[1.0, 0.0]),
        DirichletBC("v", boundaries=("walls",), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("p_ref",), value=0.0),
    ]
    solver = TransientSolver(
        asm,
        theta=1.0,
        nonlinear=True,
        adaptive=True,
        dt_min=1e-3,
        dt_max=0.2,
        time_rtol=5e-2,
        time_atol=1e-3,
        verbose=False,
    )
    times, snaps = solver.solve(np.zeros(dm.n_dofs), t_end=0.3, dt=0.05, bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert np.isclose(times[-1], 0.3, atol=1e-12)
    assert np.isfinite(snaps[-1]).all()
