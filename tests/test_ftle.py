"""Unit tests for 2D/3D steady & transient FTLE (RKF45 / RK4) and VTU field appending."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from awkt import (
    ElementBlock,
    Geometry,
    append_vtu_fields,
    compute_ftle,
    compute_ftle_from_vtu,
    compute_vortex_criteria_from_vtu,
    read_vtu_geometry,
    write_pvd,
    write_vtu,
)


def _make_2d_quad4(n: int = 8, lo: float = -2.0, hi: float = 2.0) -> Geometry:
    xs = np.linspace(lo, hi, n + 1)
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    conn = []
    for i in range(n):
        for j in range(n):
            n0 = i * (n + 1) + j
            conn.append([n0, n0 + (n + 1), n0 + (n + 1) + 1, n0 + 1])
    blk = ElementBlock("quad4", np.asarray(conn, dtype=np.int64), np.ones(len(conn), dtype=np.int64))
    return Geometry(coords=coords, blocks=[blk], physical_names={"fluid": (1, 2)})


def _make_3d_hex8(n: int = 4, lo: float = -2.0, hi: float = 2.0) -> Geometry:
    xs = np.linspace(lo, hi, n + 1)
    xx, yy, zz = np.meshgrid(xs, xs, xs, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    s = n + 1

    def nid(i: int, j: int, k: int) -> int:
        return (i * s + j) * s + k

    conn = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                conn.append([
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ])
    blk = ElementBlock("hex8", np.asarray(conn, dtype=np.int64), np.ones(len(conn), dtype=np.int64))
    return Geometry(coords=coords, blocks=[blk], physical_names={"fluid": (1, 3)})


@pytest.mark.parametrize("integrator", ["rkf45", "rk4"])
def test_ftle_2d_steady_saddle_and_rotation(integrator: str) -> None:
    """2D steady hyperbolic saddle gives exact FTLE = |a|; solid-body rotation gives FTLE = 0."""
    geom = _make_2d_quad4(n=8, lo=-2.0, hi=2.0)
    x, y = geom.coords[:, 0], geom.coords[:, 1]
    interior = (np.abs(x) < 0.8) & (np.abs(y) < 0.8)

    # 1. Hyperbolic saddle: v = (a*x, -a*y) -> exact FTLE = a for both T > 0 and T < 0
    a = 0.75
    v_saddle = np.column_stack([a * x, -a * y])
    res_fwd = compute_ftle(geom, v_saddle, T=0.5, integrator=integrator, n_steps=20)
    res_bwd = compute_ftle(geom, v_saddle, T=-0.5, integrator=integrator, n_steps=20)
    assert np.allclose(res_fwd["FTLE"][interior], a, rtol=1e-4)
    assert np.allclose(res_bwd["FTLE"][interior], a, rtol=1e-4)

    # 2. Solid-body rotation: v = (-omega*y, omega*x) -> orthogonal flow map -> FTLE == 0
    omega = 1.2
    v_rot = np.column_stack([-omega * y, omega * x])
    res_rot = compute_ftle(geom, v_rot, T=0.4, integrator=integrator, n_steps=20)
    assert np.allclose(res_rot["FTLE"][interior], 0.0, atol=1e-3)


def test_ftle_3d_steady_hex8_forward_vs_backward() -> None:
    """3D steady anisotropic stretching on hex8 distinguishes forward (0.8) vs backward (1.0) FTLE."""
    geom = _make_3d_hex8(n=4, lo=-2.5, hi=2.5)
    x, y, z = geom.coords[:, 0], geom.coords[:, 1], geom.coords[:, 2]
    interior = (np.abs(x) < 0.7) & (np.abs(y) < 0.7) & (np.abs(z) < 0.7)

    # Incompressible 3D strain: v = (0.8*x, 0.2*y, -1.0*z)
    # Forward (T > 0): max singular value exp(0.8*T) -> FTLE = 0.8
    # Backward (T < 0): max singular value exp(1.0*|T|) -> FTLE = 1.0
    v3 = np.column_stack([0.8 * x, 0.2 * y, -1.0 * z])
    res_fwd = compute_ftle(geom, v3, T=0.4, integrator="rkf45", n_steps=15)
    res_bwd = compute_ftle(geom, v3, T=-0.4, integrator="rkf45", n_steps=15)
    assert np.allclose(res_fwd["FTLE"][interior], 0.8, rtol=2e-3)
    assert np.allclose(res_bwd["FTLE"][interior], 1.0, rtol=2e-3)


def test_ftle_2d_transient_time_varying_saddle_and_pvd(tmp_path: Path) -> None:
    """Transient FTLE over a .pvd series matches exact time-averaged strain and appends to VTU."""
    geom = _make_2d_quad4(n=6, lo=-2.0, hi=2.0)
    x, y = geom.coords[:, 0], geom.coords[:, 1]
    interior = (np.abs(x) < 0.7) & (np.abs(y) < 0.7)

    # alpha(t) = 0.4 + 0.6*t over [0, 0.5] -> exact mean = 0.4 + 0.5*0.6*0.5 = 0.55
    times = np.linspace(0.0, 0.5, 6)
    pvd_entries = []
    for idx, t in enumerate(times):
        alpha_t = 0.4 + 0.6 * t
        v_t = np.column_stack([alpha_t * x, -alpha_t * y])
        vtu_i = tmp_path / f"step_{idx:02d}.vtu"
        write_vtu(vtu_i, geom, point_data={"velocity": v_t, "pressure": np.zeros(geom.n_nodes)})
        pvd_entries.append((float(t), vtu_i))

    pvd_path = write_pvd(tmp_path / "transient.pvd", pvd_entries)
    res = compute_ftle_from_vtu(pvd_path, T=0.5, integrator="rkf45", append_to_vtu=True)
    assert np.allclose(res["FTLE"][interior], 0.55, rtol=2e-3)

    # Verify FTLE was appended to step_00.vtu while preserving original fields
    _, pd0 = read_vtu_geometry(tmp_path / "step_00.vtu")
    assert "FTLE" in pd0 and "velocity" in pd0 and "pressure" in pd0
    assert np.allclose(pd0["FTLE"][interior], 0.55, rtol=2e-3)


def test_append_vtu_fields_and_steady_vtu_postprocessing(tmp_path: Path) -> None:
    """compute_ftle_from_vtu and compute_vortex_criteria_from_vtu append fields to an existing VTU."""
    geom = _make_2d_quad4(n=6, lo=-2.0, hi=2.0)
    x, y = geom.coords[:, 0], geom.coords[:, 1]
    v = np.column_stack([0.6 * x - 1.0 * y, 1.0 * x - 0.6 * y])
    vtu_path = write_vtu(
        tmp_path / "steady.vtu",
        geom,
        point_data={"velocity": v, "pressure": np.ones(geom.n_nodes)},
    )

    compute_ftle_from_vtu(vtu_path, T=0.3, integrator="rkf45", field_name="FTLE_fwd", append_to_vtu=True)
    compute_vortex_criteria_from_vtu(vtu_path, append_to_vtu=True)
    append_vtu_fields(vtu_path, point_data={"custom_tag": np.arange(geom.n_nodes, dtype=np.float64)})

    _, pd = read_vtu_geometry(vtu_path)
    for key in ("velocity", "pressure", "FTLE_fwd", "FTLE_fwd_residence_time", "Q", "lambda2", "delta", "custom_tag"):
        assert key in pd, f"Expected '{key}' in updated VTU; found {list(pd.keys())}"
    assert np.allclose(pd["pressure"], 1.0)
