"""Unit tests for vortex & eddy identification criteria (Q, lambda2, Delta, lambda_ci)."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    DOFManager,
    ElementBlock,
    Field,
    Geometry,
    compute_vortex_criteria,
    vortex_criteria_from_gradient,
    write_vtu,
)


def _make_unit_quad4_mesh(nx: int = 4, ny: int = 4, bounds=(-1.0, 1.0)) -> Geometry:
    lo, hi = bounds
    xs = np.linspace(lo, hi, nx + 1)
    ys = np.linspace(lo, hi, ny + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel()])
    conn = []
    for i in range(nx):
        for j in range(ny):
            n0 = i * (ny + 1) + j
            n1 = (i + 1) * (ny + 1) + j
            n2 = (i + 1) * (ny + 1) + (j + 1)
            n3 = i * (ny + 1) + (j + 1)
            conn.append([n0, n1, n2, n3])
    blk = ElementBlock("quad4", np.asarray(conn, dtype=np.int64), np.ones(len(conn), dtype=np.int64))
    return Geometry(coords=coords, blocks=[blk], physical_names={"fluid": (1, 2)})


def _make_tri6_patch() -> Geometry:
    """Two-triangle quadratic tri6 square [-1, 1]^2 to verify corner-node L2 projection."""
    coords = np.array(
        [
            [-1.0, -1.0],  # 0
            [1.0, -1.0],   # 1
            [1.0, 1.0],    # 2
            [-1.0, 1.0],   # 3
            [0.0, -1.0],   # 4 (mid 0-1)
            [1.0, 0.0],    # 5 (mid 1-2)
            [0.0, 0.0],    # 6 (mid 0-2)
            [0.0, 1.0],    # 7 (mid 2-3)
            [-1.0, 0.0],   # 8 (mid 3-0)
        ],
        dtype=np.float64,
    )
    conn = np.array(
        [
            [0, 1, 2, 4, 5, 6],
            [0, 2, 3, 6, 7, 8],
        ],
        dtype=np.int64,
    )
    blk = ElementBlock("tri6", conn, np.ones(2, dtype=np.int64))
    return Geometry(coords=coords, blocks=[blk], physical_names={"fluid": (1, 2)})


def _make_unit_hex8_mesh(n: int = 3) -> Geometry:
    xs = np.linspace(-1.0, 1.0, n + 1)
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


def test_canonical_flows_exact_invariants() -> None:
    """Verify Q, lambda2, Delta, lambda_ci, and vorticity on canonical velocity gradients."""
    omega = 2.5
    gamma = 4.0
    strain = 1.8

    # 1. Solid-body rotation: v = (-omega*y, omega*x, 0)
    J_rot = np.array([[0.0, -omega, 0.0], [omega, 0.0, 0.0], [0.0, 0.0, 0.0]])
    res = vortex_criteria_from_gradient(J_rot)
    assert np.isclose(res["Q"], omega ** 2, rtol=1e-12)
    assert np.isclose(res["lambda2"], -(omega ** 2), rtol=1e-12)
    assert np.isclose(res["delta"], (omega ** 6) / 27.0, rtol=1e-12)
    assert np.isclose(res["swirling_strength"], omega, rtol=1e-12)
    assert np.allclose(res["vorticity"], [0.0, 0.0, 2.0 * omega], atol=1e-12)

    # 2. Simple shear: v = (gamma*y, 0, 0) -> vorticity nonzero, all vortex criteria == 0
    J_shear = np.array([[0.0, gamma, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    res = vortex_criteria_from_gradient(J_shear)
    assert np.isclose(res["Q"], 0.0, atol=1e-13)
    assert np.isclose(res["lambda2"], 0.0, atol=1e-13)
    assert np.isclose(res["delta"], 0.0, atol=1e-13)
    assert np.isclose(res["swirling_strength"], 0.0, atol=1e-13)
    assert np.isclose(res["vorticity_magnitude"], gamma, rtol=1e-12)

    # 3. Pure irrotational strain: v = (a*x, -a*y, 0)
    J_strain = np.array([[strain, 0.0, 0.0], [0.0, -strain, 0.0], [0.0, 0.0, 0.0]])
    res = vortex_criteria_from_gradient(J_strain)
    assert np.isclose(res["Q"], -(strain ** 2), rtol=1e-12)
    assert np.isclose(res["lambda2"], strain ** 2, rtol=1e-12)
    assert np.isclose(res["delta"], -(strain ** 6) / 27.0, rtol=1e-12)
    assert np.isclose(res["swirling_strength"], 0.0, atol=1e-13)
    assert np.isclose(res["vorticity_magnitude"], 0.0, atol=1e-13)


def test_burgers_vortex_core_stretching_distinction() -> None:
    """In a stretched 3D Burgers vortex with alpha < omega0 < sqrt(3)*alpha: Q < 0, lambda2 < 0, Delta > 0."""
    alpha = 2.0
    omega0 = 2.6  # between alpha=2.0 and sqrt(3)*alpha=3.464
    J = np.array(
        [
            [-alpha, -omega0, 0.0],
            [omega0, -alpha, 0.0],
            [0.0, 0.0, 2.0 * alpha],
        ]
    )
    res = vortex_criteria_from_gradient(J)
    expected_Q = omega0 ** 2 - 3.0 * alpha ** 2
    expected_l2 = alpha ** 2 - omega0 ** 2
    expected_delta = (omega0 ** 2) * ((omega0 ** 2 + 9.0 * alpha ** 2) ** 2) / 27.0

    assert expected_Q < 0.0 and expected_l2 < 0.0 and expected_delta > 0.0
    assert np.isclose(res["Q"], expected_Q, rtol=1e-12)
    assert np.isclose(res["lambda2"], expected_l2, rtol=1e-12)
    assert np.isclose(res["delta"], expected_delta, rtol=1e-12)
    assert np.isclose(res["swirling_strength"], omega0, rtol=1e-12)


def test_mesh_projection_tri6_and_hex8_dof_vector(tmp_path) -> None:
    """Verify exact recovery on quadratic tri6 (including corners) and 3D hex8 with DOFManager + VTU."""
    # 2D quadratic tri6: solid-body rotation
    geom2 = _make_tri6_patch()
    omega = 3.0
    v2 = np.column_stack([-omega * geom2.coords[:, 1], omega * geom2.coords[:, 0]])
    res2 = compute_vortex_criteria(geom2, v2, include_gradient=True)
    assert np.allclose(res2["Q"], omega ** 2, rtol=1e-11)
    assert np.allclose(res2["lambda2"], -(omega ** 2), rtol=1e-11)
    assert np.allclose(res2["delta"], (omega ** 6) / 27.0, rtol=1e-11)
    assert np.allclose(res2["swirling_strength"], omega, rtol=1e-11)
    assert np.allclose(res2["vorticity"], 2.0 * omega, rtol=1e-11)
    assert res2["velocity_gradient"].shape == (geom2.n_nodes, 2, 2)

    # 3D hex8 via global DOFManager vector + helical flow + VTU export
    geom3 = _make_unit_hex8_mesh(n=2)
    dm = DOFManager(geom3, [Field("v", 3), Field("p", 1)])
    w_ax = 1.5
    v3 = np.column_stack([
        -omega * geom3.coords[:, 1],
        omega * geom3.coords[:, 0],
        np.full(geom3.n_nodes, w_ax),
    ])
    u = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u, "v", v3)

    res3 = compute_vortex_criteria(geom3, u, dof_manager=dm, vel_field="v")
    assert np.allclose(res3["Q"], omega ** 2, rtol=1e-11)
    assert np.allclose(res3["lambda2"], -(omega ** 2), rtol=1e-11)
    assert np.allclose(res3["delta"], (omega ** 6) / 27.0, rtol=1e-11)
    assert np.allclose(res3["helicity"], 2.0 * omega * w_ax, rtol=1e-11)

    vtu_path = tmp_path / "vortex.vtu"
    write_vtu(vtu_path, geom3, point_data={"velocity": v3, **res3})
    assert vtu_path.exists() and vtu_path.stat().st_size > 0


def test_lamb_oseen_vortex_core_vs_potential_tail() -> None:
    """Lamb-Oseen vortex on 2D quad4 mesh: Q>0, lambda2<0, Delta>0 in core; Q<0, lambda2>0 in tail."""
    geom = _make_unit_quad4_mesh(nx=16, ny=16, bounds=(-2.0, 2.0))
    x, y = geom.coords[:, 0], geom.coords[:, 1]
    r2 = x ** 2 + y ** 2
    r0 = 0.5
    gamma_circ = 2.0 * np.pi
    # v_theta / r = (Gamma / (2*pi*r^2)) * (1 - exp(-r^2 / r0^2))
    factor = np.where(
        r2 > 1e-12,
        (gamma_circ / (2.0 * np.pi * np.maximum(r2, 1e-12))) * (1.0 - np.exp(-r2 / (r0 ** 2))),
        gamma_circ / (2.0 * np.pi * r0 ** 2),
    )
    v = np.column_stack([-factor * y, factor * x])
    res = compute_vortex_criteria(geom, v)

    r = np.sqrt(r2)
    core = r < 0.35
    tail = r > 1.35
    assert np.all(res["Q"][core] > 0.0)
    assert np.all(res["lambda2"][core] < 0.0)
    assert np.all(res["delta"][core] > 0.0)
    assert np.all(res["swirling_strength"][core] > 0.0)

    assert np.all(res["Q"][tail] < 0.0)
    assert np.all(res["lambda2"][tail] > 0.0)
    assert np.all(res["swirling_strength"][tail] == 0.0)


def test_vortex_criteria_validation_errors() -> None:
    geom = _make_unit_quad4_mesh(nx=2, ny=2)
    with pytest.raises(ValueError, match="dof_manager"):
        compute_vortex_criteria(geom, np.zeros(10))
    with pytest.raises(ValueError, match="grad_v"):
        vortex_criteria_from_gradient(np.zeros((5, 4, 4)))
