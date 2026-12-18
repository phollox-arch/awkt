"""Tests for general mesh-to-mesh field interpolation and initial-value construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from awkt.dof import DOFManager, Field
from awkt.io import (
    build_initial_solution,
    interpolate_field_between_meshes,
    validate_mesh_correlation,
    write_vtu,
)
from awkt.mesh import ElementBlock, Geometry
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def test_initialize_vector_constants_and_callables() -> None:
    """DOFManager.initialize_vector handles constants, vectors, and time-dependent callables."""
    geom = make_unit_square_mesh(4, 3, cell_type="quad4")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("T", 1)])

    u0 = dm.initialize_vector(
        {
            "v": [1.5, -0.5],
            "p": lambda c: 2.0 * c[:, 0] + 3.0 * c[:, 1],
            "T": lambda c, t: 300.0 + 10.0 * t + c[:, 0],
        },
        time=2.0,
    )
    v = dm.extract_field(u0, "v")
    p = dm.extract_field(u0, "p")
    t_arr = dm.extract_field(u0, "T")

    np.testing.assert_allclose(v[:, 0], 1.5)
    np.testing.assert_allclose(v[:, 1], -0.5)
    np.testing.assert_allclose(p, 2.0 * geom.coords[:, 0] + 3.0 * geom.coords[:, 1])
    np.testing.assert_allclose(t_arr, 320.0 + geom.coords[:, 0])


def test_vtu_coarse_to_fine_interpolation_with_transforms_and_overrides(tmp_path: Path) -> None:
    """Interpolate a 3D coarse VTU solution onto a refined 3D mesh with transforms & overrides."""
    geom_c = make_unit_cube_mesh(4, 4, 4, cell_type="hex8")
    geom_f = make_unit_cube_mesh(7, 7, 7, cell_type="hex8")

    # Smooth analytic velocity, pressure, and positive omega on coarse mesh
    xc, yc, zc = geom_c.coords[:, 0], geom_c.coords[:, 1], geom_c.coords[:, 2]
    v_c = np.column_stack((xc + 2.0 * yc, -yc + zc, 0.5 * zc))
    p_c = 10.0 * xc - 4.0 * yc + 2.0 * zc
    w_c = np.exp(1.5 + 0.8 * xc)

    vtu_path = write_vtu(
        tmp_path / "coarse_sol.vtu",
        geom_c,
        point_data={"velocity": v_c, "pressure": p_c, "omega": w_c},
        min_dim=3,
    )

    dm_f = DOFManager(geom_f, [Field("v", 3), Field("p", 1), Field("k", 1), Field("omega", 1)])
    u0 = dm_f.initialize_vector(
        initial_values={"k": 0.02},  # constant override for field not in VTU
        source_file=vtu_path,
        transforms={"omega": lambda w: np.log(np.maximum(w, 1e-6))},
    )

    xf, yf, zf = geom_f.coords[:, 0], geom_f.coords[:, 1], geom_f.coords[:, 2]
    v_exact = np.column_stack((xf + 2.0 * yf, -yf + zf, 0.5 * zf))
    p_exact = 10.0 * xf - 4.0 * yf + 2.0 * zf
    lw_exact = 1.5 + 0.8 * xf

    v_f = dm_f.extract_field(u0, "v")
    p_f = dm_f.extract_field(u0, "p")
    k_f = dm_f.extract_field(u0, "k")
    lw_f = dm_f.extract_field(u0, "omega")

    assert np.linalg.norm(v_f - v_exact) / np.linalg.norm(v_exact) < 0.05
    assert np.linalg.norm(p_f - p_exact) / np.linalg.norm(p_exact) < 0.05
    assert np.linalg.norm(lw_f - lw_exact) / np.linalg.norm(lw_exact) < 0.02
    # Exact nodal coincidence at shared corner (0, 0, 0) and (1, 1, 1)
    np.testing.assert_allclose(v_f[0], v_exact[0], atol=1e-12)
    np.testing.assert_allclose(v_f[-1], v_exact[-1], atol=1e-12)
    np.testing.assert_allclose(k_f, 0.02)


def test_mesh_correlation_rejects_mismatched_geometries(tmp_path: Path) -> None:
    """validate_mesh_correlation rejects shifted, scaled, 3D-vs-2D, and topologically different meshes."""
    geom_base = make_unit_square_mesh(6, 6, cell_type="quad4")
    vtu_base = write_vtu(
        tmp_path / "base.vtu",
        geom_base,
        point_data={"T": geom_base.coords[:, 0]},
        min_dim=2,
    )

    # 1. Shifted geometry
    geom_shifted = make_unit_square_mesh(6, 6, cell_type="quad4")
    geom_shifted.coords[:, 0] += 0.5
    dm_shifted = DOFManager(geom_shifted, [Field("T", 1)])
    with pytest.raises(ValueError, match="not geometrically correlated"):
        dm_shifted.initialize_vector(source_file=vtu_base)

    # 2. Scaled geometry (2x larger)
    geom_scaled = make_unit_square_mesh(6, 6, cell_type="quad4")
    geom_scaled.coords *= 2.0
    dm_scaled = DOFManager(geom_scaled, [Field("T", 1)])
    with pytest.raises(ValueError, match="not geometrically correlated"):
        dm_scaled.initialize_vector(source_file=vtu_base)

    # 3. Same bounding box [-1, 1]^2, wildly different topology (full square vs. thin outer ring)
    sq_coords = geom_base.coords * 2.0 - 1.0  # [-1, 1]^2
    th = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    ring_coords = np.vstack(
        [np.column_stack((r * np.cos(th), r * np.sin(th))) for r in (0.85, 1.0)]
    )
    # Center of square has no nearby ring nodes -> reverse_p99 fails
    report = validate_mesh_correlation(sq_coords, ring_coords, raise_on_mismatch=False)
    assert not report.is_compatible
    assert report.reverse_p99_rel_dist > 0.10
    with pytest.raises(ValueError, match="not geometrically correlated"):
        interpolate_field_between_meshes(sq_coords, np.ones(len(sq_coords)), ring_coords)

    # 4. Non-flat 3D source -> 2D target rejected
    geom_3d = make_unit_cube_mesh(3, 3, 3, cell_type="hex8")
    with pytest.raises(ValueError, match="Incompatible spatial dimensions"):
        validate_mesh_correlation(geom_3d.coords, geom_base.coords)


def test_initialize_vector_smooth_bc_blending() -> None:
    """bc_blend_radius smoothly transitions interior initial values into new Dirichlet BCs."""
    from awkt.dof import DirichletBC

    geom = make_unit_square_mesh(10, 10, cell_type="quad4")
    dm = DOFManager(geom, [Field("T", 1)])
    bcs = [DirichletBC("T", boundaries=("bottom",), value=100.0)]

    u0 = dm.initialize_vector({"T": 0.0}, bcs=bcs, bc_blend_radius=0.1)
    t_vals = dm.extract_field(u0, "T")
    y = geom.coords[:, 1]

    # Exact BC value on bottom wall y == 0
    np.testing.assert_allclose(t_vals[y < 1e-12], 100.0, atol=1e-12)
    # Smooth exponential decay 100 * exp(-y / 0.1) in interior
    np.testing.assert_allclose(t_vals, 100.0 * np.exp(-y / 0.1), rtol=1e-10, atol=1e-10)


def test_segregated_per_group_backends_and_adaptive_damping() -> None:
    """Verify per-group backends, validation, warmup_iters, relaxation_ramp_iters, and adaptive_relaxation."""
    from awkt.assembly import Assembler
    from awkt.dof import DirichletBC
    from awkt.materials import MaterialDB
    from awkt.solvers import SciPyBackend, SegregatedCoupledSolver
    from awkt.weak_forms import DiffusionForm

    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    dm = DOFManager(geom, [Field("u", 1), Field("w", 1)])
    mdb = MaterialDB()
    mdb.define_material("m1", k=lambda u: 1.0 + 0.2 * u ** 2, rho=1.0, cp=1.0)
    mdb.define_material("m2", k=lambda w: 1.0 + 0.1 * w ** 2, rho=1.0, cp=1.0)
    wf1 = DiffusionForm("u", domains=("domain",), name="diff_u")
    wf2 = DiffusionForm("w", domains=("domain",), name="diff_w")
    mdb.assign("domain", wf1, "m1")
    mdb.assign("domain", wf2, "m2")
    asm = Assembler(geom, dm, mdb, [wf1, wf2])

    # Length mismatch in backends must raise ValueError
    with pytest.raises(ValueError, match="Length of backends"):
        SegregatedCoupledSolver(asm, [("u",), ("w",)], backends=[SciPyBackend()])

    # Track calls to verify distinct per-group backends are invoked
    calls = {"u": 0, "w": 0}

    class _CountingBackend(SciPyBackend):
        def __init__(self, tag: str, method: str = "spsolve") -> None:
            super().__init__(method=method)
            self.tag = tag

        def solve_linear(self, A, b):
            calls[self.tag] += 1
            return super().solve_linear(A, b)

    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0),
        DirichletBC("u", boundaries=("right",), value=1.0),
        DirichletBC("w", boundaries=("bottom",), value=0.0),
        DirichletBC("w", boundaries=("top",), value=1.0),
    ]
    solver = SegregatedCoupledSolver(
        asm,
        field_groups=[("u",), ("w",)],
        backends=[_CountingBackend("u", "spsolve"), _CountingBackend("w", "gmres")],
        relaxations=(0.8, 0.8),
        pseudo_dts=(0.5, 0.5),
        adaptive_relaxation=True,
        relaxation_ramp_iters=2,
        warmup_groups=(0,),
        warmup_iters=2,
        max_iter=25,
        rtol=1e-6,
        atol=1e-9,
        verbose=False,
    )
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert calls["u"] >= 3  # 2 warmups + >=1 coupled sweep
    assert calls["w"] >= 1
    assert np.all(np.isfinite(sol))
