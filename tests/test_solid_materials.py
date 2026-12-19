"""Unit tests for awkt.materials.solids (catalog, 1D/N-D interpolators, CSV loader)."""

from __future__ import annotations

import warnings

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
    MaterialDB,
    NDTabulatedProperty,
    NewtonRaphsonSolver,
    TabulatedProperty,
    add_solid_material,
    get_solid_material_info,
    list_solid_materials,
    load_solid_material_csv,
    load_tabulated_property_csv,
    make_solid_material,
)


def test_solid_catalog_completeness_and_physical_positivity() -> None:
    """Every catalog solid has cited metadata and strictly positive physical properties."""
    names = list_solid_materials()
    assert len(names) == 20
    assert len(list_solid_materials(category="metal")) == 10
    assert len(list_solid_materials(category="elastomer")) == 2

    for name in names:
        info = get_solid_material_info(name)
        assert info["source"]
        assert info["reference"]
        assert info["T_max_K"] > info["T_min_K"]
        mat = make_solid_material(name, out_of_range="raise")
        T_grid = np.linspace(info["T_min_K"], info["T_max_K"], 9).reshape(3, 3)
        for pname in ("rho", "nu", "k", "cp", "E", "alpha"):
            vals = mat.evaluate(pname, 3, 3, fields={"T": T_grid})
            assert vals.shape == (3, 3)
            assert np.all(np.isfinite(vals))
            assert np.all(vals > 0.0), f"{name}.{pname} has non-positive value"

    # Aliases & constant_at_T mode
    mat_alias = make_solid_material("steel_304", constant_at_T=400.0)
    assert mat_alias.name == "stainless_steel_304"
    assert not mat_alias.is_field_dependent("k")
    assert np.isclose(mat_alias.properties["k"], 16.6, rtol=1e-3)


def test_tabulated_property_pchip_derivatives_and_out_of_range() -> None:
    """Analytic PCHIP derivatives match finite differences and respect out_of_range modes."""
    mat = make_solid_material("copper_ofhc", out_of_range="clamp_warn")
    T = np.array([[250.0, 450.0], [650.0, 850.0]])
    for pname in ("k", "cp", "E", "alpha"):
        # Explicit registered analytic derivative
        d_ana = mat.evaluate_derivative(pname, "T", 2, 2, fields={"T": T})
        # Compare with central FD on the property directly
        eps = 1e-4
        f_p = mat.evaluate(pname, 2, 2, fields={"T": T + eps})
        f_m = mat.evaluate(pname, 2, 2, fields={"T": T - eps})
        d_fd = (f_p - f_m) / (2.0 * eps)
        assert np.allclose(d_ana, d_fd, rtol=1e-5, atol=1e-10)

    # Out-of-range: clamp_warn emits once and clamps
    tp_warn = TabulatedProperty([300.0, 500.0], [10.0, 20.0], out_of_range="clamp_warn", name="test_k")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v1 = tp_warn(100.0)
        v2 = tp_warn(900.0)
    assert len(caught) == 1
    assert np.isclose(v1, 10.0)
    assert np.isclose(v2, 20.0)
    assert tp_warn.derivative()(900.0) == 0.0

    # Out-of-range: raise
    tp_strict = TabulatedProperty([300.0, 500.0], [10.0, 20.0], out_of_range="raise", name="strict_k")
    with pytest.raises(ValueError, match="outside valid range"):
        tp_strict(600.0)


def test_nd_tabulated_property_rectilinear_and_scattered() -> None:
    """NDTabulatedProperty supports both rectilinear grids and scattered N-D clouds."""
    T_ax = np.array([300.0, 400.0, 500.0])
    P_ax = np.array([1.0e5, 5.0e5, 10.0e5])
    TT, PP = np.meshgrid(T_ax, P_ax, indexing="ij")
    Z = 2.0 * TT + 1.0e-4 * PP  # exact linear function of (T, P)

    prop_grid = NDTabulatedProperty(
        ("T", "P"), Z, grid_axes=(T_ax, P_ax), method="linear", out_of_range="clamp"
    )
    assert prop_grid.is_structured
    T_q = np.array([[350.0, 425.0]])
    P_q = np.array([[3.0e5, 7.5e5]])
    assert np.allclose(prop_grid(T=T_q, P=P_q), 2.0 * T_q + 1.0e-4 * P_q, rtol=1e-12)

    # Scattered cloud (drop one corner so it is not a full rectilinear grid)
    pts = np.column_stack([TT.ravel()[:-1], PP.ravel()[:-1]])
    vals = Z.ravel()[:-1]
    prop_scat = NDTabulatedProperty(
        ("T", "P"), vals, points=pts, out_of_range="clamp"
    )
    assert not prop_scat.is_structured
    assert np.isclose(prop_scat(350.0, 3.0e5), 2.0 * 350.0 + 1.0e-4 * 3.0e5, rtol=1e-12)
    # Query outside hull falls back cleanly to finite nearest-neighbor value
    assert np.isfinite(prop_scat(500.0, 10.0e5))


def test_csv_loaders_1d_and_2d(tmp_path) -> None:
    """CSV loader parses metadata comments, 1D material tables, and 2D multi-axis tables."""
    csv_1d = tmp_path / "custom_alloy.csv"
    csv_1d.write_text(
        "# source: Lab Measurement\n"
        "# reference: Internal Report 2026\n"
        "T, rho, k, cp\n"
        "300.0, 8100.0, 15.0, 450.0\n"
        "500.0, 8100.0, 19.0, 510.0\n"
        "700.0, 8100.0, 23.0, 570.0\n",
        encoding="utf-8",
    )
    mat = load_solid_material_csv(csv_1d, out_of_range="clamp")
    assert mat.name == "custom_alloy"
    assert mat.metadata["source"] == "Lab Measurement"
    assert not mat.is_field_dependent("rho")
    assert mat.is_field_dependent("k")
    assert mat.has("dk_dT")
    assert np.isclose(mat.evaluate("k", 1, 1, fields={"T": np.array([[400.0]])})[0, 0], 17.0, rtol=1e-2)

    # 2D rectilinear CSV (T, P, k)
    csv_2d = tmp_path / "porosity_k.csv"
    csv_2d.write_text(
        "T, phi, k\n"
        "300.0, 0.0, 10.0\n"
        "300.0, 0.5, 5.0\n"
        "600.0, 0.0, 16.0\n"
        "600.0, 0.5, 8.0\n",
        encoding="utf-8",
    )
    prop_2d = load_tabulated_property_csv(csv_2d, value_col="k", axis_cols=("T", "phi"), method="linear")
    assert isinstance(prop_2d, NDTabulatedProperty)
    assert prop_2d.is_structured
    assert np.isclose(prop_2d(T=450.0, phi=0.25), 9.75, rtol=1e-12)


def test_nonlinear_heat_conduction_with_catalog_solid() -> None:
    """Nonlinear 1D conduction with stainless_steel_304 converges quadratically via exact dk_dT."""
    xs = np.linspace(0.0, 1.0, 11)
    coords = xs[:, None]
    conn = np.column_stack([np.arange(10), np.arange(1, 11)]).astype(np.int64)
    vol_blk = ElementBlock("line2", conn, np.ones(10, dtype=np.int64))
    pt_blk = ElementBlock("point", np.array([[0], [10]], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    geom = Geometry(
        coords=coords,
        blocks=[vol_blk, pt_blk],
        physical_names={"rod": (1, 1), "left": (2, 0), "right": (3, 0)},
    )
    dm = DOFManager(geom, [Field("T", 1)])
    mdb = MaterialDB()
    add_solid_material(mdb, "stainless_steel_304")
    wf = DiffusionForm(field_name="T", domains=("rod",))
    mdb.assign("rod", wf, "stainless_steel_304")

    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=300.0),
        DirichletBC("T", boundaries=("right",), value=900.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-12, max_iter=15)
    u = solver.solve(bcs=bcs, u0=np.full(dm.n_dofs, 600.0))
    T_sol = dm.extract_field(u, "T")

    assert solver.last_info is not None and solver.last_info.iterations <= 6
    # Because k(T) increases monotonically with T for 304 SS, T(x=0.5) must be > 600 K (concave down)
    assert 605.0 < T_sol[5] < 660.0
