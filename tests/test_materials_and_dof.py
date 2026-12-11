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

"""Tests for MaterialDB domain+weak_form binding and monolithic DOFManager."""

from __future__ import annotations

import sys
import types
import numpy as np
import pytest

from awkt.assembly import Assembler
from awkt.dof import DOFManager, DirichletBC, Field
from awkt.materials import (
    MaterialDB,
    coolprop_property,
    get_standard_material,
    list_standard_materials,
)
from awkt.solvers import NewtonRaphsonSolver
from awkt.weak_forms import DiffusionForm, LinearElasticityForm
from tests.conftest import make_unit_square_mesh


def test_material_db_binds_to_domain_and_weak_form() -> None:
    """Verify MaterialDB assigns distinct materials per (domain, weak_form) and evaluates dk/dT."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4", split_x=True)

    wf_diff = DiffusionForm("T", domains=("left_dom", "right_dom"), name="heat")
    wf_elast = LinearElasticityForm("u", domains=("left_dom",), name="mech")

    mdb = MaterialDB()
    mdb.define_material("copper_thermal", k=lambda T: 380.0 + 0.1 * T)
    mdb.define_material("copper_mech", E=110e9, nu=0.34)
    mdb.define_material("ceramic", k=5.0)

    # Same domain ('left_dom') gets different materials for different weak forms
    mdb.assign("left_dom", wf_diff, "copper_thermal")
    mdb.assign("left_dom", wf_elast, "copper_mech")
    mdb.assign("right_dom", wf_diff, "ceramic")

    m_heat_left = mdb.resolve(1, wf_diff, geometry=geom)
    m_mech_left = mdb.resolve(1, wf_elast, geometry=geom)
    m_heat_right = mdb.resolve(2, wf_diff, geometry=geom)

    assert m_heat_left.name == "copper_thermal"
    assert m_mech_left.name == "copper_mech"
    assert m_heat_right.name == "ceramic"

    T_qp = np.full((3, 4), 100.0)
    k_vals = m_heat_left.evaluate("k", 3, 4, fields={"T": T_qp})
    dk_dT = m_heat_left.evaluate_derivative("k", "T", 3, 4, fields={"T": T_qp})
    np.testing.assert_allclose(k_vals, 390.0)
    np.testing.assert_allclose(dk_dT, 0.1)


def test_dof_manager_multi_domain_and_dirichlet() -> None:
    """Verify domain-restricted fields and component-wise Dirichlet BC collection."""
    geom = make_unit_square_mesh(4, 2, cell_type="quad4", split_x=True)
    # 'u' lives only on left_dom (x <= 0.5), 'T' lives on both domains
    dof_mgr = DOFManager(
        geom,
        [
            Field("u", n_components=2, domains=("left_dom",)),
            Field("T", n_components=1),
        ],
    )
    left_nodes = geom.get_nodes_by_tags(["left_dom"], ref_dim=2)
    assert dof_mgr.n_dofs == 2 * left_nodes.size + geom.n_nodes

    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("T", boundaries=("right",), value=lambda coords, t: 100.0 + coords[:, 1]),
    ]
    d_dofs, d_vals, free_dofs = dof_mgr.collect_dirichlet(bcs, time=0.0)
    assert d_dofs.size == 3 + 3  # 3 nodes on left (ux only) + 3 nodes on right (T)
    assert free_dofs.size + d_dofs.size == dof_mgr.n_dofs
    assert np.all(d_vals[:3] == 0.0)
    np.testing.assert_allclose(d_vals[3:], np.array([100.0, 100.5, 101.0]))


def test_standard_material_presets() -> None:
    """Verify built-in water, air, steel, aluminum, and copper material presets."""
    expected_names = ("water", "air", "steel", "aluminum", "copper")
    assert list_standard_materials() == expected_names

    mdb = MaterialDB.with_defaults()
    for name in expected_names:
        mat = mdb.get_material(name)
        assert mat.has("rho") and mat.has("k") and mat.has("cp")

    for fluid in ("water", "air"):
        mat = mdb.get_material(fluid)
        assert mat.has("mu")

    for solid in ("steel", "aluminum", "copper"):
        mat = mdb.get_material(solid)
        assert mat.has("E") and mat.has("nu") and mat.has("alpha") and mat.has("T_ref")

    # Mutating a fetched copy must not alter the preset registry
    water_copy = get_standard_material("water")
    water_copy.properties["rho"] = 1234.0
    assert mdb.get_material("water").properties["rho"] != 1234.0


def test_coolprop_material_missing_dependency_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clear ImportError when CoolProp is not installed."""
    monkeypatch.setitem(sys.modules, "CoolProp", None)
    monkeypatch.setitem(sys.modules, "CoolProp.CoolProp", None)

    mdb = MaterialDB()
    mat = mdb.add_coolprop_material("Water", properties=("rho", "h"))
    with pytest.raises(ImportError, match="CoolProp is required"):
        mat.evaluate("h", 2, 4, fields={"T": np.full((2, 4), 300.0)})


def test_coolprop_material_evaluation_derivatives_and_nonlinear_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CoolProp property mapping, quadrature evaluation, derivatives, and nonlinear FEM."""
    recorded_calls: list[tuple[str, str, str, str]] = []

    def fake_props_si(out_key: str, in1_key: str, v1, in2_key: str, v2, fluid: str):
        """Lightweight deterministic thermo model mimicking CoolProp PropsSI."""
        recorded_calls.append((out_key, in1_key, in2_key, fluid))
        a1 = np.asarray(v1, dtype=np.float64)
        a2 = np.asarray(v2, dtype=np.float64)
        if out_key == "L" and in1_key == "T" and in2_key == "P":
            return 0.5 + 0.002 * (a1 - 273.15) + 1e-8 * (a2 - 101325.0)
        if out_key == "H" and in1_key == "T" and in2_key == "P":
            return 4184.0 * (a1 - 273.15) + 0.001 * a2
        if out_key == "D" and in1_key == "T" and in2_key == "P":
            return 1000.0 - 0.2 * (a1 - 273.15)
        if out_key == "T" and in1_key == "H" and in2_key == "P":
            return 273.15 + (a1 - 0.001 * a2) / 4184.0
        raise ValueError(f"Unexpected mock PropsSI query: {(out_key, in1_key, in2_key, fluid)}")

    cp_mod = types.ModuleType("CoolProp")
    cp_sub = types.ModuleType("CoolProp.CoolProp")
    cp_sub.PropsSI = fake_props_si  # type: ignore[attr-defined]
    cp_mod.CoolProp = cp_sub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "CoolProp", cp_mod)
    monkeypatch.setitem(sys.modules, "CoolProp.CoolProp", cp_sub)

    mdb = MaterialDB()
    water = mdb.add_coolprop_material(
        "Water",
        properties=("rho", "k", "h"),
        default_temperature=300.0,
        default_pressure=101325.0,
        backend="HEOS",
    )
    assert water.metadata["fluid"] == "HEOS::Water"

    # 1. Fallback to defaults when fields={}
    h_ref = water.evaluate("h", 2, 3, fields={})
    np.testing.assert_allclose(h_ref, 4184.0 * (300.0 - 273.15) + 0.001 * 101325.0)

    # 2. Vectorized (E, Q) evaluation & automatic central-FD derivative dh/dT
    T_qp = np.array([[290.0, 310.0], [320.0, 340.0]], dtype=np.float64)
    p_qp = np.full((2, 2), 200000.0, dtype=np.float64)
    h_vals = water.evaluate("h", 2, 2, fields={"T": T_qp, "p": p_qp})
    np.testing.assert_allclose(h_vals, 4184.0 * (T_qp - 273.15) + 0.001 * p_qp)
    dh_dT = water.evaluate_derivative("h", "T", 2, 2, fields={"T": T_qp, "p": p_qp})
    np.testing.assert_allclose(dh_dT, 4184.0, rtol=1e-6)

    # 3. Custom input_pair=("H", "P") and temp_offset
    t_from_h = coolprop_property(
        "Water",
        "T",
        input_pair=("H", "P"),
        state_fields=("h", "p"),
        state_defaults=(1e5, 101325.0),
    )
    np.testing.assert_allclose(
        t_from_h({"h": h_vals, "p": p_qp}),
        T_qp,
        atol=1e-10,
    )

    # 4. Nonlinear steady heat conduction using CoolProp-backed k(T)
    geom = make_unit_square_mesh(4, 2, cell_type="quad4")
    wf = DiffusionForm("T", domains=("domain",), source=0.0)
    mdb.assign("domain", wf, "water")
    dof_mgr = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=300.0),
        DirichletBC("T", boundaries=("right",), value=350.0),
    ]
    u0 = np.full(dof_mgr.n_dofs, 320.0, dtype=np.float64)
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged
    T_num = dof_mgr.extract_field(sol, "T")
    # Linear k(T) = a + b*(T - 273.15) has exact analytical monotonic profile between 300 and 350
    assert np.all(T_num >= 300.0 - 1e-12) and np.all(T_num <= 350.0 + 1e-12)
    assert any(call[3] == "HEOS::Water" for call in recorded_calls)
