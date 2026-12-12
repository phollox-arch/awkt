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

"""Tests for two-phase CoolProp helpers, EnthalpyTransportForm (Path A), and LowMachBoilingFlowForm (Path B)."""

from __future__ import annotations

import sys
import types
import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    EnthalpyTransportForm,
    Field,
    LowMachBoilingFlowForm,
    MaterialDB,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    evaluate_boiling_diagnostics,
)
from tests.conftest import make_unit_square_mesh


def _install_mock_water_coolprop(monkeypatch: pytest.MonkeyPatch, smooth_rho_jump: bool = False) -> None:
    """Install a realistic Water/Steam PropsSI mock (failing on 2-phase L/V like real CoolProp)."""
    h_f_0, h_g_0 = 4.19e5, 2.676e6
    t_sat_0 = 373.15
    cp_f, cp_v = 4216.0, 2080.0
    rho_f, rho_g = (958.0, 40.0) if smooth_rho_jump else (958.0, 0.60)
    k_f, k_g = 0.679, 0.025
    mu_f, mu_g = 2.8e-4, 1.2e-5

    def fake_props_si(out_key: str, in1_key: str, v1, in2_key: str, v2, fluid: str):
        """Thermodynamic Water/Steam EOS mimicking CoolProp PropsSI behavior."""
        a1 = np.asarray(v1, dtype=np.float64)
        a2 = np.asarray(v2, dtype=np.float64)

        # Saturation curve queries: PropsSI(out, "P", p, "Q", q, fluid)
        if in1_key == "P" and in2_key == "Q":
            q = a2
            if out_key == "H":
                return np.where(q < 0.5, h_f_0, h_g_0)
            if out_key == "D":
                return np.where(q < 0.5, rho_f, rho_g)
            if out_key == "T":
                return np.full_like(q, t_sat_0, dtype=np.float64)
            if out_key == "L":
                return np.where(q < 0.5, k_f, k_g)
            if out_key == "V":
                return np.where(q < 0.5, mu_f, mu_g)
            if out_key == "C":
                return np.where(q < 0.5, cp_f, cp_v)
            raise ValueError(f"Unsupported saturation query {out_key}")

        # State queries: PropsSI(out, "H", h, "P", p, fluid)
        if in1_key == "H" and in2_key == "P":
            h = a1
            if out_key == "T":
                return np.where(
                    h < h_f_0,
                    t_sat_0 + (h - h_f_0) / cp_f,
                    np.where(h <= h_g_0, t_sat_0, t_sat_0 + (h - h_g_0) / cp_v),
                )
            if out_key == "D":
                x = np.clip((h - h_f_0) / (h_g_0 - h_f_0), 0.0, 1.0)
                v_spec = (1.0 - x) / rho_f + x / rho_g
                return 1.0 / v_spec
            if out_key in ("L", "V", "C"):
                if np.any((h >= h_f_0) & (h <= h_g_0)):
                    raise ValueError(f"Two-phase inputs not supported for {out_key} in CoolProp.")
                is_liq = h < h_f_0
                if out_key == "L":
                    return np.where(is_liq, k_f, k_g)
                if out_key == "V":
                    return np.where(is_liq, mu_f, mu_g)
                return np.where(is_liq, cp_f, cp_v)

        raise ValueError(f"Unexpected mock PropsSI query: {(out_key, in1_key, in2_key, fluid)}")

    cp_mod = types.ModuleType("CoolProp")
    cp_sub = types.ModuleType("CoolProp.CoolProp")
    cp_sub.PropsSI = fake_props_si  # type: ignore[attr-defined]
    cp_mod.CoolProp = cp_sub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "CoolProp", cp_mod)
    monkeypatch.setitem(sys.modules, "CoolProp.CoolProp", cp_sub)


def test_coolprop_two_phase_properties_and_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify two-phase CoolProp material handles liquid, boiling dome, and vapor cleanly."""
    _install_mock_water_coolprop(monkeypatch)
    mdb = MaterialDB()
    mat = mdb.add_coolprop_boiling_material("Water", default_enthalpy=3.0e5)

    h_pts = np.array([[2.5e5, 1.5475e6, 2.9e6]], dtype=np.float64)
    k_vals = mat.evaluate("k", 1, 3, fields={"h": h_pts})
    mu_vals = mat.evaluate("mu", 1, 3, fields={"h": h_pts})
    assert k_vals[0, 0] == pytest.approx(0.679)
    assert 0.025 < k_vals[0, 1] < 0.679
    assert k_vals[0, 2] == pytest.approx(0.025)
    assert 1.2e-5 < mu_vals[0, 1] < 2.8e-4

    diag = evaluate_boiling_diagnostics(mat, h_pts[0])
    np.testing.assert_allclose(diag["phase"], [0.0, 1.0, 2.0])
    assert diag["quality"][0] == 0.0
    assert 0.45 < diag["quality"][1] < 0.55
    assert diag["quality"][2] == 1.0
    assert diag["temperature"][1] == pytest.approx(373.15)


def test_enthalpy_transport_path_a_boiling_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Path A EnthalpyTransportForm FD Jacobian and sinusoidal wall boiling pipe."""
    _install_mock_water_coolprop(monkeypatch)
    geom = make_unit_square_mesh(16, 4, cell_type="quad4")
    # Stretch to [0, 2.0] x [0, 0.1] pipe
    geom.coords[:, 0] *= 2.0
    geom.coords[:, 1] *= 0.1

    h_in = 3.01e5
    mdb = MaterialDB()
    mat = mdb.add_coolprop_boiling_material("Water", pres_field=None, default_enthalpy=h_in)
    mat.properties["mass_flux"] = np.array([10.0, 0.0], dtype=np.float64)

    wf = EnthalpyTransportForm("h", domains=("domain",), supg=True)
    mdb.assign("domain", wf, mat.name)

    def sin_flux(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Sinusoidal wall heat flux [W/m^2]."""
        return 1.5e6 * np.sin(np.pi * coords[..., 0] / 2.0) ** 2

    wall_bc = NeumannFluxForm("h", domains=("bottom", "top"), flux=sin_flux)
    dm = DOFManager(geom, [Field("h", 1)])
    asm = Assembler(geom, dm, mdb, [wf, wall_bc])

    # 1. FD Jacobian check in subcooled region
    u_test = np.full(dm.n_dofs, 3.2e5, dtype=np.float64) + 1e3 * geom.coords[:, 0]
    J_ana, _ = asm.assemble_system(u=u_test)
    J_fd = np.zeros_like(J_ana.toarray())
    eps = 1e-2
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u_test + du) - asm.assemble_residual(u_test - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana.toarray(), J_fd, rtol=1e-4, atol=1e-4)

    # 2. Nonlinear solve across liquid -> boiling -> vapor
    bcs = [DirichletBC("h", boundaries=("inlet" if "inlet" in geom.physical_names else "left",), value=h_in)]
    u0 = np.full(dm.n_dofs, h_in, dtype=np.float64)
    solver = NewtonRaphsonSolver(asm, rtol=1e-8, atol=1e-4, max_iter=35, line_search=True, verbose=False)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged

    h_nodal = dm.extract_field(sol, "h")
    diag = evaluate_boiling_diagnostics(mat, h_nodal)
    # Energy balance: integral(q_wall) = 2 * (0.5 * 1.5e6 * 2.0) = 3.0e6 W/m; G*H = 10 * 0.1 = 1.0 kg/(m*s)
    # -> mean outlet enthalpy ~ 3.01e5 + 3.0e6 = 3.301e6 J/kg (all three phases present!)
    assert np.any(diag["phase"] == 0.0)
    assert np.any(diag["phase"] == 1.0)
    assert np.any(diag["phase"] == 2.0)


def test_low_mach_boiling_flow_path_b_coupled_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Path B LowMachBoilingFlowForm FD Jacobian and variable-density flow acceleration."""
    _install_mock_water_coolprop(monkeypatch, smooth_rho_jump=False)
    geom_fd = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb_fd = MaterialDB()
    mat_fd = mdb_fd.add_coolprop_boiling_material(
        "Water",
        pres_field="p",
        default_pressure=101325.0,
        pressure_offset=101325.0,
        enthalpy_smoothing=1.5e4,
    )
    wf_fd = LowMachBoilingFlowForm(
        "v", "p", "h", domains=("domain",), stabilization=True, min_diffusivity=1e-2
    )
    mdb_fd.assign("domain", wf_fd, mat_fd.name)
    dm_fd = DOFManager(geom_fd, [Field("v", 2), Field("p", 1), Field("h", 1)])
    asm_fd = Assembler(geom_fd, dm_fd, mdb_fd, [wf_fd])

    rng = np.random.default_rng(7)
    u_fd = np.zeros(dm_fd.n_dofs)
    u_fd[dm_fd.field_slices["v"]] = 0.5 + 0.1 * rng.standard_normal(geom_fd.n_nodes * 2)
    u_fd[dm_fd.field_slices["p"]] = 10.0 * rng.standard_normal(geom_fd.n_nodes)
    # Place enthalpy inside two-phase region so drho/dh != 0
    u_fd[dm_fd.field_slices["h"]] = 1.0e6 + 5.0e4 * rng.standard_normal(geom_fd.n_nodes)

    J_ana, _ = asm_fd.assemble_system(u=u_fd)
    J_dense = J_ana.toarray()
    J_num = np.zeros_like(J_dense)
    for j in range(dm_fd.n_dofs):
        step = 1e-1 if j >= dm_fd.field_slices["h"].start else 1e-6
        du = np.zeros(dm_fd.n_dofs)
        du[j] = step
        J_num[:, j] = (asm_fd.assemble_residual(u_fd + du) - asm_fd.assemble_residual(u_fd - du)) / (2.0 * step)
    np.testing.assert_allclose(J_dense, J_num, rtol=1e-4, atol=1e-4)

    # Solve coupled 2D heated pipe boiling across liquid -> boiling -> vapor with full density ratio
    geom = make_unit_square_mesh(20, 4, cell_type="quad4")
    geom.coords[:, 0] *= 2.0
    geom.coords[:, 1] *= 0.1
    h_in = 4.05e5
    u_in = 0.015

    mdb = MaterialDB()
    mat = mdb.add_coolprop_boiling_material(
        "Water",
        pres_field="p",
        default_enthalpy=h_in,
        default_pressure=101325.0,
        pressure_offset=101325.0,
        enthalpy_smoothing=1.5e4,
    )
    wf = LowMachBoilingFlowForm(
        "v", "p", "h", domains=("domain",), stabilization=True, min_diffusivity=1e-2
    )
    mdb.assign("domain", wf, mat.name)
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("h", 1)])

    def v_inlet(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Parabolic liquid inflow."""
        y = coords[:, 1]
        return np.column_stack((6.0 * u_in * y * (0.1 - y) / 0.01, np.zeros_like(y)))

    bcs = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
        DirichletBC("h", boundaries=("left",), value=h_in),
    ]
    sol = np.zeros(dm.n_dofs)
    dm.insert_field(sol, "v", v_inlet(geom.coords))
    sol[dm.field_slices["h"]] = h_in

    last_solver: NewtonRaphsonSolver | None = None
    for q_peak in (2.5e5, 4.5e5):
        wall_bc = NeumannFluxForm(
            "h",
            domains=("bottom", "top"),
            flux=lambda c, t=0.0, qp=q_peak: qp * np.sin(np.pi * c[..., 0] / 2.0) ** 2,
        )
        asm = Assembler(geom, dm, mdb, [wf, wall_bc])
        last_solver = NewtonRaphsonSolver(asm, rtol=1e-7, atol=1e-4, max_iter=35, line_search=True, verbose=False)
        sol = last_solver.solve(bcs=bcs, u0=sol)
    assert last_solver is not None and last_solver.last_info is not None and last_solver.last_info.converged

    v_sol = dm.extract_field(sol, "v")
    h_sol = dm.extract_field(sol, "h")
    diag = evaluate_boiling_diagnostics(mat, h_sol)
    assert np.any(diag["phase"] == 0.0)
    assert np.any(diag["phase"] == 1.0)
    assert np.any(diag["phase"] == 2.0)
    # Thermal expansion across boiling must accelerate the outlet velocity well above inlet velocity
    v_in_max = v_inlet(geom.coords)[:, 0].max()
    assert v_sol[:, 0].max() > 10.0 * v_in_max


def test_thermal_flow_optimized_default_and_verbose_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default mode is 'optimized'; 'verbose' runs uncached PropsSI calls for full EOS fidelity."""
    _install_mock_water_coolprop(monkeypatch, smooth_rho_jump=True)

    # 1. Verify defaults and validation
    wf_a_def = EnthalpyTransportForm("h", domains=("domain",))
    wf_b_def = LowMachBoilingFlowForm("v", "p", "h", domains=("domain",))
    assert wf_a_def.mode == "optimized"
    assert wf_b_def.mode == "optimized"
    mdb_check = MaterialDB()
    assert mdb_check.add_coolprop_material("Water").metadata["mode"] == "optimized"
    assert mdb_check.add_coolprop_boiling_material("Water").metadata["mode"] == "optimized"

    with pytest.raises(ValueError, match="Unknown mode"):
        EnthalpyTransportForm("h", domains=("domain",), mode="fast")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown mode"):
        LowMachBoilingFlowForm("v", "p", "h", domains=("domain",), mode="fast")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown mode"):
        mdb_check.add_coolprop_boiling_material("Water", mode="fast")  # type: ignore[arg-type]

    # 2. Wrap mock PropsSI to count invocations in verbose vs optimized solves
    import CoolProp.CoolProp as cp_sub

    orig_props_si = cp_sub.PropsSI
    call_counter = {"n": 0}

    def counting_props_si(*args, **kwargs):
        """Count PropsSI queries forwarded to the underlying mock."""
        call_counter["n"] += 1
        return orig_props_si(*args, **kwargs)

    monkeypatch.setattr(cp_sub, "PropsSI", counting_props_si)

    geom = make_unit_square_mesh(nx=10, ny=3, cell_type="quad4")
    geom.coords[:, 0] *= 2.0
    geom.coords[:, 1] *= 0.1
    h_in, u_in = 4.05e5, 0.015

    def v_inlet(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Parabolic liquid inflow."""
        y = coords[:, 1]
        return np.column_stack((6.0 * u_in * y * (0.1 - y) / 0.01, np.zeros_like(y)))

    solutions: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    for mode in ("verbose", "optimized"):
        call_counter["n"] = 0
        mdb = MaterialDB()
        mat = mdb.add_coolprop_boiling_material(
            "Water",
            pres_field="p",
            default_enthalpy=h_in,
            default_pressure=101325.0,
            pressure_offset=101325.0,
            enthalpy_smoothing=1.5e4,
            mode=mode,  # type: ignore[arg-type]
        )
        wf = LowMachBoilingFlowForm(
            "v", "p", "h", domains=("domain",), stabilization=True, min_diffusivity=1e-2, mode=mode  # type: ignore[arg-type]
        )
        mdb.assign("domain", wf, mat.name)
        dm = DOFManager(geom, [Field("v", 2), Field("p", 1), Field("h", 1)])
        bcs = [
            DirichletBC("v", boundaries=("left",), value=v_inlet),
            DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
            DirichletBC("p", boundaries=("right",), value=0.0),
            DirichletBC("h", boundaries=("left",), value=h_in),
        ]
        sol = np.zeros(dm.n_dofs)
        dm.insert_field(sol, "v", v_inlet(geom.coords))
        sol[dm.field_slices["h"]] = h_in
        wall_bc = NeumannFluxForm(
            "h",
            domains=("bottom", "top"),
            flux=lambda c, t=0.0: 4.5e5 * np.sin(np.pi * c[..., 0] / 2.0) ** 2,
        )
        asm = Assembler(geom, dm, mdb, [wf, wall_bc])
        sol = NewtonRaphsonSolver(asm, rtol=1e-7, atol=1e-4, max_iter=35, line_search=True, verbose=False).solve(
            bcs=bcs, u0=sol
        )
        solutions[mode] = (call_counter["n"], dm.extract_field(sol, "h"), dm.extract_field(sol, "v"))

    n_verb, h_verb, v_verb = solutions["verbose"]
    n_opt, h_opt, v_opt = solutions["optimized"]
    assert n_opt < 0.25 * n_verb
    assert np.allclose(h_opt, h_verb, rtol=5e-3)
    assert np.allclose(v_opt[:, 0], v_verb[:, 0], rtol=2e-2, atol=1e-3)
