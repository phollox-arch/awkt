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

"""Tests for NonNewtonianNavierStokesForm and thermal radiation weak forms."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    Field,
    MarshakRadiationBCForm,
    MaterialDB,
    NewtonRaphsonSolver,
    NonNewtonianNavierStokesForm,
    P1RadiationForm,
    ThermalRadiationBCForm,
)
from awkt.weak_forms.radiation import STEFAN_BOLTZMANN
from tests.conftest import make_unit_square_mesh


def _assert_fd_jacobian(asm: Assembler, u: np.ndarray, rtol: float = 1e-5, atol: float = 1e-5) -> None:
    """Assert analytical Jacobian agrees with central finite differences."""
    J_ana, _ = asm.assemble_system(u=u)
    J_num = np.zeros_like(J_ana.toarray())
    eps = 1e-6
    for j in range(asm.dof_manager.n_dofs):
        du = np.zeros(asm.dof_manager.n_dofs)
        du[j] = eps
        J_num[:, j] = (asm.assemble_residual(u + du) - asm.assemble_residual(u - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana.toarray(), J_num, rtol=rtol, atol=atol)


def test_non_newtonian_jacobians_match_fd() -> None:
    """Verify Power-law, Carreau-Yasuda, and Bingham-Papanastasiou analytical Jacobians."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    rng = np.random.default_rng(19)
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    u = 0.5 + 0.3 * rng.standard_normal(dm.n_dofs)

    for model, kwargs in (
        ("power_law", dict(consistency=1.5, power_index=0.65)),
        ("carreau", dict(mu_0=2.0, mu_inf=0.05, relaxation_time=1.2, power_index=0.5)),
        ("bingham", dict(yield_stress=1.5, plastic_viscosity=0.2, papanastasiou_m=15.0)),
    ):
        mdb = MaterialDB()
        mdb.define_material("nn", rho=1.0)
        wf = NonNewtonianNavierStokesForm("v", "p", domains=("domain",), model=model, **kwargs)
        mdb.assign("domain", wf, "nn")
        asm = Assembler(geom, dm, mdb, [wf])
        _assert_fd_jacobian(asm, u, rtol=1e-5, atol=1e-5)


def test_power_law_poiseuille_channel_exact() -> None:
    """Verify shear-thinning power-law Poiseuille channel profile matches analytical curve."""
    L, H = 2.0, 0.2
    K_pl, n_pl = 0.5, 0.5
    dp_dx = -4.0  # -dp/dx = 4.0 Pa/m -> total drop 8 Pa
    geom = make_unit_square_mesh(30, 12, cell_type="quad9")
    geom.coords[:, 0] *= L
    geom.coords[:, 1] *= H

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0)
    wf = NonNewtonianNavierStokesForm(
        "v",
        "p",
        domains=("domain",),
        model="power_law",
        consistency=K_pl,
        power_index=n_pl,
        gdot_reg=1e-4,
        pspg_scale=0.1,
    )
    mdb.assign("domain", wf, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    # Analytical fully developed power-law Poiseuille velocity:
    # u(y) = (n/(n+1)) * ((-dp/dx)/K)^(1/n) * ((H/2)^((n+1)/n) - |y - H/2|^((n+1)/n))
    exp = (n_pl + 1.0) / n_pl
    pref = (n_pl / (n_pl + 1.0)) * ((-dp_dx) / K_pl) ** (1.0 / n_pl)

    def u_exact_fn(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Exact power-law Poiseuille velocity profile."""
        _ = time
        ux = pref * ((0.5 * H) ** exp - np.abs(coords[:, 1] - 0.5 * H) ** exp)
        return np.column_stack((ux, np.zeros_like(ux)))

    bcs = [
        DirichletBC("v", boundaries=("left",), value=u_exact_fn),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    u0 = np.zeros(dm.n_dofs)
    dm.insert_field(u0, "v", u_exact_fn(geom.coords))
    solver = NewtonRaphsonSolver(asm, rtol=1e-9, atol=1e-9, max_iter=30, line_search=True, verbose=False)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged

    v_sol = dm.extract_field(sol, "v")
    p_sol = dm.extract_field(sol, "p")
    mid_mask = geom.coords[:, 0] < 0.85 * L
    np.testing.assert_allclose(v_sol[mid_mask, 0], u_exact_fn(geom.coords[mid_mask])[:, 0], atol=5e-4, rtol=2e-2)
    p_in = float(p_sol[np.isclose(geom.coords[:, 0], 0.0)].mean())
    assert p_in == pytest.approx((-dp_dx) * L, rel=2e-2)


def test_thermal_radiation_bc_and_p1_coupling() -> None:
    """Verify Stefan-Boltzmann BC, P1RadiationForm, and MarshakRadiationBCForm Jacobians & physics."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("glass", k=1.5, kappa=2.0, sigma_s=0.5, refractive_index=1.0, emissivity=0.8)

    diff_wf = DiffusionForm("T", domains=("domain",))
    p1_wf = P1RadiationForm("G", "T", domains=("domain",))
    rad_bc = ThermalRadiationBCForm("T", domains=("right",), emissivity=0.9, t_inf=300.0)
    marshak_bc = MarshakRadiationBCForm("G", "T", domains=("left", "right", "bottom", "top"), emissivity=0.8)
    for wf in (diff_wf, p1_wf, rad_bc, marshak_bc):
        mdb.assign("domain" if not wf.is_boundary else "domain", wf, "glass")
    # Also assign boundary forms explicitly on their boundary tags
    mdb.assign(("right",), rad_bc, "glass")
    mdb.assign(("left", "right", "bottom", "top"), marshak_bc, "glass")

    dm = DOFManager(geom, [Field("T", 1), Field("G", 1)])
    asm = Assembler(geom, dm, mdb, [diff_wf, p1_wf, rad_bc, marshak_bc])

    rng = np.random.default_rng(7)
    u_test = np.zeros(dm.n_dofs)
    u_test[dm.field_slices["T"]] = 600.0 + 40.0 * rng.standard_normal(geom.n_nodes)
    u_test[dm.field_slices["G"]] = 3.0e4 + 1e3 * rng.standard_normal(geom.n_nodes)
    J_ana, _ = asm.assemble_system(u=u_test)
    J_num = np.zeros_like(J_ana.toarray())
    eps = 1e-3
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_num[:, j] = (asm.assemble_residual(u_test + du) - asm.assemble_residual(u_test - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana.toarray(), J_num, rtol=1e-6, atol=1e-5)

    # Solve slab heated at left (T = 900 K) radiating on right to T_inf = 300 K
    bcs = [DirichletBC("T", boundaries=("left",), value=900.0)]
    u0 = np.zeros(dm.n_dofs)
    u0[dm.field_slices["T"]] = 600.0
    u0[dm.field_slices["G"]] = 4.0 * STEFAN_BOLTZMANN * 600.0 ** 4
    solver = NewtonRaphsonSolver(asm, rtol=1e-9, atol=1e-7, max_iter=25, line_search=True, verbose=False)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged
    T_sol = dm.extract_field(sol, "T")
    G_sol = dm.extract_field(sol, "G")
    assert 300.0 < T_sol.min() <= T_sol.max() <= 900.0 + 1e-6
    assert G_sol.min() > 0.0
