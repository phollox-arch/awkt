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

"""Tests for electrostatics, Joule heating, 2D/3D magnetostatics, waveguides, and 3D RF microwaves."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    EigenSolver,
    ElectrostaticsForm,
    Field,
    JouleHeatingForm,
    LinearStaticSolver,
    Magnetostatics2DForm,
    Magnetostatics3DForm,
    MaterialDB,
    MicrowaveFrequencyForm,
    MicrowavePortBCForm,
    NewtonRaphsonSolver,
    Waveguide2DForm,
    compute_magnetic_field_2d,
    compute_microwave_heating,
)
from awkt.weak_forms.em import C0, MU0
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def test_joule_heating_analytical_and_nonlinear_jacobian() -> None:
    """Verify coupled JouleHeatingForm FD Jacobian and analytical 1D parabolic temperature rise."""
    geom = make_unit_square_mesh(8, 2, cell_type="quad9")
    L, V0, T0, k_th, sig_0 = 1.0, 5.0, 300.0, 10.0, 100.0

    # First check nonlinear temperature-dependent sigma_e(T) FD Jacobian
    mdb_nl = MaterialDB()
    mdb_nl.define_material("copper", k=k_th, sigma_e=lambda fields, t=0.0: sig_0 / (1.0 + 1e-3 * (fields["T"] - T0)))
    dm = DOFManager(geom, [Field("V", 1), Field("T", 1)])
    diff_wf = DiffusionForm("T", domains=("domain",))
    jh_wf = JouleHeatingForm("V", "T", domains=("domain",))
    mdb_nl.assign("domain", diff_wf, "copper")
    mdb_nl.assign("domain", jh_wf, "copper")
    asm_nl = Assembler(geom, dm, mdb_nl, [diff_wf, jh_wf])

    rng = np.random.default_rng(31)
    u_t = np.zeros(dm.n_dofs)
    u_t[dm.field_slices["V"]] = V0 * geom.coords[:, 0] + 0.1 * rng.standard_normal(geom.n_nodes)
    u_t[dm.field_slices["T"]] = T0 + 10.0 * rng.standard_normal(geom.n_nodes)
    J_ana, _ = asm_nl.assemble_system(u=u_t)
    J_num = np.zeros_like(J_ana.toarray())
    eps = 1e-5
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_num[:, j] = (asm_nl.assemble_residual(u_t + du) - asm_nl.assemble_residual(u_t - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana.toarray(), J_num, rtol=1e-5, atol=1e-4)

    # Constant sigma exact analytical profile: T(x) = T0 + sig_0 * (V0/L)^2 / (2*k_th) * x * (L - x)
    mdb_lin = MaterialDB()
    mdb_lin.define_material("copper", k=k_th, sigma_e=sig_0)
    mdb_lin.assign("domain", diff_wf, "copper")
    mdb_lin.assign("domain", jh_wf, "copper")
    asm_lin = Assembler(geom, dm, mdb_lin, [diff_wf, jh_wf])
    bcs = [
        DirichletBC("V", boundaries=("left",), value=0.0),
        DirichletBC("V", boundaries=("right",), value=V0),
        DirichletBC("T", boundaries=("left", "right"), value=T0),
    ]
    solver = NewtonRaphsonSolver(asm_lin, rtol=1e-10, atol=1e-10, max_iter=10, verbose=False)
    sol = solver.solve(bcs=bcs)
    T_sol = dm.extract_field(sol, "T")
    x = geom.coords[:, 0]
    T_exact = T0 + (sig_0 * (V0 / L) ** 2 / (2.0 * k_th)) * x * (L - x)
    np.testing.assert_allclose(T_sol, T_exact, rtol=1e-6, atol=1e-6)


def test_magnetostatics_2d_exact_field_and_nonlinear_bh() -> None:
    """Verify Magnetostatics2DForm permanent magnet / current density and nonlinear B-H Jacobian."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("air", mu_r=1.0, J_z=2.0 / MU0)

    wf = Magnetostatics2DForm("Az", domains=("domain",), mu_r=1.0)
    mdb.assign("domain", wf, "air")
    dm = DOFManager(geom, [Field("Az", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    # Exact parabolic Az = -x*(1 - x) gives -laplacian(Az) = 2 -> J_z = 2/mu_0
    bcs = [DirichletBC("Az", boundaries=("left", "right"), value=0.0)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    Az = dm.extract_field(sol, "Az")
    x = geom.coords[:, 0]
    np.testing.assert_allclose(Az, x * (1.0 - x), atol=1e-8)
    b_data = compute_magnetic_field_2d(geom, dm, sol, field_name="Az")
    # B = (dAz/dy, -dAz/dx) = (0, 2x - 1)
    np.testing.assert_allclose(b_data["B"][:, 1], 2.0 * x - 1.0, atol=0.1)

    # Nonlinear B-H saturation curve FD Jacobian verification
    def steel_bh(B_mag: np.ndarray, _ctx):
        """Smooth saturating reluctivity nu(B) = nu_0 * (1 + alpha * B^2)."""
        alpha = 0.25
        nu = (1.0 / (500.0 * MU0)) * (1.0 + alpha * B_mag * B_mag)
        dnu_dB = (1.0 / (500.0 * MU0)) * (2.0 * alpha * B_mag)
        return nu, dnu_dB

    wf_nl = Magnetostatics2DForm("Az", domains=("domain",), reluctivity_fn=steel_bh)
    mdb.assign("domain", wf_nl, "air")
    asm_nl = Assembler(geom, dm, mdb, [wf_nl])
    u_t = np.sin(np.pi * geom.coords[:, 0]) * np.cos(np.pi * geom.coords[:, 1])
    J_ana, _ = asm_nl.assemble_system(u=u_t)
    J_num = np.zeros_like(J_ana.toarray())
    eps = 1e-6
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_num[:, j] = (asm_nl.assemble_residual(u_t + du) - asm_nl.assemble_residual(u_t - du)) / (2.0 * eps)
    np.testing.assert_allclose(J_ana.toarray(), J_num, rtol=1e-6, atol=1e-2)


def test_magnetostatics_3d_hcurl_whitney_edges() -> None:
    """Verify 3D H(curl) tet4 Whitney edge DOFs reproduce exact constant curl B = curl A."""
    geom = make_unit_cube_mesh(2, 2, 2, cell_type="tet4")
    mdb = MaterialDB()
    mdb.define_material("vac", mu_r=1.0)
    wf = Magnetostatics3DForm("A", domains=("domain",), mu_r=1.0, gauge_regularization=1e-7)
    mdb.assign("domain", wf, "vac")

    dm = DOFManager(geom, [Field.edge("A")])
    asm = Assembler(geom, dm, mdb, [wf])

    # Target vector potential A = (-0.5 * B0 * y, 0.5 * B0 * x, 0) -> curl A = (0, 0, B0)
    B0 = 2.5

    def A_target(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Exact Coulomb-gauge linear vector potential for uniform B0 z-field."""
        _ = time
        return np.column_stack((-0.5 * B0 * coords[:, 1], 0.5 * B0 * coords[:, 0], np.zeros_like(coords[:, 0])))

    bcs = [
        DirichletBC("A", boundaries=("x0", "x1", "y0", "y1", "z0", "z1"), value=A_target),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    # Check element-level curl A at quadrature points equals (0, 0, B0)
    batch = asm._batches[0]
    ctx = asm._build_context(batch, u=sol, time=0.0)
    curl_A = ctx.field_gradients["A"]
    np.testing.assert_allclose(curl_A[..., 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(curl_A[..., 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(curl_A[..., 2], B0, atol=1e-6)


def test_waveguide_2d_cutoff_eigenmodes() -> None:
    """Verify Waveguide2DForm + EigenSolver reproduces TM11 rectangular cutoff k_c^2."""
    a, b = 1.0, 0.5
    geom = make_unit_square_mesh(12, 8, cell_type="quad9")
    geom.coords[:, 0] *= a
    geom.coords[:, 1] *= b
    mdb = MaterialDB()
    mdb.define_material("vac", mu_r=1.0, eps_r=1.0)
    wf = Waveguide2DForm("Ez", domains=("domain",), frequency=0.0)
    mdb.assign("domain", wf, "vac")
    dm = DOFManager(geom, [Field("Ez", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    evals, _ = EigenSolver(asm).solve(
        n_modes=3,
        bcs=[DirichletBC("Ez", boundaries=("left", "right", "bottom", "top"), value=0.0)],
    )
    kc_sq_exact = (np.pi / a) ** 2 + (np.pi / b) ** 2
    assert evals[0] == pytest.approx(kc_sq_exact, rel=1e-3)


def test_microwave_3d_hcurl_port_and_dielectric_heating() -> None:
    """Verify 3D MicrowaveFrequencyForm + MicrowavePortBCForm + dielectric heating Q_mw."""
    geom = make_unit_cube_mesh(1, 1, 6, cell_type="tet4")
    geom.coords[:, 0] *= 0.02
    geom.coords[:, 1] *= 0.02
    geom.coords[:, 2] *= 0.12

    freq = 2.45e9
    k0 = 2.0 * np.pi * freq / C0

    mdb = MaterialDB()
    mdb.define_material("lossy_load", mu_r=1.0, eps_r=2.5, eps_imag=0.4, sigma_e=0.02)

    rf_wf = MicrowaveFrequencyForm("E_re", "E_im", domains=("domain",), frequency=freq)
    # Excite TEM-like tangential field at z=0 port, absorb outgoing wave at z=0.12
    port_in = MicrowavePortBCForm(
        "E_re", "E_im", domains=("z0",), k_port=k0, e_inc_real=[100.0, 0.0, 0.0], e_inc_imag=[0.0, 0.0, 0.0]
    )
    port_out = MicrowavePortBCForm("E_re", "E_im", domains=("z1",), k_port=k0)
    mdb.assign("domain", rf_wf, "lossy_load")

    dm = DOFManager(geom, [Field.edge("E_re"), Field.edge("E_im")])
    asm = Assembler(geom, dm, mdb, [rf_wf, port_in, port_out])

    # Top/bottom PEC walls (y0, y1): E_tan = 0 -> Ex = 0, Ez = 0; x0/x1 PMC natural BC
    bcs = [
        DirichletBC("E_re", boundaries=("y0", "y1"), value=0.0),
        DirichletBC("E_im", boundaries=("y0", "y1"), value=0.0),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    heat = compute_microwave_heating(
        geom, dm, sol, frequency=freq, material_db=mdb, domains=("domain",)
    )
    assert heat["E_magnitude"].max() > 10.0
    assert heat["Q_microwave"].min() >= 0.0
    assert heat["Q_microwave"].max() > 0.0
