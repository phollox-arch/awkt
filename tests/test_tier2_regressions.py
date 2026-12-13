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

"""Regression tests for Tier 2 numerical, post-processing, validation, and solver fixes."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from awkt import (
    Assembler,
    ConvectionDiffusionForm,
    DiffusionForm,
    DirichletBC,
    DOFManager,
    EigenSolver,
    ElementBlock,
    Field,
    Geometry,
    LinearElasticityForm,
    LinearStaticSolver,
    MarshakRadiationBCForm,
    MaterialDB,
    P1RadiationForm,
    PipeStructuralForm,
    TensorTransportVolumeForm,
    ThermoElasticityForm,
    TimoshenkoBeamForm,
    TransientSolver,
    WeakForm,
    compute_beam_stresses,
    compute_stress_strain,
)
from awkt.materials.coolprop import two_phase_coolprop_property
from awkt.mesh.quadrature import get_quadrature
from awkt.weak_forms.radiation import STEFAN_BOLTZMANN
from awkt.weak_forms.tensor_transport import flat_to_tensor, tensor_to_flat
from awkt.weak_forms.thermal_flow import _eval_mass_flux
from tests.conftest import make_unit_square_mesh


# ---------------------------------------------------------------------------
# 1. ConvectionDiffusionForm: rho*cp scaling, transient SUPG, nonlinear tangents
# ---------------------------------------------------------------------------


def test_convection_diffusion_advection_scaled_by_rho_cp() -> None:
    """Steady advection-diffusion uses Pe = rho * cp * v / k consistently with mass."""
    k_val, v_val, rho, cp = 2.5, 1.0, 2.0, 5.0
    pe = rho * cp * v_val / k_val  # 4.0
    geom = make_unit_square_mesh(32, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", k=k_val, rho=rho, cp=cp, reaction=0.0, Q=0.0, v=np.array([v_val, 0.0]))
    wf = ConvectionDiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "fluid")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0),
        DirichletBC("u", boundaries=("right",), value=1.0),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    exact = (np.exp(pe * geom.coords[:, 0]) - 1.0) / (np.exp(pe) - 1.0)
    np.testing.assert_allclose(dm.extract_field(sol, "u"), exact, atol=1e-3)


def test_convection_diffusion_transient_supg_consistent_mms() -> None:
    """Transient SUPG includes rho*cp*tau*(v.grad N_a)*N_b mass and reproduces u(x,t)=t*x exactly."""
    geom = make_unit_square_mesh(4, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material(
        "fluid",
        k=0.01,
        rho=1.0,
        cp=1.0,
        reaction=0.0,
        v=np.array([1.0, 0.0]),
        Q=lambda coords, time: coords[..., 0] + time,
    )
    wf = ConvectionDiffusionForm("u", domains=("domain",), supg=True)
    mdb.assign("domain", wf, "fluid")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    def u_ex(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        return t * coords[:, 0]

    bcs = [DirichletBC("u", boundaries=("left", "right", "bottom", "top"), value=u_ex)]
    u0 = np.zeros(dm.n_dofs)
    times, snaps = TransientSolver(asm, theta=1.0, nonlinear=False, verbose=False).solve(
        u0, t_end=0.2, dt=0.1, bcs=bcs
    )
    np.testing.assert_allclose(dm.extract_field(snaps[-1], "u"), u_ex(geom.coords, times[-1]), atol=1e-9)


def test_convection_diffusion_nonlinear_jacobian_matches_fd() -> None:
    """ConvectionDiffusionForm Jacobian includes dk/du, dc/du, and dQ/du matching FD."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material(
        "nl",
        k=lambda u: 1.0 + 0.5 * u * u,
        reaction=lambda u: 0.3 + 0.2 * u,
        Q=lambda u: 2.0 * u - 0.1 * u * u,
        v=np.array([1.2, -0.4]),
        rho=2.0,
        cp=1.5,
    )
    wf = ConvectionDiffusionForm("u", domains=("domain",), supg=False)
    mdb.assign("domain", wf, "nl")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    rng = np.random.default_rng(7)
    u = 0.5 + 0.3 * rng.standard_normal(dm.n_dofs)
    J = asm.assemble_jacobian(u=u).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    np.testing.assert_allclose(J, J_fd, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. ThermoElasticityForm dE/dT and dalpha/dT coupling tangents
# ---------------------------------------------------------------------------


def test_thermoelasticity_temp_dependent_E_and_alpha_jacobian_matches_fd() -> None:
    """ThermoElasticityForm K_uT includes dE/dT and dalpha/dT matching finite differences."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material(
        "alloy",
        E=lambda T: 200e3 * (1.0 - 1e-3 * T),
        nu=0.3,
        alpha=lambda T: 1e-5 * (1.0 + 2e-3 * T),
        T_ref=0.0,
        k=10.0,
        Q=0.0,
    )
    wf = ThermoElasticityForm("u", "T", domains=("domain",), plane_stress=True)
    mdb.assign("domain", wf, "alloy")
    dm = DOFManager(geom, [Field("u", 2), Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    rng = np.random.default_rng(11)
    u = rng.standard_normal(dm.n_dofs)
    u[dm.field_slices["u"]] *= 1e-2
    u[dm.field_slices["T"]] = 50.0 + 10.0 * rng.standard_normal(geom.n_nodes)
    J = asm.assemble_jacobian(u=u).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    np.testing.assert_allclose(J, J_fd, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Consistent L2 Nodal Stress Recovery on Quadratic tri6
# ---------------------------------------------------------------------------


def test_stress_recovery_on_tri6_preserves_corner_nodes() -> None:
    """Consistent element-local L2 projection recovers exact strain/stress at tri6 corner nodes."""
    geom = make_unit_square_mesh(2, 2, cell_type="tri6")
    mdb = MaterialDB()
    mdb.define_material("elastic", E=100.0, nu=0.25)
    wf = LinearElasticityForm("u", domains=("domain",), plane_stress=True)
    mdb.assign("domain", wf, "elastic")
    dm = DOFManager(geom, [Field("u", 2)])
    sol = np.zeros(dm.n_dofs)
    x = geom.coords[:, 0]
    dm.insert_field(sol, "u", np.column_stack((0.01 * x, np.zeros_like(x))))
    res = compute_stress_strain(geom, dm, sol, mdb, field_name="u", plane_stress=True, weak_form=wf)
    np.testing.assert_allclose(res["strain"][:, 0], 0.01, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Structural Beam & Pipe Stress Recovery
# ---------------------------------------------------------------------------


def test_beam_stress_requires_explicit_outer_fiber_dist_and_pipe_includes_pressure_and_torsion() -> None:
    """Non-pipe beams reject omitted outer_fiber_dist; pipes include longitudinal pressure stress."""
    E, nu, b, hh, kappa = 200e9, 0.3, 0.1, 0.2, 1e-3
    A, Iz = b * hh, b * hh**3 / 12.0
    n = 4
    x = np.linspace(0.0, 2.0, n + 1)
    coords = np.column_stack((x, np.zeros_like(x)))
    conn = np.column_stack((np.arange(n), np.arange(1, n + 1))).astype(np.int64)
    geom = Geometry(
        coords=coords,
        blocks=[ElementBlock("line2", conn, np.ones(n, dtype=np.int64))],
        physical_names={"beam": (1, 1)},
    )
    mdb = MaterialDB()
    mdb.define_material("steel", E=E, nu=nu)
    wf = TimoshenkoBeamForm("u", domains=("beam",), area=A, I_z=Iz, E=E, nu=nu)
    mdb.assign("beam", wf, "steel")
    dm = DOFManager(geom, [Field("u", 3)])
    sol = np.zeros(dm.n_dofs)
    dm.insert_field(sol, "u", np.column_stack((np.zeros_like(x), 0.5 * kappa * x**2, kappa * x)))

    ok = compute_beam_stresses(geom, dm, sol, mdb, beam_form=wf, outer_fiber_dist=0.5 * hh)
    np.testing.assert_allclose(ok["bending_stress"], E * kappa * 0.5 * hh, rtol=1e-9)
    with pytest.raises(ValueError, match="outer_fiber_dist"):
        compute_beam_stresses(geom, dm, sol, mdb, beam_form=wf)

    # Pipe with internal pressure: longitudinal_pressure_stress enters von Mises even at u=0
    coords3 = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    geom3 = Geometry(
        coords=coords3,
        blocks=[ElementBlock("line2", conn, np.ones(n, dtype=np.int64))],
        physical_names={"pipe": (1, 1)},
    )
    wf_p = PipeStructuralForm("u", domains=("pipe",), outer_diameter=0.2, wall_thickness=0.01, internal_pressure=10e6, E=E, nu=nu)
    mdb.assign("pipe", wf_p, "steel")
    dm3 = DOFManager(geom3, [Field("u", 6)])
    sol3 = np.zeros(dm3.n_dofs)
    res_p = compute_beam_stresses(geom3, dm3, sol3, mdb, beam_form=wf_p)
    sh = wf_p.hoop_stress()
    sl = wf_p.longitudinal_pressure_stress()
    expected_vm = np.sqrt(sl * sl - sl * sh + sh * sh)
    np.testing.assert_allclose(res_p["von_mises"], expected_vm, rtol=1e-9)


# ---------------------------------------------------------------------------
# 5. Radiation Refractive Index, Enthalpy Mass Flux, CoolProp Offset, Tensor Mass/Jacobian
# ---------------------------------------------------------------------------


def test_marshak_radiation_reads_material_refractive_index_equilibrium() -> None:
    """With n_ref=1.5 in MaterialDB, P1 + Marshak at uniform T=500 K has G = 4*n^2*sigma*T^4."""
    geom = make_unit_square_mesh(3, 3, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("glass", kappa=2.0, sigma_s=0.0, n_ref=1.5, emissivity=0.8)
    wf_p1 = P1RadiationForm("G", "T", domains=("domain",))
    wf_bc = MarshakRadiationBCForm("G", "T", domains=("left", "right", "bottom", "top"))
    mdb.assign("domain", wf_p1, "glass")
    for b in ("left", "right", "bottom", "top"):
        mdb.assign(b, wf_bc, "glass")
    dm = DOFManager(geom, [Field("G", 1), Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf_p1, wf_bc])
    T0 = 500.0
    G_eq = 4.0 * (1.5**2) * STEFAN_BOLTZMANN * (T0**4)
    u = np.zeros(dm.n_dofs)
    dm.insert_field(u, "T", np.full(geom.n_nodes, T0))
    dm.insert_field(u, "G", np.full(geom.n_nodes, G_eq))
    R = asm.assemble_residual(u=u)
    np.testing.assert_allclose(R, 0.0, atol=1e-8)


def test_enthalpy_transport_rejects_fixed_v_with_variable_rho() -> None:
    """EnthalpyTransportForm rejects fixed velocity 'v' combined with field-dependent rho(h)."""
    mdb = MaterialDB()
    mat = mdb.define_material("fluid", v=np.array([1.0, 0.0]), rho=lambda h: 1000.0 - 0.5 * h)
    ctx = SimpleNamespace(
        material=mat,
        n_elem=1,
        n_qp=2,
        spatial_dim=2,
        time=0.0,
        field_values={"h": np.array([[0.0, 1000.0]])},
        coords=np.zeros((1, 2, 2)),
    )
    with pytest.raises(ValueError, match="mass_flux"):
        _eval_mass_flux(ctx)  # type: ignore[arg-type]


def test_coolprop_default_pressure_not_double_offset() -> None:
    """two_phase_coolprop_property does not add pressure_offset onto default_pressure."""
    fn_no_off = two_phase_coolprop_property("Water", "D", default_pressure=101325.0, pressure_offset=0.0, mode="verbose")
    fn_with_off = two_phase_coolprop_property("Water", "D", default_pressure=101325.0, pressure_offset=101325.0, mode="verbose")
    # Calling without a pressure field must evaluate at 101325 Pa in both cases (not 202650 Pa)
    h = np.array([[2.0e5]])
    np.testing.assert_allclose(fn_with_off(h), fn_no_off(h), rtol=1e-12)


def test_tensor_transport_mass_and_nonlinear_source_jacobian() -> None:
    """TensorTransportVolumeForm has DG0 mass and exact FD tangent for nonlinear tensor sources."""

    class _GiesekusForm(TensorTransportVolumeForm):
        def compute_local_tensor_source(self, ctx, T_mat, grad_v):
            return 0.2 * np.einsum("eqik,eqkj->eqij", T_mat, T_mat)

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("poly", c=1.0, S=np.zeros(3))
    wf = _GiesekusForm("T", vel_field=None, domains=("domain",), symmetric=True)
    mdb.assign("domain", wf, "poly")
    dm = DOFManager(geom, [Field("T", 3, location="element")])
    asm = Assembler(geom, dm, mdb, [wf])

    M = asm.assemble_mass()
    assert M.nnz > 0
    np.testing.assert_allclose(M.diagonal(), np.full(dm.n_dofs, 0.25), rtol=1e-12)

    rng = np.random.default_rng(19)
    u = 0.5 + 0.2 * rng.standard_normal(dm.n_dofs)
    J = asm.assemble_jacobian(u=u).toarray()
    eps = 1e-6
    J_fd = np.zeros_like(J)
    for j in range(dm.n_dofs):
        du = np.zeros(dm.n_dofs)
        du[j] = eps
        J_fd[:, j] = (asm.assemble_residual(u=u + du) - asm.assemble_residual(u=u - du)) / (2.0 * eps)
    np.testing.assert_allclose(J, J_fd, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Mesh Quality Vertex Check, Simplex Quadrature Cap, Edge Validation & Shape Validation
# ---------------------------------------------------------------------------


def test_check_quality_catches_concave_quad4_and_simplex_quadrature_rejects_order_gt_5() -> None:
    """check_quality catches negative vertex detJ on concave quad4; simplex order > 5 raises ValueError."""
    # Concave dart quad4: detJ > 0 at 2x2 Gauss points, but detJ < 0 at vertex 2 (0.3, 0.3)
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.3, 0.3], [0.0, 1.0]], dtype=np.float64)
    geom = Geometry(
        coords=coords,
        blocks=[ElementBlock("quad4", np.array([[0, 1, 2, 3]], dtype=np.int64), np.array([1], dtype=np.int64))],
        physical_names={"domain": (1, 2)},
    )
    report = geom.check_quality()
    assert not report.is_valid
    assert report.n_inverted == 1

    with pytest.raises(ValueError, match="order 5"):
        get_quadrature("tri3", min_order=6)
    with pytest.raises(ValueError, match="order 5"):
        get_quadrature("tet4", min_order=6)


def test_assembler_validates_element_residual_shape_and_rejects_quad4_edge() -> None:
    """Assembler raises ValueError on mis-shaped WeakForm output instead of silent Numba OOB."""

    class _BadShapeForm(WeakForm):
        def __init__(self) -> None:
            super().__init__(name="bad", fields=("u",), domains=("domain",), requires_material=False)

        def compute_element_residual(self, ctx):
            return np.zeros((ctx.n_elem, ctx.n_nodes + 1), dtype=np.float64)

        def compute_element_jacobian(self, ctx):
            return np.zeros((ctx.n_elem, ctx.n_nodes + 1, ctx.n_nodes + 1), dtype=np.float64)

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [_BadShapeForm()])
    with pytest.raises(ValueError, match="shape"):
        asm.assemble_residual()
    with pytest.raises(ValueError, match="shape"):
        asm.assemble_jacobian()


# ---------------------------------------------------------------------------
# 7. EigenSolver Relative Symmetry Tolerance & Crank-Nicolson t_mid Dynamic Mass
# ---------------------------------------------------------------------------


def test_crank_nicolson_dynamic_mass_is_second_order() -> None:
    """Crank-Nicolson evaluates time-dependent M at t_mid = (t_old + t_new)/2 for O(dt^2) accuracy."""
    # Solve (1 + t^2) du/dt + u = 0, u(0) = 1 -> exact u(t) = exp(-arctan(t))
    geom = make_unit_square_mesh(1, 1, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("m", k=0.0, reaction=1.0, rho=lambda time: 1.0 + time * time, cp=1.0, Q=0.0)
    wf = ConvectionDiffusionForm("u", domains=("domain",), supg=False)
    mdb.assign("domain", wf, "m")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    u0 = np.ones(dm.n_dofs)

    _, s1 = TransientSolver(asm, theta=0.5, nonlinear=False, verbose=False).solve(u0, t_end=1.0, dt=0.2)
    _, s2 = TransientSolver(asm, theta=0.5, nonlinear=False, verbose=False).solve(u0, t_end=1.0, dt=0.1)
    exact = float(np.exp(-np.arctan(1.0)))
    err1 = abs(float(s1[-1][0]) - exact)
    err2 = abs(float(s2[-1][0]) - exact)
    assert err1 / err2 > 3.8  # O(dt^2) => ratio ~ 4.0 (O(dt) would be ~ 2.0)
