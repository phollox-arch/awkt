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

"""Tests for stress recovery, NeoHookeanForm, Timoshenko beams, pipes, and Mindlin shells."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    LinearElasticityForm,
    LinearStaticSolver,
    MaterialDB,
    MindlinShellForm,
    NeoHookeanForm,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    PipeStructuralForm,
    TimoshenkoBeamForm,
    compute_beam_stresses,
    compute_shell_stress,
    compute_stress_strain,
)
from examples.dome_crane_lift_shell import build_hemisphere_dome_mesh
from examples.pipe_thermal_expansion_loop import build_polyline_pipe_mesh
from examples.planar_truss_beam import build_planar_pratt_truss
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _make_beam_line_mesh(length: float = 2.0, n_elem: int = 16, dim: int = 2, angle: float = 0.0) -> Geometry:
    """Build a 1D ``line2`` beam mesh embedded in 2D or 3D rotated by ``angle`` in x-y."""
    s = np.linspace(0.0, length, n_elem + 1)
    coords = np.zeros((n_elem + 1, dim), dtype=np.float64)
    coords[:, 0] = s * np.cos(angle)
    coords[:, 1] = s * np.sin(angle)
    conn = np.column_stack((np.arange(n_elem), np.arange(1, n_elem + 1))).astype(np.int64)
    tags = np.ones(n_elem, dtype=np.int64)
    pts = np.array([[0], [n_elem]], dtype=np.int64)
    ptags = np.array([10, 11], dtype=np.int64)
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("line2", conn, tags),
            ElementBlock("point", pts, ptags),
        ],
        physical_names={"beam": (1, 1), "root": (10, 0), "tip": (11, 0)},
    )


def _make_3d_shell_plate(lx: float = 2.0, ly: float = 0.5, nx: int = 8, ny: int = 2) -> Geometry:
    """Build a 2D ``quad4`` plate shell embedded in 3D (z = 0)."""
    sq = make_unit_square_mesh(nx, ny, cell_type="quad4")
    coords3 = np.column_stack((sq.coords[:, 0] * lx, sq.coords[:, 1] * ly, np.zeros(sq.n_nodes)))
    return Geometry(
        coords=coords3,
        blocks=sq.blocks,
        physical_names={
            "shell": (1, 2),
            "left": (10, 1),
            "right": (11, 1),
            "bottom": (12, 1),
            "top": (13, 1),
        },
    )


def test_stress_strain_recovery_2d_and_3d() -> None:
    """Verify compute_stress_strain recovers exact uniaxial Cauchy stress and von Mises stress."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    E, nu, sigma_0 = 200e9, 0.3, 1.0e8
    mdb = MaterialDB()
    mdb.define_material("steel", E=E, nu=nu)
    wf = LinearElasticityForm("u", domains=("domain",), plane_stress=True)
    mdb.assign("domain", wf, "steel")
    bc_t = NeumannFluxForm("u", domains=("right",), flux=[sigma_0, 0.0], n_components=2)
    dm = DOFManager(geom, [Field("u", 2)])
    asm = Assembler(geom, dm, mdb, [wf, bc_t])
    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("u", boundaries=("bottom",), value=0.0, components=(1,)),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    fields = compute_stress_strain(geom, dm, sol, mdb, field_name="u", plane_stress=True)
    np.testing.assert_allclose(fields["stress"][:, 0], sigma_0, rtol=1e-6)
    np.testing.assert_allclose(fields["stress"][:, 1], 0.0, atol=1e-2)
    np.testing.assert_allclose(fields["von_mises"], sigma_0, rtol=1e-6)
    np.testing.assert_allclose(fields["principal_stresses"][:, 0], sigma_0, rtol=1e-6)


def test_neohookean_jacobian_and_finite_stretch() -> None:
    """Verify NeoHookeanForm exact consistent tangent in 2D/3D and large uniaxial extension."""
    rng = np.random.default_rng(5)
    for geom, d in ((make_unit_square_mesh(2, 2, "quad4"), 2), (make_unit_cube_mesh(2, 2, 2, "hex8"), 3)):
        mdb = MaterialDB()
        mdb.define_material("rubber", E=1.0e6, nu=0.35)
        wf = NeoHookeanForm("u", domains=("domain",))
        mdb.assign("domain", wf, "rubber")
        dm = DOFManager(geom, [Field("u", d)])
        asm = Assembler(geom, dm, mdb, [wf])
        u = 0.05 * rng.standard_normal(dm.n_dofs)
        J_ana, _ = asm.assemble_system(u=u)
        J_num = np.zeros_like(J_ana.toarray())
        eps = 1e-6
        for j in range(dm.n_dofs):
            du = np.zeros(dm.n_dofs)
            du[j] = eps
            J_num[:, j] = (asm.assemble_residual(u + du) - asm.assemble_residual(u - du)) / (2.0 * eps)
        np.testing.assert_allclose(J_ana.toarray(), J_num, rtol=1e-6, atol=1e-3)

    # Finite 30% uniaxial extension in 2D plane strain
    geom2 = make_unit_square_mesh(4, 2, "quad4")
    mdb2 = MaterialDB()
    mdb2.define_material("rubber", E=1.0e6, nu=0.3)
    wf2 = NeoHookeanForm("u", domains=("domain",))
    mdb2.assign("domain", wf2, "rubber")
    dm2 = DOFManager(geom2, [Field("u", 2)])
    asm2 = Assembler(geom2, dm2, mdb2, [wf2])
    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("u", boundaries=("bottom",), value=0.0, components=(1,)),
        DirichletBC("u", boundaries=("right",), value=0.3, components=(0,)),
    ]
    solver = NewtonRaphsonSolver(asm2, rtol=1e-10, atol=1e-8, max_iter=15, verbose=False)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    u_nodal = dm2.extract_field(sol, "u")
    # Lateral Poisson contraction must be strictly negative (1 + eps_y < 1)
    assert u_nodal[:, 1].min() < -0.05


def test_timoshenko_beam_2d_inclined_and_3d_cantilever() -> None:
    """Verify TimoshenkoBeamForm matches analytical cantilever deflection (free of shear locking)."""
    L, E, nu, A, Iz, kap = 2.0, 2.1e11, 0.3, 4e-3, 1.333e-6, 5.0 / 6.0
    G = E / (2.0 * (1.0 + nu))
    q_mag = -1000.0  # N/m transverse load

    # 2D cantilever inclined by 30 deg
    angle = np.pi / 6.0
    geom2 = _make_beam_line_mesh(length=L, n_elem=20, dim=2, angle=angle)
    n_perp = np.array([-np.sin(angle), np.cos(angle)])
    mdb2 = MaterialDB()
    mdb2.define_material("steel", E=E, nu=nu, distributed_load=q_mag * n_perp)
    wf2 = TimoshenkoBeamForm("u", domains=("beam",), area=A, I_z=Iz, kappa_s=kap, E=E, nu=nu)
    mdb2.assign("beam", wf2, "steel")
    dm2 = DOFManager(geom2, [Field("u", 3)])
    asm2 = Assembler(geom2, dm2, mdb2, [wf2])
    sol2 = LinearStaticSolver(asm2).solve(bcs=[DirichletBC("u", boundaries=("root",), value=0.0)])
    u2 = dm2.extract_field(sol2, "u")
    tip_perp = float(np.dot(u2[-1, :2], n_perp))
    w_exact = q_mag * L ** 4 / (8.0 * E * Iz) + q_mag * L ** 2 / (2.0 * kap * G * A)
    assert tip_perp == pytest.approx(w_exact, rel=2e-3)

    # 3D space beam cantilever along x loaded in -z
    geom3 = _make_beam_line_mesh(length=L, n_elem=20, dim=3, angle=0.0)
    mdb3 = MaterialDB()
    mdb3.define_material("steel3", E=E, nu=nu, distributed_load=[0.0, 0.0, q_mag])
    wf3 = TimoshenkoBeamForm("u", domains=("beam",), area=A, I_z=Iz, I_y=Iz, J=2.0 * Iz, kappa_s=kap, E=E, nu=nu)
    mdb3.assign("beam", wf3, "steel3")
    dm3 = DOFManager(geom3, [Field("u", 6)])
    asm3 = Assembler(geom3, dm3, mdb3, [wf3])
    sol3 = LinearStaticSolver(asm3).solve(bcs=[DirichletBC("u", boundaries=("root",), value=0.0)])
    u3 = dm3.extract_field(sol3, "u")
    assert u3[-1, 2] == pytest.approx(w_exact, rel=2e-3)


def test_pipe_structural_cantilever_and_hoop_stress() -> None:
    """Verify PipeStructuralForm bending deflection and Lame hoop stress."""
    L, D_out, wall_t, p_int = 3.0, 0.12, 0.008, 4.0e6
    E, nu, q_z = 2.0e11, 0.3, -500.0
    geom = _make_beam_line_mesh(length=L, n_elem=24, dim=3)
    mdb = MaterialDB()
    mdb.define_material("pipe_steel", E=E, nu=nu, distributed_load=[0.0, 0.0, q_z])
    pipe_wf = PipeStructuralForm(
        "u",
        domains=("beam",),
        outer_diameter=D_out,
        wall_thickness=wall_t,
        internal_pressure=p_int,
        E=E,
        nu=nu,
    )
    mdb.assign("beam", pipe_wf, "pipe_steel")
    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [pipe_wf])
    sol = LinearStaticSolver(asm).solve(bcs=[DirichletBC("u", boundaries=("root",), value=0.0)])
    u = dm.extract_field(sol, "u")
    G = E / (2.0 * (1.0 + nu))
    w_exact = q_z * L ** 4 / (8.0 * E * pipe_wf.I_z) + q_z * L ** 2 / (2.0 * pipe_wf.kappa_s * G * pipe_wf.area)
    assert u[-1, 2] == pytest.approx(w_exact, rel=2e-3)
    assert pipe_wf.hoop_stress() > p_int * (D_out - 2 * wall_t) / (2 * wall_t)


def test_mindlin_shell_3d_cantilever_plate() -> None:
    """Verify MindlinShellForm 3D plate bending matches Kirchhoff/Mindlin plate deflection."""
    L, W, t, E, nu, p_load = 2.0, 0.5, 0.04, 70e9, 0.3, -1000.0
    geom = _make_3d_shell_plate(lx=L, ly=W, nx=16, ny=4)
    mdb = MaterialDB()
    mdb.define_material("al", E=E, nu=nu, thickness=t, pressure=p_load)
    shell_wf = MindlinShellForm("u", domains=("shell",), thickness=t, E=E, nu=nu)
    mdb.assign("shell", shell_wf, "al")
    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [shell_wf])
    sol = LinearStaticSolver(asm).solve(bcs=[DirichletBC("u", boundaries=("left",), value=0.0)])
    u = dm.extract_field(sol, "u")
    # Cylindrical bending flexural rigidity D_plate = E t^3 / (12*(1 - nu^2)), or strip EI/W
    I_unit = t ** 3 / 12.0
    w_eb_strip = p_load * L ** 4 / (8.0 * E * I_unit)
    w_tip_mean = float(u[np.isclose(geom.coords[:, 0], L), 2].mean())
    assert abs(w_tip_mean - w_eb_strip) / abs(w_eb_strip) < 0.12


def test_dome_crane_lift_5_vs_3_anchors() -> None:
    """Verify compute_shell_stress and stress drop across 3->5 anchors and inward ring placement."""
    geom = build_hemisphere_dome_mesh(radius=10.0, n_rings=8, n_circ=30, inner_ring_idx=6)
    t = 0.012
    mdb = MaterialDB()
    mdb.define_material("steel", E=200e9, nu=0.3, thickness=t, surface_load=[0.0, 0.0, -17500.0])
    shell_wf = MindlinShellForm("u", domains=("dome",), thickness=t, E=200e9, nu=0.3)
    mdb.assign("dome", shell_wf, "steel")
    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [shell_wf])
    solver = LinearStaticSolver(asm)

    results = {}
    for tag in ("rim_3", "rim_5", "ring_3", "ring_5"):
        sol = solver.solve(bcs=[DirichletBC("u", boundaries=(tag,), value=0.0, components=(0, 1, 2))])
        u = dm.extract_field(sol, "u")
        st = compute_shell_stress(geom, dm, sol, mdb, shell_form=shell_wf)
        results[tag] = (float(st["von_mises"].max()), float(np.abs(u[:, 2]).max()))

    assert results["rim_5"][0] < 0.7 * results["rim_3"][0]
    assert results["ring_3"][0] < 0.7 * results["rim_3"][0]
    assert results["ring_5"][0] < results["rim_5"][0]
    assert results["rim_5"][1] < 0.4 * results["rim_3"][1]


def test_beam_planar_truss_axial_and_bending_recovery() -> None:
    """2D planar Pratt truss develops compression top chord, tension bottom chord, and midspan sag."""
    geom = build_planar_pratt_truss(n_bays=6, bay_length=2.0, height=2.0, elems_per_member=4)
    E, nu, area, I_z = 200.0e9, 0.3, 2.5e-3, 2.0e-6
    mdb = MaterialDB()
    mdb.define_material("deck", E=E, nu=nu, distributed_load=[0.0, -25.0e3])
    mdb.define_material("frame", E=E, nu=nu, distributed_load=[0.0, 0.0])

    wf = TimoshenkoBeamForm("u", domains=("chord_bottom", "chord_top", "web"), area=area, I_z=I_z, E=E, nu=nu)
    mdb.assign("chord_bottom", wf, "deck")
    mdb.assign("chord_top", wf, "frame")
    mdb.assign("web", wf, "frame")

    dm = DOFManager(geom, [Field("u", 3)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("u", boundaries=("support_pin",), value=0.0, components=(0, 1)),
        DirichletBC("u", boundaries=("support_roller",), value=0.0, components=(1,)),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    u = dm.extract_field(sol, "u")
    stresses = compute_beam_stresses(geom, dm, sol, mdb, beam_form=wf, outer_fiber_dist=0.05)

    # Vertical sag downward and balanced tension/compression chords
    assert u[:, 1].min() < -0.005
    assert stresses["axial_force"].min() < -150.0e3
    assert stresses["axial_force"].max() > 150.0e3
    assert stresses["von_mises"].max() > np.abs(stresses["axial_stress"]).max()


def test_pipe_thermal_expansion_loop_stress_relief() -> None:
    """Clamped heated pipe recovers -E*alpha*DeltaT axial stress; U-loop relieves it below yield."""
    OD, t, P, dT = 0.1683, 0.00711, 4.0e6, 120.0
    E, nu, alpha = 200.0e9, 0.3, 12.0e-6

    def solve_pipe(waypoints: list[tuple[float, float, float]]) -> dict[str, np.ndarray]:
        geom = build_polyline_pipe_mesh(waypoints, elems_per_segment=12)
        mdb = MaterialDB()
        mdb.define_material("steel", E=E, nu=nu, alpha=alpha, delta_T=dT)
        wf = PipeStructuralForm(
            "u", domains=("pipe",), outer_diameter=OD, wall_thickness=t, internal_pressure=P, E=E, nu=nu
        )
        mdb.assign("pipe", wf, "steel")
        dm = DOFManager(geom, [Field("u", 6)])
        asm = Assembler(geom, dm, mdb, [wf])
        bcs = [DirichletBC("u", boundaries=("anchor_A", "anchor_B"), value=0.0, components=(0, 1, 2, 3, 4, 5))]
        sol = LinearStaticSolver(asm).solve(bcs=bcs)
        return compute_beam_stresses(geom, dm, sol, mdb, beam_form=wf)

    straight = solve_pipe([(0.0, 0.0, 0.0), (20.0, 0.0, 0.0)])
    # Analytical blocked thermal axial stress: -E * alpha * dT = -288.0 MPa
    assert np.allclose(straight["axial_stress"], -E * alpha * dT, rtol=1e-4)

    u_loop = solve_pipe(
        [
            (0.0, 0.0, 0.0),
            (7.5, 0.0, 0.0),
            (7.5, 3.5, 0.0),
            (12.5, 3.5, 0.0),
            (12.5, 0.0, 0.0),
            (20.0, 0.0, 0.0),
        ]
    )
    assert u_loop["von_mises"].max() < 0.25 * straight["von_mises"].max()
    assert u_loop["von_mises"].max() < 100.0e6
