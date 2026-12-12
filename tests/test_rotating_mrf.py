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

"""Tests for frame-kinematics hooks (steady MRF + transient readiness) in Euler/Navier-Stokes."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    IncompressibleNavierStokesForm,
    MRFEulerForm,
    MRFNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
)
from awkt.weak_forms.base import ElementEvalContext
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _check_fd_jacobian(asm: Assembler, u: np.ndarray, **kwargs) -> None:
    """Assert analytical Jacobian matches centered finite differences."""
    J_ana, _ = asm.assemble_system(u=u, **kwargs)
    J_dense = J_ana.toarray()
    J_num = np.zeros_like(J_dense)
    eps = 1e-6
    for j in range(asm.dof_manager.n_dofs):
        du = np.zeros(asm.dof_manager.n_dofs, dtype=np.float64)
        du[j] = eps
        rp = asm.assemble_residual(u=u + du, **kwargs)
        rm = asm.assemble_residual(u=u - du, **kwargs)
        J_num[:, j] = (rp - rm) / (2.0 * eps)
    np.testing.assert_allclose(J_dense, J_num, rtol=1e-6, atol=1e-6)


def test_mrf_jacobian_matches_fd_2d_and_3d() -> None:
    """Verify exact Newton Jacobian for 2D/3D MRFNavierStokesForm and 2D MRFEulerForm."""
    rng = np.random.default_rng(11)

    # 2D MRF Navier-Stokes + MRF Euler
    geom2 = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb2 = MaterialDB()
    mdb2.define_material("fluid", rho=1.3, mu=0.05)
    dm2 = DOFManager(geom2, [Field("v", 2), Field("p", 1)])
    u2 = 0.4 + 0.25 * rng.standard_normal(dm2.n_dofs)

    for wf2 in (
        MRFNavierStokesForm("v", "p", domains=("domain",), angular_velocity=3.5, center=(0.3, 0.2), mu=0.05),
        MRFEulerForm("v", "p", domains=("domain",), angular_velocity=-2.2, center=(0.5, 0.5)),
    ):
        mdb2.assign("domain", wf2, "fluid")
        asm2 = Assembler(geom2, dm2, mdb2, [wf2])
        _check_fd_jacobian(asm2, u2)

    # 3D MRF Navier-Stokes with arbitrary 3-vector spin
    geom3 = make_unit_cube_mesh(2, 2, 2, cell_type="hex8")
    mdb3 = MaterialDB()
    mdb3.define_material("fluid3", rho=1.1, mu=0.08)
    wf3 = MRFNavierStokesForm(
        "v",
        "p",
        domains=("domain",),
        angular_velocity=(1.2, -0.7, 2.5),
        center=(0.1, 0.2, -0.3),
        mu=0.08,
    )
    mdb3.assign("domain", wf3, "fluid3")
    dm3 = DOFManager(geom3, [Field("v", 3), Field("p", 1)])
    asm3 = Assembler(geom3, dm3, mdb3, [wf3])
    u3 = 0.3 + 0.2 * rng.standard_normal(dm3.n_dofs)
    _check_fd_jacobian(asm3, u3)


def test_transient_frame_hook_jacobian_and_mrf_steady_guard() -> None:
    """Verify transient dt/u_prev path works with _eval_frame_kinematics, while MRF guards dt != None."""

    class _TransientFrameNavierStokes(IncompressibleNavierStokesForm):
        """Test subclass exercising time-varying ALE/rotating frame hook with dt > 0."""

        def _eval_frame_kinematics(self, ctx: ElementEvalContext):
            """Return translating + spinning frame velocity at quadrature points and time."""
            omega = 2.0
            W = np.array([[0.0, -omega], [omega, 0.0]], dtype=np.float64)
            u_frame = (ctx.coords - np.array([0.5, 0.5])) @ W.T
            u_frame[..., 0] += 0.25 * np.cos(ctx.time)
            return u_frame, W

    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.5, mu=0.04)
    wf_tr = _TransientFrameNavierStokes("v", "p", domains=("domain",), mu=0.04)
    mdb.assign("domain", wf_tr, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf_tr])

    rng = np.random.default_rng(29)
    u = 0.5 + 0.2 * rng.standard_normal(dm.n_dofs)
    u_prev = 0.4 + 0.2 * rng.standard_normal(dm.n_dofs)
    _check_fd_jacobian(asm, u, time=0.25, u_prev=u_prev, dt=0.05)

    # MRF weak forms deliberately forbid transient assembly until sliding-mesh/ALE support is added
    wf_mrf = MRFNavierStokesForm("v", "p", domains=("domain",), angular_velocity=1.0, mu=0.04)
    mdb.assign("domain", wf_mrf, "fluid")
    asm_mrf = Assembler(geom, dm, mdb, [wf_mrf])
    with pytest.raises(NotImplementedError, match="Transient MRF"):
        asm_mrf.assemble_system(u=u, u_prev=u_prev, dt=0.05)


def test_mrf_solid_body_rotation_exact_pressure() -> None:
    """Verify quad9 MRF Navier-Stokes recovers exact rigid rotation and quadratic centrifugal pressure."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad9")
    rho = 1.8
    omega = 4.0
    center = (0.5, 0.5)

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=0.02)
    mrf_wf = MRFNavierStokesForm(
        "v",
        "p",
        domains=("domain",),
        angular_velocity=omega,
        center=center,
        mu=0.02,
        pressure_penalty=1e-10,
    )
    mdb.assign("domain", mrf_wf, "fluid")

    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [mrf_wf])

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=mrf_wf.frame_velocity),
    ]
    u0 = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u0, "v", mrf_wf.frame_velocity(geom.coords))
    solver = NewtonRaphsonSolver(asm, rtol=1e-11, atol=1e-10, max_iter=15, verbose=False)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged

    v_sol = dm.extract_field(sol, "v")
    p_sol = dm.extract_field(sol, "p")
    v_exact = mrf_wf.frame_velocity(geom.coords)
    dx = geom.coords[:, 0] - center[0]
    dy = geom.coords[:, 1] - center[1]
    p_exact = 0.5 * rho * omega * omega * (dx * dx + dy * dy)

    np.testing.assert_allclose(v_sol, v_exact, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(p_sol - p_sol.mean(), p_exact - p_exact.mean(), rtol=1e-7, atol=1e-7)


def test_mrf_multi_domain_rotor_stator_continuity() -> None:
    """Verify conformal rotor (MRFNavierStokesForm) + stator (IncompressibleNavierStokesForm) solve."""
    geom = make_unit_square_mesh(8, 4, cell_type="quad4", split_x=True)
    geom.coords[:, 0] *= 2.0  # [0, 2] x [0, 1], interface at x = 1.0

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.05)

    wf_rotor = MRFNavierStokesForm(
        "v", "p", domains=("left_dom",), angular_velocity=2.0, center=(0.5, 0.5), mu=0.05
    )
    wf_stator = IncompressibleNavierStokesForm("v", "p", domains=("right_dom",), mu=0.05)
    mdb.assign("left_dom", wf_rotor, "fluid")
    mdb.assign("right_dom", wf_stator, "fluid")

    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf_rotor, wf_stator])

    def v_inlet(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Parabolic inflow on left boundary."""
        y = coords[:, 1]
        return np.column_stack((4.0 * 0.5 * y * (1.0 - y), np.zeros_like(y)))

    bcs = [
        DirichletBC("v", boundaries=("left",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("right",), value=0.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-8, atol=1e-8, max_iter=25, verbose=False)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    v_sol = dm.extract_field(sol, "v")
    # Rotor frame deflection introduces nontrivial cross-flow velocity inside the channel
    assert np.abs(v_sol[:, 1]).max() > 1e-2
