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

"""Tests for Numba-accelerated assembly, Poisson MMS, Robin BCs, and nonlinear Newton-Raphson."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    ConvectionDiffusionForm,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    Field,
    LinearStaticSolver,
    MaterialDB,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    RobinBCForm,
)
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


@pytest.mark.parametrize("cell_type", ["tri6", "quad9"])
def test_2d_quadratic_poisson_mms_exact(cell_type: str) -> None:
    """Quadratic elements reproduce u(x, y) = x^2 + 2*y^2 exactly."""
    geom = make_unit_square_mesh(3, 3, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("iso", k=1.0)

    # -laplacian(x^2 + 2 y^2) = -(2 + 4) = -6
    wf = DiffusionForm("T", domains=("domain",), source=-6.0)
    mdb.assign("domain", wf, "iso")

    dof_mgr = DOFManager(geom, [Field("T", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    def u_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Manufactured quadratic solution u(x, y) = x^2 + 2 y^2."""
        return coords[:, 0] ** 2 + 2.0 * coords[:, 1] ** 2

    bcs = [DirichletBC("T", boundaries=("left", "right", "bottom", "top"), value=u_exact_fn)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    T_num = dof_mgr.extract_field(sol, "T")
    T_ref = u_exact_fn(geom.coords)
    np.testing.assert_allclose(T_num, T_ref, atol=1e-11)


@pytest.mark.parametrize("cell_type", ["tet4", "hex8"])
def test_3d_linear_poisson_exact(cell_type: str) -> None:
    """3D linear elements reproduce affine u(x,y,z) = 1 + 2x - 3y + 0.5z exactly."""
    geom = make_unit_cube_mesh(2, 2, 2, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("iso", k=2.5, Q=0.0)

    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "iso")

    dof_mgr = DOFManager(geom, [Field("T", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    def u_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Manufactured affine 3D solution u(x, y, z) = 1 + 2x - 3y + 0.5z."""
        return 1.0 + 2.0 * coords[:, 0] - 3.0 * coords[:, 1] + 0.5 * coords[:, 2]

    bcs = [DirichletBC("T", boundaries=("x0", "x1", "y0", "y1", "z0", "z1"), value=u_exact_fn)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    T_num = dof_mgr.extract_field(sol, "T")
    np.testing.assert_allclose(T_num, u_exact_fn(geom.coords), atol=1e-11)


def test_robin_and_neumann_mixed_bcs() -> None:
    """1D-in-2D heat conduction with Dirichlet at x=0, Robin at x=1, insulated y=0,1."""
    # -k T'' = 0, T(0) = 100, -k T'(1) = h (T(1) - T_inf)
    # Exact linear profile: T(x) = 100 - (100 - T_inf) * h / (k + h) * x
    k_val, h_val, T_left, T_inf = 2.0, 4.0, 100.0, 20.0
    geom = make_unit_square_mesh(8, 2, cell_type="quad4")

    mdb = MaterialDB()
    mdb.define_material("slab", k=k_val, Q=0.0)
    wf_diff = DiffusionForm("T", domains=("domain",))
    wf_robin = RobinBCForm("T", domains=("right",), h=h_val, u_inf=T_inf)
    wf_neu = NeumannFluxForm("T", domains=("bottom", "top"), flux=0.0)
    mdb.assign("domain", wf_diff, "slab")

    dof_mgr = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf_diff, wf_robin, wf_neu])
    bcs = [DirichletBC("T", boundaries=("left",), value=T_left)]

    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    T_num = dof_mgr.extract_field(sol, "T")
    slope = -(T_left - T_inf) * h_val / (k_val + h_val)
    T_exact = T_left + slope * geom.coords[:, 0]
    np.testing.assert_allclose(T_num, T_exact, atol=1e-11)


def test_nonlinear_diffusion_newton_raphson() -> None:
    """Solve -div((1 + T) grad(T)) = 0 with T(0)=0, T(1)=1 -> exact T(x) = sqrt(1 + 3x) - 1."""
    geom = make_unit_square_mesh(12, 2, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("nonlinear_mat", k=lambda T: 1.0 + T, dk_dT=1.0, Q=0.0)

    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "nonlinear_mat")

    dof_mgr = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=0.0),
        DirichletBC("T", boundaries=("right",), value=1.0),
    ]

    solver = NewtonRaphsonSolver(asm, rtol=1e-11, atol=1e-12)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert solver.last_info.iterations <= 6

    T_num = dof_mgr.extract_field(sol, "T")
    T_exact = np.sqrt(1.0 + 3.0 * geom.coords[:, 0]) - 1.0
    np.testing.assert_allclose(T_num, T_exact, atol=1e-5)


def test_convection_diffusion_1d_in_2d() -> None:
    """Verify -k u'' + v u' = 0 with u(0)=0, u(1)=1 using both 'v' and 'velocity' keys."""
    k_val, v_val = 0.25, 1.0
    geom = make_unit_square_mesh(32, 2, cell_type="quad4")
    pe = v_val / k_val
    u_exact = (np.exp(pe * geom.coords[:, 0]) - 1.0) / (np.exp(pe) - 1.0)

    for vel_key in ("v", "velocity"):
        mdb = MaterialDB()
        mdb.define_material("fluid", k=k_val, reaction=0.0, Q=0.0, **{vel_key: np.array([v_val, 0.0])})

        wf = ConvectionDiffusionForm("u", domains=("domain",))
        mdb.assign("domain", wf, "fluid")

        dof_mgr = DOFManager(geom, [Field("u", 1)])
        asm = Assembler(geom, dof_mgr, mdb, [wf])
        bcs = [
            DirichletBC("u", boundaries=("left",), value=0.0),
            DirichletBC("u", boundaries=("right",), value=1.0),
        ]
        sol = LinearStaticSolver(asm).solve(bcs=bcs)
        u_num = dof_mgr.extract_field(sol, "u")
        np.testing.assert_allclose(u_num, u_exact, atol=1e-3)
