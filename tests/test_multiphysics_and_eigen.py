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

"""Tests for linear elasticity, monolithic thermo-elasticity, transient, and eigenvalues."""

from __future__ import annotations

import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    EigenSolver,
    Field,
    LinearElasticityForm,
    LinearStaticSolver,
    MaterialDB,
    NeumannFluxForm,
    SciPyBackend,
    ThermoElasticityForm,
    TransientSolver,
)
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def test_2d_elasticity_uniaxial_patch_test() -> None:
    """Constant traction on right edge with roller BCs reproduces exact uniaxial strain."""
    E_val, nu_val, traction_x = 100.0, 0.25, 10.0
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")

    mdb = MaterialDB()
    mdb.define_material("elastic", E=E_val, nu=nu_val)

    wf_el = LinearElasticityForm("u", domains=("domain",), plane_stress=True)
    wf_tr = NeumannFluxForm("u", domains=("right",), flux=[traction_x, 0.0], n_components=2)
    mdb.assign("domain", wf_el, "elastic")

    dof_mgr = DOFManager(geom, [Field("u", n_components=2)])
    asm = Assembler(geom, dof_mgr, mdb, [wf_el, wf_tr])
    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("u", boundaries=("bottom",), value=0.0, components=(1,)),
    ]

    sol = LinearStaticSolver(asm, backend=SciPyBackend(method="cg", preconditioner="jacobi")).solve(bcs=bcs)
    u_num = dof_mgr.extract_field(sol, "u")

    u_exact_x = (traction_x / E_val) * geom.coords[:, 0]
    u_exact_y = (-nu_val * traction_x / E_val) * geom.coords[:, 1]
    np.testing.assert_allclose(u_num[:, 0], u_exact_x, atol=1e-9)
    np.testing.assert_allclose(u_num[:, 1], u_exact_y, atol=1e-9)


def test_monolithic_thermoelastic_free_expansion_2d_and_3d() -> None:
    """Uniform heating DeltaT produces exact unconstrained thermal expansion in 2D and 3D."""
    E_val, nu_val, alpha_val, dT = 200.0, 0.3, 1e-4, 50.0

    # 2D Plane Strain: eps_xx = eps_yy = (1 + nu) * alpha * dT
    geom2 = make_unit_square_mesh(3, 3, cell_type="tri3")
    mdb2 = MaterialDB()
    mdb2.define_material("solid", E=E_val, nu=nu_val, alpha=alpha_val, T_ref=0.0, k=1.0, Q=0.0)
    wf2 = ThermoElasticityForm("u", "T", domains=("domain",), plane_stress=False)
    mdb2.assign("domain", wf2, "solid")
    dm2 = DOFManager(geom2, [Field("u", 2), Field("T", 1)])
    asm2 = Assembler(geom2, dm2, mdb2, [wf2])
    bcs2 = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("u", boundaries=("bottom",), value=0.0, components=(1,)),
        DirichletBC("T", boundaries=("left", "right", "bottom", "top"), value=dT),
    ]
    sol2 = LinearStaticSolver(asm2).solve(bcs=bcs2)
    u2 = dm2.extract_field(sol2, "u")
    T2 = dm2.extract_field(sol2, "T")
    np.testing.assert_allclose(T2, dT, atol=1e-11)
    expected_strain_2d = (1.0 + nu_val) * alpha_val * dT
    np.testing.assert_allclose(u2[:, 0], expected_strain_2d * geom2.coords[:, 0], atol=1e-11)
    np.testing.assert_allclose(u2[:, 1], expected_strain_2d * geom2.coords[:, 1], atol=1e-11)

    # 3D: eps_xx = eps_yy = eps_zz = alpha * dT
    geom3 = make_unit_cube_mesh(2, 2, 2, cell_type="hex8")
    mdb3 = MaterialDB()
    mdb3.define_material("solid3d", E=E_val, nu=nu_val, alpha=alpha_val, T_ref=0.0, k=1.0, Q=0.0)
    wf3 = ThermoElasticityForm("u", "T", domains=("domain",))
    mdb3.assign("domain", wf3, "solid3d")
    dm3 = DOFManager(geom3, [Field("u", 3), Field("T", 1)])
    asm3 = Assembler(geom3, dm3, mdb3, [wf3])
    bcs3 = [
        DirichletBC("u", boundaries=("x0",), value=0.0, components=(0,)),
        DirichletBC("u", boundaries=("y0",), value=0.0, components=(1,)),
        DirichletBC("u", boundaries=("z0",), value=0.0, components=(2,)),
        DirichletBC("T", boundaries=("x0", "x1", "y0", "y1", "z0", "z1"), value=dT),
    ]
    sol3 = LinearStaticSolver(asm3).solve(bcs=bcs3)
    u3 = dm3.extract_field(sol3, "u")
    expected_strain_3d = alpha_val * dT
    np.testing.assert_allclose(u3, expected_strain_3d * geom3.coords, atol=1e-11)


def test_transient_diffusion_decay() -> None:
    """Crank-Nicolson transient diffusion matches exp(-2 * pi^2 * k * t) sin(pi x) sin(pi y)."""
    k_val = 0.05
    geom = make_unit_square_mesh(10, 10, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("mat", k=k_val, rho=1.0, cp=1.0, Q=0.0)

    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "mat")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("T", boundaries=("left", "right", "bottom", "top"), value=0.0)]

    spatial_mode = np.sin(np.pi * geom.coords[:, 0]) * np.sin(np.pi * geom.coords[:, 1])
    u0 = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u0, "T", spatial_mode)

    t_end = 0.5
    solver = TransientSolver(asm, theta=0.5, nonlinear=False)
    times, snapshots = solver.solve(u0=u0, t_end=t_end, dt=0.025, bcs=bcs)

    T_end = dm.extract_field(snapshots[-1], "T")
    T_exact = spatial_mode * np.exp(-2.0 * (np.pi ** 2) * k_val * times[-1])
    np.testing.assert_allclose(T_end, T_exact, atol=5e-3)


def test_eigenvalues_2d_laplacian() -> None:
    """Lowest Dirichlet eigenvalues of -Laplacian on [0,1]^2 are (m^2 + n^2) * pi^2."""
    geom = make_unit_square_mesh(8, 8, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("unit", k=1.0, rho=1.0, cp=1.0)
    wf = DiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "unit")

    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("u", boundaries=("left", "right", "bottom", "top"), value=0.0)]

    evals, modes = EigenSolver(asm).solve(n_modes=4, bcs=bcs)
    expected = np.array([2.0, 5.0, 5.0, 8.0]) * (np.pi ** 2)
    np.testing.assert_allclose(evals, expected, rtol=1e-3)
    assert modes.shape == (dm.n_dofs, 4)
