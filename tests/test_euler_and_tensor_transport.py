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

"""Tests for steady incompressible Euler, element-wise tensor DOFs, and DG0 tensor transport."""

from __future__ import annotations

import numpy as np
import pytest

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    IncompressibleEulerForm,
    LinearStaticSolver,
    MaterialDB,
    NewtonRaphsonSolver,
    TensorBoundaryFluxForm,
    TensorTransportVolumeForm,
    TensorUpwindInterfaceForm,
    create_tensor_transport_forms,
    flat_to_tensor,
    tensor_to_flat,
)
from awkt.mesh.facets import extract_boundary_facets, extract_interior_facets
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh


def _check_assembler_jacobian_fd(asm: Assembler, u: np.ndarray, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    """Compare assembled analytical Jacobian against central finite differences of residual."""
    J_ana, _ = asm.assemble_system(u=u)
    J_dense = J_ana.toarray()
    n = asm.dof_manager.n_dofs
    J_fd = np.zeros((n, n), dtype=np.float64)
    eps = 1e-7
    for j in range(n):
        du = np.zeros(n, dtype=np.float64)
        du[j] = eps
        Rp = asm.assemble_residual(u=u + du)
        Rm = asm.assemble_residual(u=u - du)
        J_fd[:, j] = (Rp - Rm) / (2.0 * eps)
    np.testing.assert_allclose(J_dense, J_fd, rtol=rtol, atol=atol)


def test_tensor_field_packing_and_element_dof_manager() -> None:
    """Verify Field.tensor, flat/tensor packing, and element-wise DOF allocation."""
    rng = np.random.default_rng(7)
    for dim in (2, 3):
        A = rng.standard_normal((5, dim, dim))
        flat_full = tensor_to_flat(A, symmetric=False)
        np.testing.assert_allclose(flat_to_tensor(flat_full, dim=dim, symmetric=False), A)

        S = 0.5 * (A + np.swapaxes(A, -1, -2))
        flat_sym = tensor_to_flat(S, symmetric=True)
        np.testing.assert_allclose(flat_to_tensor(flat_sym, dim=dim, symmetric=True), S)

    geom = make_unit_square_mesh(3, 2, cell_type="quad4")
    f_v = Field("v", n_components=2)
    f_T = Field.tensor("T", dim=2, location="element", symmetric=False)
    dof_mgr = DOFManager(geom, [f_v, f_T])

    assert dof_mgr.n_dofs == geom.n_nodes * 2 + 6 * 4
    T_vals = rng.standard_normal((6, 2, 2))
    vec = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(vec, "T", T_vals)
    np.testing.assert_allclose(dof_mgr.extract_tensor_field(vec, "T"), T_vals)

    with pytest.raises(ValueError, match="element-wise"):
        dof_mgr.collect_dirichlet([DirichletBC("T", boundaries=("left",), value=0.0)])


def test_facet_extraction_2d_and_3d_consistency() -> None:
    """Verify interior and boundary facet counts, outward normals, and L/R trace agreement."""
    geom_2d = make_unit_square_mesh(3, 2, cell_type="quad4")
    ifaces_2d = extract_interior_facets(geom_2d, domains=("domain",))
    assert len(ifaces_2d) == 1
    # 3x2 grid has (3-1)*2 + 3*(2-1) = 7 interior edges
    assert ifaces_2d[0].elem_ids_L.size == 7
    np.testing.assert_allclose(np.linalg.norm(ifaces_2d[0].normals, axis=-1), 1.0, atol=1e-12)

    bfaces_left = extract_boundary_facets(geom_2d, boundary_domains=("left",), volume_domains=("domain",))
    assert len(bfaces_left) == 1
    assert bfaces_left[0].elem_ids_L.size == 2
    np.testing.assert_allclose(bfaces_left[0].normals[..., 0], -1.0, atol=1e-12)
    np.testing.assert_allclose(bfaces_left[0].normals[..., 1], 0.0, atol=1e-12)

    # Verify L and R traces of a smooth nodal field match at interior facet quadrature points
    dof_mgr = DOFManager(geom_2d, [Field("phi", 1)])
    u = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(u, "phi", 2.0 * geom_2d.coords[:, 0] - 3.0 * geom_2d.coords[:, 1])
    fb = ifaces_2d[0]
    blk = geom_2d.blocks[fb.blk_L]
    phi_L = np.einsum("fqa,fa->fq", fb.N_L, u[blk.connectivity[fb.elem_ids_L]])
    phi_R = np.einsum("fqa,fa->fq", fb.N_R, u[blk.connectivity[fb.elem_ids_R]])
    np.testing.assert_allclose(phi_L, phi_R, atol=1e-12)

    geom_3d = make_unit_cube_mesh(2, 2, 2, cell_type="hex8")
    ifaces_3d = extract_interior_facets(geom_3d, domains=("domain",))
    assert len(ifaces_3d) == 1
    # 2x2x2 cube has 3 * (2-1)*2*2 = 12 interior quad faces
    assert ifaces_3d[0].elem_ids_L.size == 12


def test_incompressible_euler_jacobian_matches_fd() -> None:
    """Verify IncompressibleEulerForm analytical tangent matches finite differences in 2D and 3D."""
    rng = np.random.default_rng(42)

    geom_2d = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb_2d = MaterialDB()
    mdb_2d.define_material("fluid", rho=1.8, body_force=np.array([0.4, -0.7]))
    wf_2d = IncompressibleEulerForm("v", "p", domains=("domain",), stabilization=True)
    mdb_2d.assign("domain", wf_2d, "fluid")
    dof_2d = DOFManager(geom_2d, [Field("v", 2), Field("p", 1)])
    asm_2d = Assembler(geom_2d, dof_2d, mdb_2d, [wf_2d])
    u_2d = rng.standard_normal(dof_2d.n_dofs)
    _check_assembler_jacobian_fd(asm_2d, u_2d)

    geom_3d = make_unit_cube_mesh(1, 1, 1, cell_type="hex8")
    mdb_3d = MaterialDB()
    mdb_3d.define_material("fluid", rho=1.2, body_force=np.array([0.1, -0.2, 0.3]))
    wf_3d = IncompressibleEulerForm("v", "p", domains=("domain",), stabilization=True)
    mdb_3d.assign("domain", wf_3d, "fluid")
    dof_3d = DOFManager(geom_3d, [Field("v", 3), Field("p", 1)])
    asm_3d = Assembler(geom_3d, dof_3d, mdb_3d, [wf_3d])
    u_3d = rng.standard_normal(dof_3d.n_dofs)
    _check_assembler_jacobian_fd(asm_3d, u_3d)


@pytest.mark.parametrize("cell_type,tol", [("quad9", 1e-10), ("quad4", 5e-3)])
def test_incompressible_euler_2d_vortex_mms(cell_type: str, tol: float) -> None:
    """Solve steady 2D incompressible Euler rigid-body vortex: v=(-y, x), p=0.5*rho*(x^2+y^2)."""
    rho = 2.0
    geom = make_unit_square_mesh(6, 6, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho)

    wf = IncompressibleEulerForm(
        "v",
        "p",
        domains=("domain",),
        stabilization=True,
        pressure_penalty=1e-10,
    )
    mdb.assign("domain", wf, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    def v_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact divergence-free rigid rotation velocity v(x, y) = (-y, x)."""
        return np.column_stack((-coords[:, 1], coords[:, 0]))

    def p_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact Bernoulli pressure p(x, y) = 0.5 * rho * (x^2 + y^2)."""
        return 0.5 * rho * (coords[:, 0] ** 2 + coords[:, 1] ** 2)

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_exact_fn),
        DirichletBC("p", boundaries=("left",), value=p_exact_fn),
    ]
    u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(u0, "v", np.tile([0.2, 0.2], (geom.n_nodes, 1)))
    solver = NewtonRaphsonSolver(asm, rtol=1e-11, atol=1e-11, max_iter=25, line_search=True)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged

    v_num = dof_mgr.extract_field(sol, "v")
    p_num = dof_mgr.extract_field(sol, "p")
    np.testing.assert_allclose(v_num, v_exact_fn(geom.coords), atol=tol)
    np.testing.assert_allclose(p_num, p_exact_fn(geom.coords), atol=tol)


def test_incompressible_euler_3d_vortex() -> None:
    """Solve steady 3D incompressible Euler vortex on hex8: v=(-y, x, 0), p=0.5*rho*(x^2+y^2)."""
    rho = 1.5
    geom = make_unit_cube_mesh(3, 3, 2, cell_type="hex8")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho)

    wf = IncompressibleEulerForm("v", "p", domains=("domain",), stabilization=True)
    mdb.assign("domain", wf, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", 3), Field("p", 1)])
    asm = Assembler(geom, dof_mgr, mdb, [wf])

    def v_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact 3D vortex velocity (-y, x, 0)."""
        return np.column_stack((-coords[:, 1], coords[:, 0], np.zeros(coords.shape[0])))

    def p_exact_fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact 3D pressure 0.5 * rho * (x^2 + y^2)."""
        return 0.5 * rho * (coords[:, 0] ** 2 + coords[:, 1] ** 2)

    bcs = [
        DirichletBC("v", boundaries=("x0", "x1", "y0", "y1", "z0", "z1"), value=v_exact_fn),
        DirichletBC("p", boundaries=("x0",), value=p_exact_fn),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, max_iter=25)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged

    np.testing.assert_allclose(dof_mgr.extract_field(sol, "v"), v_exact_fn(geom.coords), atol=2e-2)
    np.testing.assert_allclose(dof_mgr.extract_field(sol, "p"), p_exact_fn(geom.coords), atol=2e-2)


@pytest.mark.parametrize("cell_type", ["quad4", "tri3"])
def test_element_tensor_pure_upwind_transport(cell_type: str) -> None:
    """Pure DG0 upwind transport of a 2nd-order tensor preserves uniform inflow tensor."""
    geom = make_unit_square_mesh(4, 3, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("flow", v=np.array([1.5, 0.25]))

    T_in = np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float64)
    forms = create_tensor_transport_forms(
        tensor_field="T",
        domains=("domain",),
        boundary_inflows={"left": T_in, "bottom": T_in},
        outflow_boundaries=("right", "top"),
    )
    mdb.assign("domain", "*", "flow")

    dof_mgr = DOFManager(geom, [Field.tensor("T", dim=2, location="element", symmetric=False)])
    asm = Assembler(geom, dof_mgr, mdb, forms)

    sol = LinearStaticSolver(asm).solve()
    T_num = dof_mgr.extract_tensor_field(sol, "T")
    expected = np.broadcast_to(T_in[None, :, :], T_num.shape)
    np.testing.assert_allclose(T_num, expected, atol=1e-11)


def test_element_tensor_upwind_relaxation_1d_in_2d() -> None:
    """Verify dT/dx + c T = 0 upwind scheme matches exact cell-wise geometric decay."""
    nx, ny = 10, 2
    c_val = 2.0
    dx = 1.0 / nx
    geom = make_unit_square_mesh(nx, ny, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("flow", v=np.array([1.0, 0.0]))

    T_in = np.array([[4.0, 1.0], [1.0, -2.0]], dtype=np.float64)
    forms = create_tensor_transport_forms(
        tensor_field="T",
        domains=("domain",),
        boundary_inflows={"left": T_in},
        outflow_boundaries=("right", "bottom", "top"),
        symmetric=True,
        reaction=c_val,
    )
    mdb.assign("domain", "*", "flow")

    dof_mgr = DOFManager(geom, [Field.tensor("T", dim=2, location="element", symmetric=True)])
    asm = Assembler(geom, dof_mgr, mdb, forms)
    sol = LinearStaticSolver(asm).solve()
    T_num = dof_mgr.extract_tensor_field(sol, "T")

    # Upwind DG0 recursion on structured quad4 (i * ny + j): T_i = T_in / (1 + c * dx)^(i + 1)
    for i in range(nx):
        factor = (1.0 + c_val * dx) ** (-(i + 1))
        for j in range(ny):
            elem_id = i * ny + j
            np.testing.assert_allclose(T_num[elem_id], factor * T_in, atol=1e-12)


def test_coupled_euler_and_objective_tensor_transport() -> None:
    """Couple IncompressibleEulerForm with symmetric DG0 tensor transport & upper_convected rate."""
    rng = np.random.default_rng(11)
    geom = make_unit_square_mesh(3, 3, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0)

    euler_wf = IncompressibleEulerForm("v", "p", domains=("domain",), stabilization=True)
    tensor_forms = create_tensor_transport_forms(
        tensor_field="tau",
        domains=("domain",),
        boundary_inflows={"right": np.eye(2), "bottom": np.eye(2)},
        outflow_boundaries=("left", "top"),
        vel_field="v",
        conservative=False,
        objective_rate="upper_convected",
        symmetric=True,
        reaction=2.0,
        source=2.0 * np.eye(2),
    )
    mdb.assign("domain", "*", "fluid")

    dof_mgr = DOFManager(
        geom,
        [
            Field("v", 2),
            Field("p", 1),
            Field.tensor("tau", dim=2, location="element", symmetric=True),
        ],
    )
    asm = Assembler(geom, dof_mgr, mdb, [euler_wf, *tensor_forms])

    # 1. Exact Jacobian check for the coupled nonlinear system
    u_rand = rng.standard_normal(dof_mgr.n_dofs)
    _check_assembler_jacobian_fd(asm, u_rand, rtol=1e-5, atol=1e-6)

    # 2. Monolithic Newton solve on rigid rotation v = (-y, x) -> symmetric grad_v = 0,
    # pure rotation leaves tau = I invariant (upper_convected(I, W) = -(W + W^T) = 0)
    def v_rot(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact rigid rotation velocity v(x, y) = (-y, x)."""
        return np.column_stack((-coords[:, 1], coords[:, 0]))

    def p_rot(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Exact Bernoulli pressure p(x, y) = 0.5 * (x^2 + y^2)."""
        return 0.5 * (coords[:, 0] ** 2 + coords[:, 1] ** 2)

    bcs = [
        DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_rot),
        DirichletBC("p", boundaries=("left",), value=p_rot),
    ]
    u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(u0, "v", np.tile([0.2, 0.2], (geom.n_nodes, 1)))
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, max_iter=25, line_search=True)
    sol = solver.solve(bcs=bcs, u0=u0)
    assert solver.last_info is not None and solver.last_info.converged

    tau_num = dof_mgr.extract_tensor_field(sol, "tau")
    np.testing.assert_allclose(
        tau_num,
        np.broadcast_to(np.eye(2)[None, :, :], tau_num.shape),
        atol=1e-10,
    )
