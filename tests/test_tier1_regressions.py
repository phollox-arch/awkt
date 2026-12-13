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

"""Regression tests for Tier 1 physics, mesh, solver, and high-order element fixes."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg as la

from awkt import (
    Assembler,
    DiffusionForm,
    DirichletBC,
    DOFManager,
    EigenSolver,
    ElementBlock,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,
    LESNavierStokesForm,
    LinearElasticityForm,
    LinearStaticSolver,
    Magnetostatics2DForm,
    MaterialDB,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    RobinBCForm,
    ThermoElasticityForm,
    TransientSolver,
    compute_stress_strain,
    make_wall_distance_callable,
)
from awkt.mesh.reference_elements import get_reference_element
from awkt.weak_forms.em import MU0
from tests.conftest import make_unit_cube_mesh, make_unit_square_mesh

ROOT = Path(__file__).resolve().parents[1]


def _square_with_pin_sharing_domain_tag() -> Geometry:
    """2x2 quad4 mesh plus a 0D point group sharing integer tag 1 with the 2D domain."""
    g = make_unit_square_mesh(2, 2, cell_type="quad4")
    blocks = list(g.blocks) + [
        ElementBlock("point", np.array([[0]], dtype=np.int64), np.array([1], dtype=np.int64))
    ]
    names = dict(g.physical_names)
    names["pin"] = (1, 0)
    return Geometry(coords=g.coords, blocks=blocks, physical_names=names)


# ---------------------------------------------------------------------------
# 1. Exact Wall Distance (2D segments, 3D triangles, high-order walls)
# ---------------------------------------------------------------------------


def test_wall_distance_2d_exact_off_sample_anisotropic() -> None:
    """Off-sample points near a flat 2D wall return exact perpendicular distance."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    d_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom",), min_dist=1e-12)
    pts = np.array([[0.0625, 0.01], [0.3, 0.02], [0.8125, 1e-4]])
    np.testing.assert_allclose(d_fn(pts, 0.0), [0.01, 0.02, 1e-4], rtol=1e-12)


def test_wall_distance_2d_quadratic_line3_wall() -> None:
    """Exact wall distance works on high-order quad9 meshes with line3 wall boundaries."""
    geom = make_unit_square_mesh(3, 2, cell_type="quad9")
    d_fn = make_wall_distance_callable(geom, wall_boundaries=("bottom",), min_dist=1e-12)
    pts = np.array([[0.11, 0.005], [0.73, 0.03]])
    np.testing.assert_allclose(d_fn(pts, 0.0), [0.005, 0.03], rtol=1e-12)


def test_wall_distance_3d_exact_off_sample_triangles() -> None:
    """Off-sample points near a 3D wall face return exact point-to-triangle distance."""
    geom = make_unit_cube_mesh(2, 2, 2, cell_type="hex8")
    d_fn = make_wall_distance_callable(geom, wall_boundaries=("z0",), min_dist=1e-12)
    pts = np.array([[0.13, 0.37, 0.005], [0.61, 0.89, 0.02]])
    np.testing.assert_allclose(d_fn(pts, 0.0), [0.005, 0.02], rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. WALE LES in 2D
# ---------------------------------------------------------------------------


def test_wale_2d_nonzero_eddy_viscosity_and_zero_pure_shear() -> None:
    """WALE gives nonzero nu_t for 2D solenoidal strain/vorticity and zero for pure shear."""
    geom = make_unit_square_mesh(4, 4, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-12)
    wf_w = LESNavierStokesForm("v", "p", domains=("domain",), model="wale", mu=1e-12, stabilization=False)
    wf_l = IncompressibleNavierStokesForm("v", "p", domains=("domain",), mu=1e-12, stabilization=False)
    mdb.assign("domain", wf_w, "fluid")
    mdb.assign("domain", wf_l, "fluid")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm_w = Assembler(geom, dm, mdb, [wf_w])
    asm_l = Assembler(geom, dm, mdb, [wf_l])

    x, y = geom.coords[:, 0], geom.coords[:, 1]

    # Solenoidal 2D field with det(grad v) != 0 -> WALE must be active
    u_strain = np.zeros(dm.n_dofs)
    dm.insert_field(u_strain, "v", np.column_stack((x + 2.0 * y, 3.0 * x - y)))
    diff_strain = asm_w.assemble_residual(u=u_strain) - asm_l.assemble_residual(u=u_strain)
    assert np.linalg.norm(diff_strain) > 1e-6

    # Pure 2D laminar shear v = (y, 0) -> G^2 = 0 -> WALE must vanish
    u_shear = np.zeros(dm.n_dofs)
    dm.insert_field(u_shear, "v", np.column_stack((y, np.zeros_like(y))))
    diff_shear = asm_w.assemble_residual(u=u_shear) - asm_l.assemble_residual(u=u_shear)
    assert np.linalg.norm(diff_shear) < 1e-14


# ---------------------------------------------------------------------------
# 3. 2D Permanent Magnet Polarity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_type", ["quad4", "quad9"])
def test_permanent_magnet_2d_polarity(cell_type: str) -> None:
    """Magnetostatics2DForm produces the physically correct sign for permanent magnet M."""
    M0 = 1.0e5
    geom = make_unit_square_mesh(8, 4, cell_type=cell_type, split_x=True)
    mdb = MaterialDB()
    mdb.define_material("magnet", M=[0.0, M0])
    mdb.define_material("air", mu_r=1.0)
    wf = Magnetostatics2DForm("Az", domains=("left_dom", "right_dom"), mu_r=1.0)
    mdb.assign("left_dom", wf, "magnet")
    mdb.assign("right_dom", wf, "air")
    dm = DOFManager(geom, [Field("Az", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    sol = LinearStaticSolver(asm).solve(bcs=[DirichletBC("Az", boundaries=("left", "right"), value=0.0)])
    Az = dm.extract_field(sol, "Az")
    x = geom.coords[:, 0]
    exact = -(MU0 * M0 / 2.0) * np.minimum(x, 1.0 - x)
    np.testing.assert_allclose(Az, exact, atol=1e-9)


# ---------------------------------------------------------------------------
# 4. Plane-Strain Thermoelastic sigma_zz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_type", ["tri3", "quad4", "quad9"])
def test_plane_strain_thermal_sigma_zz_fully_restrained(cell_type: str) -> None:
    """Fully restrained heated plane-strain plate has hydrostatic stress and zero von Mises."""
    geom = make_unit_square_mesh(2, 2, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("solid", E=200.0, nu=0.3, alpha=1e-4, T_ref=0.0, k=1.0, Q=0.0)
    wf = ThermoElasticityForm("u", "T", domains=("domain",), plane_stress=False)
    mdb.assign("domain", wf, "solid")
    dm = DOFManager(geom, [Field("u", 2), Field("T", 1)])
    sol = np.zeros(dm.n_dofs)
    dm.insert_field(sol, "T", np.full(geom.n_nodes, 50.0))
    res = compute_stress_strain(
        geom, dm, sol, mdb, field_name="u", plane_stress=False, temp_field="T", weak_form=wf
    )
    expected = -200.0 * 1e-4 * 50.0 / (1.0 - 2.0 * 0.3)
    np.testing.assert_allclose(res["stress"][:, 0], expected, atol=1e-9)
    np.testing.assert_allclose(res["stress"][:, 1], expected, atol=1e-9)
    np.testing.assert_allclose(res["von_mises"], 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 5. Physical Tag Dimension Collision
# ---------------------------------------------------------------------------


def test_point_tag_does_not_leak_to_same_numbered_volume() -> None:
    """Named 0D point tag sharing ID 1 with 2D domain matches only node 0."""
    geom = _square_with_pin_sharing_domain_tag()
    assert geom.get_nodes_by_tags(["pin"]).tolist() == [0]

    dm = DOFManager(geom, [Field("T", 1)])
    d_dofs, _vals, _free = dm.collect_dirichlet([DirichletBC("T", boundaries=("pin",), value=0.0)])
    assert d_dofs.tolist() == [int(dm.node_dofs["T"][0, 0])]


def test_integer_volume_tag_rejected_for_boundary_form() -> None:
    """NeumannFluxForm with an integer tag belonging only to the volume raises ValueError."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    wf = NeumannFluxForm("T", domains=(1,), flux=1.0)
    dm = DOFManager(geom, [Field("T", 1)])
    with pytest.raises(ValueError, match="no matching elements"):
        Assembler(geom, dm, mdb, [wf])


def test_material_db_resolve_respects_ref_dim() -> None:
    """MaterialDB.resolve filters physical names by ref_dim when tags collide across dimensions."""
    geom = _square_with_pin_sharing_domain_tag()
    mdb = MaterialDB()
    mdb.define_material("dom_mat", k=5.0)
    mdb.define_material("pin_mat", k=99.0)
    mdb.assign("domain", "*", "dom_mat")
    mdb.assign("pin", "*", "pin_mat")

    assert mdb.resolve(1, "diff", geometry=geom, ref_dim=2).name == "dom_mat"
    assert mdb.resolve(1, "diff", geometry=geom, ref_dim=0).name == "pin_mat"


# ---------------------------------------------------------------------------
# 6. RobinBCForm default u_inf=None reads MaterialDB
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell_type", ["quad4", "quad9"])
def test_robin_reads_u_inf_from_material_db(cell_type: str) -> None:
    """RobinBCForm reads u_inf from MaterialDB when not passed inline."""
    k_val, h_val, T_left, T_inf = 2.0, 4.0, 100.0, 20.0
    geom = make_unit_square_mesh(6, 2, cell_type=cell_type)
    mdb = MaterialDB()
    mdb.define_material("slab", k=k_val, Q=0.0)
    mdb.define_material("film", h=h_val, u_inf=T_inf)
    wf_d = DiffusionForm("T", domains=("domain",))
    wf_r = RobinBCForm("T", domains=("right",))
    wf_n = NeumannFluxForm("T", domains=("bottom", "top"), flux=0.0)
    mdb.assign("domain", wf_d, "slab")
    mdb.assign("right", wf_r, "film")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf_d, wf_r, wf_n])
    sol = LinearStaticSolver(asm).solve(bcs=[DirichletBC("T", boundaries=("left",), value=T_left)])
    slope = -(T_left - T_inf) * h_val / (k_val + h_val)
    np.testing.assert_allclose(dm.extract_field(sol, "T"), T_left + slope * geom.coords[:, 0], atol=1e-9)


# ---------------------------------------------------------------------------
# 7. LSIC rho-scaling invariance
# ---------------------------------------------------------------------------


def test_navier_stokes_lsic_invariant_to_rho_scaling() -> None:
    """Scaling (rho, mu, p) by 1000 leaves velocity and p/rho invariant with LSIC active."""
    re = 20.0
    lam = 0.5 * re - np.sqrt(0.25 * re * re + 4.0 * np.pi * np.pi)

    def _solve(rho: float):
        mu = rho / re
        geom = make_unit_square_mesh(10, 10, cell_type="quad4")
        mdb = MaterialDB()
        mdb.define_material("fluid", rho=rho, mu=mu)
        wf = IncompressibleNavierStokesForm("v", "p", domains=("domain",), stabilization=True)
        mdb.assign("domain", wf, "fluid")
        dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
        asm = Assembler(geom, dm, mdb, [wf])

        def v_k(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
            e = np.exp(lam * c[:, 0])
            return np.column_stack(
                (1.0 - e * np.cos(2.0 * np.pi * c[:, 1]), lam / (2.0 * np.pi) * e * np.sin(2.0 * np.pi * c[:, 1]))
            )

        def p_k(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
            return rho * 0.5 * (1.0 - np.exp(2.0 * lam * c[:, 0]))

        bcs = [
            DirichletBC("v", boundaries=("left", "right", "bottom", "top"), value=v_k),
            DirichletBC("p", boundaries=("left",), value=p_k),
        ]
        solver = NewtonRaphsonSolver(asm, rtol=1e-12, atol=1e-12, max_iter=40, verbose=False)
        sol = solver.solve(bcs=bcs)
        assert solver.last_info is not None and solver.last_info.converged
        return dm.extract_field(sol, "v"), dm.extract_field(sol, "p") / rho

    v1, p1 = _solve(1.0)
    v2, p2 = _solve(1000.0)
    np.testing.assert_allclose(v2, v1, atol=1e-7)
    np.testing.assert_allclose(p2, p1, atol=1e-7)


# ---------------------------------------------------------------------------
# 8. Symmetric SciPyBackend.solve_eigen consistency
# ---------------------------------------------------------------------------


def test_symmetric_eigen_dense_honors_sigma_and_sparse_none_returns_smallest() -> None:
    """Dense symmetric branch honors sigma; sparse symmetric branch with sigma=None returns smallest."""
    # Dense path: 5x5 quad9 -> 81 free DOFs <= 128
    geom_small = make_unit_square_mesh(5, 5, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("unit", k=1.0, rho=1.0, cp=1.0)
    wf = DiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "unit")
    dm_s = DOFManager(geom_small, [Field("u", 1)])
    asm_s = Assembler(geom_small, dm_s, mdb, [wf])
    bcs = [DirichletBC("u", boundaries=("left", "right", "bottom", "top"), value=0.0)]

    _d, _v, free = dm_s.collect_dirichlet(bcs)
    K = asm_s.assemble_jacobian()[free, :][:, free].toarray()
    M = asm_s.assemble_mass()[free, :][:, free].toarray()
    lam = la.eigh(K, M, eigvals_only=True)
    sigma = 100.0
    expected = np.sort(lam[np.argsort(np.abs(lam - sigma))[:4]])

    evals, _modes = EigenSolver(asm_s).solve(n_modes=4, bcs=bcs, sigma=sigma)
    np.testing.assert_allclose(np.sort(np.real(evals)), expected, rtol=1e-6)

    # Sparse path: 14x14 quad4 -> 169 free DOFs > 128, sigma=None must return smallest (~2*pi^2 = 19.74)
    geom_large = make_unit_square_mesh(14, 14, cell_type="quad4")
    dm_l = DOFManager(geom_large, [Field("u", 1)])
    asm_l = Assembler(geom_large, dm_l, mdb, [wf])
    evals_l, _ = EigenSolver(asm_l).solve(n_modes=3, bcs=bcs, sigma=None)
    assert np.real(evals_l[0]) == pytest.approx(2.0 * np.pi**2, rel=0.05)


# ---------------------------------------------------------------------------
# 9. Newton tiny-SI atol guard, Transient ceil, and scipy>=1.12
# ---------------------------------------------------------------------------


def test_newton_does_not_false_converge_on_tiny_si_residual() -> None:
    """Nonlinear diffusion with k = 1e-12*(1+T) must not declare convergence at iter 0."""
    geom = make_unit_square_mesh(12, 2, cell_type="quad9")
    mdb = MaterialDB()
    mdb.define_material("nl", k=lambda T: 1e-12 * (1.0 + T), dk_dT=1e-12, Q=0.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "nl")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [
        DirichletBC("T", boundaries=("left",), value=0.0),
        DirichletBC("T", boundaries=("right",), value=1.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, verbose=False)
    sol = solver.solve(bcs=bcs)
    assert solver.last_info is not None and solver.last_info.converged
    assert solver.last_info.iterations > 0
    T_num = dm.extract_field(sol, "T")
    np.testing.assert_allclose(T_num, np.sqrt(1.0 + 3.0 * geom.coords[:, 0]) - 1.0, atol=1e-5)


def test_transient_ceil_no_spurious_extra_step() -> None:
    """t_end=0.07 with dt=0.01 must execute 7 steps of 0.01, not 8 steps of 0.00875."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4")
    mdb = MaterialDB()
    mdb.define_material("m", k=1.0, rho=1.0, cp=1.0, Q=0.0)
    wf = DiffusionForm("T", domains=("domain",))
    mdb.assign("domain", wf, "m")
    dm = DOFManager(geom, [Field("T", 1)])
    asm = Assembler(geom, dm, mdb, [wf])
    bcs = [DirichletBC("T", boundaries=("left", "right"), value=0.0)]
    times, _snaps = TransientSolver(asm, theta=1.0, nonlinear=False, verbose=False).solve(
        np.zeros(dm.n_dofs), t_end=0.07, dt=0.01, bcs=bcs
    )
    assert len(times) == 8  # t0 + 7 steps
    np.testing.assert_allclose(np.diff(times), 0.01, atol=1e-14)


def test_pyproject_scipy_minimum_supports_rtol() -> None:
    """Declared minimum SciPy version in pyproject.toml is >= 1.12 (required for rtol=)."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'"scipy>=([0-9]+)\.([0-9]+)', text)
    assert m is not None
    assert (int(m.group(1)), int(m.group(2))) >= (1, 12)


# ---------------------------------------------------------------------------
# 10. High-Order Element Patch Tests (tri6, quad8, quad9, tet10, hex20, hex27)
# ---------------------------------------------------------------------------


def _make_two_element_high_order_mesh(cell_type: str) -> Geometry:
    """Build a 2-element mesh sharing an interior face so interior DOFs are free for quad8/tet10/hex20/hex27."""
    ref = get_reference_element(cell_type)
    ref_nodes = ref.reference_nodes()
    if cell_type in ("quad8", "quad9", "hex20", "hex27"):
        c0 = 0.5 * (ref_nodes + 1.0)
        c1 = c0.copy()
        c1[:, 0] += 1.0
    else:
        # Mirror tet10 across x=0 plane -> two tets sharing face x=0
        c0 = ref_nodes.copy()
        c1 = c0.copy()
        c1[:, 0] = -c1[:, 0]
        # Flip orientation so detJ > 0 by swapping vertices 1 and 2 (and corresponding edge midpoints)
        perm = [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]
        c1 = c1[perm]

    # Merge coincident nodes
    all_pts = np.vstack([c0, c1])
    rounded = np.round(all_pts, decimals=12)
    unique_coords: list[np.ndarray] = []
    index_map: dict[tuple[float, ...], int] = {}
    node_ids = np.empty(all_pts.shape[0], dtype=np.int64)
    for idx, pt in enumerate(rounded):
        key = tuple(float(v) for v in pt)
        if key not in index_map:
            index_map[key] = len(unique_coords)
            unique_coords.append(all_pts[idx])
        node_ids[idx] = index_map[key]

    n_per = c0.shape[0]
    conn = np.vstack([node_ids[:n_per], node_ids[n_per:]]).astype(np.int64)
    coords = np.asarray(unique_coords, dtype=np.float64)
    if cell_type in ("quad8", "quad9", "hex20", "hex27"):
        bnd_mask = (
            np.isclose(coords[:, 0], 0.0)
            | np.isclose(coords[:, 0], 2.0)
            | np.isclose(coords[:, 1], 0.0)
            | np.isclose(coords[:, 1], 1.0)
        )
        if ref.ref_dim == 3:
            bnd_mask |= np.isclose(coords[:, 2], 0.0) | np.isclose(coords[:, 2], 1.0)
    else:
        # Keep all exterior nodes fixed except the shared-face edge midpoint (0, 0.5, 0)
        bnd_mask = ~(
            np.isclose(coords[:, 0], 0.0)
            & np.isclose(coords[:, 1], 0.5)
            & np.isclose(coords[:, 2], 0.0)
        )

    bnd_ids = np.flatnonzero(bnd_mask).astype(np.int64)
    vol_blk = ElementBlock(cell_type, conn, np.ones(2, dtype=np.int64))
    pt_blk = ElementBlock("point", bnd_ids[:, None], np.full(bnd_ids.size, 10, dtype=np.int64))
    return Geometry(
        coords=coords,
        blocks=[vol_blk, pt_blk],
        physical_names={"domain": (1, ref.ref_dim), "bnd": (10, 0)},
    )


@pytest.mark.parametrize("cell_type", ["tri6", "quad8", "quad9"])
def test_high_order_2d_quadratic_diffusion_exact(cell_type: str) -> None:
    """2D quadratic elements reproduce u(x,y) = x^2 + 2*y^2 exactly (Q = -6)."""
    if cell_type == "quad8":
        geom = _make_two_element_high_order_mesh("quad8")
        bnd_names = ("bnd",)
    else:
        geom = make_unit_square_mesh(3, 3, cell_type=cell_type)
        bnd_names = ("left", "right", "bottom", "top")
    mdb = MaterialDB()
    mdb.define_material("mat", k=1.0, Q=-6.0)
    wf = DiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "mat")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    def u_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return c[:, 0] ** 2 + 2.0 * c[:, 1] ** 2

    bcs = [DirichletBC("u", boundaries=bnd_names, value=u_ex)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    np.testing.assert_allclose(dm.extract_field(sol, "u"), u_ex(geom.coords), atol=1e-11)


@pytest.mark.parametrize("cell_type", ["tet10", "hex20", "hex27"])
def test_high_order_3d_quadratic_diffusion_exact(cell_type: str) -> None:
    """3D quadratic elements reproduce u(x,y,z) = x^2 + y^2 + z^2 exactly (Q = -6)."""
    geom = _make_two_element_high_order_mesh(cell_type)
    mdb = MaterialDB()
    mdb.define_material("mat", k=1.0, Q=-6.0)
    wf = DiffusionForm("u", domains=("domain",))
    mdb.assign("domain", wf, "mat")
    dm = DOFManager(geom, [Field("u", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    def u_ex(c: np.ndarray, _t: float = 0.0) -> np.ndarray:
        return c[:, 0] ** 2 + c[:, 1] ** 2 + c[:, 2] ** 2

    bcs = [DirichletBC("u", boundaries=("bnd",), value=u_ex)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    np.testing.assert_allclose(dm.extract_field(sol, "u"), u_ex(geom.coords), atol=1e-10)
