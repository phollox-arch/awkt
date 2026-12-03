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

"""Tests for reference elements, quadrature rules, geometry, and Gmsh/VTK I/O."""

from __future__ import annotations

import numpy as np
import pytest

from awkt.io import read_gmsh, write_pvd, write_vtu
from awkt.mesh import gauss_lobatto_1d, get_quadrature, get_reference_element
from tests.conftest import make_unit_square_mesh

ALL_ELEMENTS = [
    "line2",
    "line3",
    "tri3",
    "tri6",
    "quad4",
    "quad8",
    "quad9",
    "tet4",
    "tet10",
    "hex8",
    "hex20",
    "hex27",
]


@pytest.mark.parametrize("cell_type", ALL_ELEMENTS)
def test_reference_element_kronecker_pou_and_gradients(cell_type: str) -> None:
    """Verify Kronecker delta, partition of unity, and gradients against finite differences."""
    ref = get_reference_element(cell_type)
    nodes = ref.reference_nodes()
    assert nodes.shape == (ref.n_nodes, ref.ref_dim)

    # Kronecker delta at reference nodes
    N_at_nodes = ref.shape_functions(nodes)
    np.testing.assert_allclose(N_at_nodes, np.eye(ref.n_nodes), atol=1e-12)

    # Interior test points
    if cell_type.startswith(("tri", "tet")):
        xi = np.full((2, ref.ref_dim), 0.15, dtype=np.float64)
        xi[1, 0] = 0.27
    else:
        xi = np.array(
            [
                [0.25 * (d + 1) - 0.5 for d in range(ref.ref_dim)],
                [-0.3 + 0.2 * d for d in range(ref.ref_dim)],
            ],
            dtype=np.float64,
        )

    N_vals = ref.shape_functions(xi)
    np.testing.assert_allclose(N_vals.sum(axis=1), np.ones(xi.shape[0]), atol=1e-12)

    # Gradients vs central finite differences
    dN_exact = ref.shape_gradients(xi)
    eps = 1e-6
    dN_fd = np.zeros_like(dN_exact)
    for d in range(ref.ref_dim):
        step = np.zeros((1, ref.ref_dim), dtype=np.float64)
        step[0, d] = eps
        N_p = ref.shape_functions(xi + step)
        N_m = ref.shape_functions(xi - step)
        dN_fd[:, :, d] = (N_p - N_m) / (2.0 * eps)
    np.testing.assert_allclose(dN_exact, dN_fd, atol=1e-8)


def test_quadrature_exactness_and_gll() -> None:
    """Verify GLL, triangle, and tetrahedron quadrature rules integrate target polynomials."""
    # 1D GLL integrates polynomials up to degree 2*n - 3
    pts, wts = gauss_lobatto_1d(4)  # exact up to deg 5
    np.testing.assert_allclose(np.sum(wts * (pts ** 4)), 2.0 / 5.0, atol=1e-13)
    np.testing.assert_allclose(np.sum(wts * (pts ** 5)), 0.0, atol=1e-13)

    # Triangle order 4 integrates x^2 y^2 -> B(3,3) = 2!2!/6! = 4/720 = 1/180
    q_tri = get_quadrature("tri6", min_order=4)
    x, y = q_tri.points[:, 0], q_tri.points[:, 1]
    integral = np.sum(q_tri.weights * (x ** 2) * (y ** 2))
    np.testing.assert_allclose(integral, 1.0 / 180.0, atol=1e-12)

    # Tet order 4 integrates x^2 y z -> 2!1!1!/7! = 2/5040 = 1/2520
    q_tet = get_quadrature("tet10", min_order=4)
    tx, ty, tz = q_tet.points[:, 0], q_tet.points[:, 1], q_tet.points[:, 2]
    t_int = np.sum(q_tet.weights * (tx ** 2) * ty * tz)
    np.testing.assert_allclose(t_int, 1.0 / 2520.0, atol=1e-12)


def test_gmsh_roundtrip_and_vtu_export(tmp_path) -> None:
    """Verify reading a Gmsh .msh file with physical tags and writing VTU/PVD outputs."""
    import meshio

    msh_path = tmp_path / "sample.msh"
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    cells = [
        ("triangle", np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)),
        ("line", np.array([[0, 1], [2, 3]], dtype=np.int64)),
    ]
    cell_data = {
        "gmsh:physical": [
            np.array([1, 1], dtype=np.int64),
            np.array([10, 11], dtype=np.int64),
        ],
        "gmsh:geometrical": [
            np.array([1, 1], dtype=np.int64),
            np.array([10, 11], dtype=np.int64),
        ],
    }
    field_data = {
        "plate": np.array([1, 2], dtype=np.int64),
        "bottom": np.array([10, 1], dtype=np.int64),
        "top": np.array([11, 1], dtype=np.int64),
    }
    meshio.Mesh(points=points, cells=cells, cell_data=cell_data, field_data=field_data).write(
        str(msh_path), file_format="gmsh22"
    )

    geom = read_gmsh(msh_path)
    assert geom.spatial_dim == 2
    assert geom.topological_dim == 2
    assert geom.resolve_tag("plate", dim=2) == 1
    assert geom.get_nodes_by_tags(["top"], ref_dim=1).tolist() == [2, 3]

    vtu_path = write_vtu(
        tmp_path / "out.vtu",
        geom,
        point_data={"T": np.array([300.0, 310.0, 320.0, 310.0])},
    )
    assert vtu_path.exists()
    pvd_path = write_pvd(tmp_path / "series.pvd", [(0.0, vtu_path)])
    assert pvd_path.exists()
