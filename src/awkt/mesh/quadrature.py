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

"""Quadrature rules for reference elements (Gauss-Legendre, GLL, Triangle, Tetrahedron)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QuadratureRule:
    """Numerical quadrature rule on a reference element.

    Attributes:
        points: Quadrature coordinates in reference space, shape ``(n_qp, ref_dim)``.
        weights: Quadrature weights, shape ``(n_qp,)``.
        order: Polynomial degree integrated exactly by this rule.
    """

    points: NDArray[np.float64]
    weights: NDArray[np.float64]
    order: int

    @property
    def n_points(self) -> int:
        """Number of quadrature points in this rule."""
        return int(self.weights.shape[0])


def gauss_legendre_1d(n_pts: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return 1D Gauss-Legendre points and weights on [-1, 1]."""
    if n_pts < 1:
        raise ValueError(f"n_pts must be >= 1, got {n_pts}")
    pts, wts = np.polynomial.legendre.leggauss(n_pts)
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


def gauss_lobatto_1d(n_pts: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return 1D Gauss-Lobatto-Legendre (GLL) points and weights on [-1, 1].

    Included to support future spectral element discretizations.
    """
    if n_pts < 2:
        raise ValueError(f"GLL requires at least 2 points, got {n_pts}")
    if n_pts == 2:
        return np.array([-1.0, 1.0], dtype=np.float64), np.array([1.0, 1.0], dtype=np.float64)

    # Interior GLL nodes are roots of L'_{n-1}(x)
    n = n_pts - 1
    leg_coeffs = np.zeros(n + 1, dtype=np.float64)
    leg_coeffs[-1] = 1.0
    dleg = np.polynomial.legendre.legder(leg_coeffs)
    roots = np.real_if_close(np.polynomial.legendre.legroots(dleg), tol=1e5)
    interior = np.sort(np.asarray(roots, dtype=np.float64))
    pts = np.concatenate(([-1.0], interior, [1.0]))
    leg_vals = np.polynomial.legendre.legval(pts, leg_coeffs)
    wts = 2.0 / (n * (n + 1) * (leg_vals ** 2))
    return pts.astype(np.float64), wts.astype(np.float64)


def _tensor_product_quadrature(
    pts_1d: NDArray[np.float64],
    wts_1d: NDArray[np.float64],
    dim: int,
    order: int,
) -> QuadratureRule:
    """Build a dim-dimensional tensor-product quadrature rule from a 1D rule."""
    if dim == 1:
        return QuadratureRule(points=pts_1d[:, None].copy(), weights=wts_1d.copy(), order=order)
    grids = np.meshgrid(*([pts_1d] * dim), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=1).astype(np.float64)
    w_grids = np.meshgrid(*([wts_1d] * dim), indexing="ij")
    wts = np.ones_like(w_grids[0], dtype=np.float64)
    for wg in w_grids:
        wts *= wg
    return QuadratureRule(points=pts, weights=wts.ravel().astype(np.float64), order=order)


def _triangle_quadrature(min_order: int) -> QuadratureRule:
    """Symmetric positive-weight quadrature rules on the reference triangle (area = 0.5)."""
    if min_order <= 1:
        pts = np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        wts = np.array([0.5], dtype=np.float64)
        return QuadratureRule(points=pts, weights=wts, order=1)

    if min_order <= 2:
        pts = np.array(
            [
                [1.0 / 6.0, 1.0 / 6.0],
                [2.0 / 3.0, 1.0 / 6.0],
                [1.0 / 6.0, 2.0 / 3.0],
            ],
            dtype=np.float64,
        )
        wts = np.full(3, 1.0 / 6.0, dtype=np.float64)
        return QuadratureRule(points=pts, weights=wts, order=2)

    if min_order <= 4:
        # 6-point Dunavant rule (degree 4, all positive weights)
        a1 = 0.816847572980459
        b1 = 0.091576213509771
        w1 = 0.109951743655322 * 0.5
        a2 = 0.108103018168070
        b2 = 0.445948490915965
        w2 = 0.223381589678011 * 0.5
        pts = np.array(
            [
                [b1, b1],
                [a1, b1],
                [b1, a1],
                [b2, b2],
                [a2, b2],
                [b2, a2],
            ],
            dtype=np.float64,
        )
        wts = np.array([w1, w1, w1, w2, w2, w2], dtype=np.float64)
        return QuadratureRule(points=pts, weights=wts, order=4)

    if min_order > 5:
        raise ValueError(
            f"Triangular simplex quadrature is implemented up to order 5, got min_order={min_order}."
        )
    # 7-point Radon/Dunavant rule (degree 5, all positive weights)
    a1 = 0.059715871789770
    b1 = 0.470142064105115
    w1 = 0.132394152788506 * 0.5
    a2 = 0.797426985353087
    b2 = 0.101286507323456
    w2 = 0.125939180544827 * 0.5
    w0 = 0.225 * 0.5
    pts = np.array(
        [
            [1.0 / 3.0, 1.0 / 3.0],
            [a1, b1],
            [b1, a1],
            [b1, b1],
            [b2, b2],
            [a2, b2],
            [b2, a2],
        ],
        dtype=np.float64,
    )
    wts = np.array([w0, w1, w1, w1, w2, w2, w2], dtype=np.float64)
    return QuadratureRule(points=pts, weights=wts, order=5)


def _tet_quadrature(min_order: int) -> QuadratureRule:
    """Symmetric positive-weight quadrature rules on the reference tetrahedron (volume = 1/6)."""
    if min_order <= 1:
        pts = np.array([[0.25, 0.25, 0.25]], dtype=np.float64)
        wts = np.array([1.0 / 6.0], dtype=np.float64)
        return QuadratureRule(points=pts, weights=wts, order=1)

    if min_order <= 2:
        a = 0.5854101966249685
        b = 0.1381966011250105
        pts = np.array(
            [
                [b, b, b],
                [a, b, b],
                [b, a, b],
                [b, b, a],
            ],
            dtype=np.float64,
        )
        wts = np.full(4, 1.0 / 24.0, dtype=np.float64)
        return QuadratureRule(points=pts, weights=wts, order=2)

    if min_order > 5:
        raise ValueError(
            f"Tetrahedral simplex quadrature is implemented up to order 5, got min_order={min_order}."
        )
    # Strictly interior 14-point positive-weight symmetric rule (exact to degree 5, Shunn-Ham / Yu)
    # Orbit A (4 pts): (a, a, a, 1-3a)
    aA = 0.3108859192633006
    bA = 1.0 - 3.0 * aA
    wA = 0.018781320953002642
    # Orbit B (4 pts): (c, c, c, 1-3c)
    aB = 0.09273525031089123
    bB = 1.0 - 3.0 * aB
    wB = 0.012248840519393658
    # Orbit C (6 pts): (d, d, 0.5-d, 0.5-d)
    dC = 0.04550370412564965
    eC = 0.5 - dC
    wC = 0.007091003462846911
    pts = np.array(
        [
            [aA, aA, aA],
            [bA, aA, aA],
            [aA, bA, aA],
            [aA, aA, bA],
            [aB, aB, aB],
            [bB, aB, aB],
            [aB, bB, aB],
            [aB, aB, bB],
            [dC, dC, eC],
            [dC, eC, dC],
            [eC, dC, dC],
            [eC, eC, dC],
            [eC, dC, eC],
            [dC, eC, eC],
        ],
        dtype=np.float64,
    )
    wts = np.array([wA] * 4 + [wB] * 4 + [wC] * 6, dtype=np.float64)
    return QuadratureRule(points=pts, weights=wts, order=5)


def get_quadrature(cell_type: str, min_order: int = 2) -> QuadratureRule:
    """Return a quadrature rule of at least ``min_order`` for ``cell_type``."""
    ctype = cell_type.lower()
    if ctype == "point":
        return QuadratureRule(
            points=np.zeros((1, 0), dtype=np.float64),
            weights=np.ones(1, dtype=np.float64),
            order=0,
        )
    if ctype in ("line2", "line3"):
        n1d = max(1, (min_order + 2) // 2)
        pts, wts = gauss_legendre_1d(n1d)
        return _tensor_product_quadrature(pts, wts, dim=1, order=2 * n1d - 1)
    if ctype in ("quad4", "quad8", "quad9"):
        n1d = max(1, (min_order + 2) // 2)
        pts, wts = gauss_legendre_1d(n1d)
        return _tensor_product_quadrature(pts, wts, dim=2, order=2 * n1d - 1)
    if ctype in ("hex8", "hex20", "hex27"):
        n1d = max(1, (min_order + 2) // 2)
        pts, wts = gauss_legendre_1d(n1d)
        return _tensor_product_quadrature(pts, wts, dim=3, order=2 * n1d - 1)
    if ctype in ("tri3", "tri6"):
        return _triangle_quadrature(min_order)
    if ctype in ("tet4", "tet10"):
        return _tet_quadrature(min_order)
    raise ValueError(f"No quadrature rule registered for cell_type '{cell_type}'.")
