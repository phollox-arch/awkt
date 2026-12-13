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

"""Reference finite elements and shape function evaluations.

Supports 1D, 2D, and 3D linear and quadratic Lagrange elements using VTK/meshio
node ordering, behind a general ``ReferenceElement`` interface designed to
accommodate future spectral (GLL) elements.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Tuple
import numpy as np
from numpy.typing import NDArray


class ReferenceElement(ABC):
    """Abstract base class for a reference finite element."""

    cell_type: str
    ref_dim: int
    n_nodes: int
    polynomial_order: int
    default_quadrature_order: int

    @abstractmethod
    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate shape functions at reference coordinates ``xi`` of shape ``(n_qp, ref_dim)``.

        Returns:
            Array of shape ``(n_qp, n_nodes)``.
        """

    @abstractmethod
    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate reference gradients dN/dxi at ``xi`` of shape ``(n_qp, ref_dim)``.

        Returns:
            Array of shape ``(n_qp, n_nodes, ref_dim)``.
        """

    @abstractmethod
    def reference_nodes(self) -> NDArray[np.float64]:
        """Return reference node coordinates of shape ``(n_nodes, ref_dim)``."""

    def shape_hessians(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate reference second derivatives ``d^2 N_a / (d xi_m d xi_n)`` of shape ``(n_qp, n_nodes, ref_dim, ref_dim)``.

        Uses central differences on ``shape_gradients`` (exact to machine precision
        for all linear and quadratic polynomial bases).
        """
        xi_arr = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        n_qp = xi_arr.shape[0]
        r = self.ref_dim
        hess = np.zeros((n_qp, self.n_nodes, r, r), dtype=np.float64)
        if r == 0:
            return hess
        eps = 1e-5
        for n in range(r):
            xi_p = xi_arr.copy()
            xi_m = xi_arr.copy()
            xi_p[:, n] += eps
            xi_m[:, n] -= eps
            hess[:, :, :, n] = (self.shape_gradients(xi_p) - self.shape_gradients(xi_m)) / (2.0 * eps)
        return hess


def _lagrange_1d_linear(r: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1D linear Lagrange basis on [-1, 1] ordered [-1, +1]."""
    val = np.stack((0.5 * (1.0 - r), 0.5 * (1.0 + r)), axis=-1)
    grad = np.empty((r.shape[0], 2), dtype=np.float64)
    grad[:, 0] = -0.5
    grad[:, 1] = 0.5
    return val, grad


def _lagrange_1d_quadratic(r: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """1D quadratic Lagrange basis on [-1, 1] ordered [-1, +1, 0] (VTK/meshio line3)."""
    val = np.stack((0.5 * r * (r - 1.0), 0.5 * r * (r + 1.0), 1.0 - r * r), axis=-1)
    grad = np.stack((r - 0.5, r + 0.5, -2.0 * r), axis=-1)
    return val, grad


class TensorProductLagrangeElement(ReferenceElement):
    """Tensor-product Lagrange element on [-1, 1]^d (line2/3, quad4/9, hex8/27)."""

    def __init__(
        self,
        cell_type: str,
        ref_dim: int,
        polynomial_order: int,
        node_tuples: Tuple[Tuple[int, ...], ...],
        ref_coords_1d: NDArray[np.float64],
    ) -> None:
        """Initialize a tensor-product Lagrange reference element from 1D index tuples."""
        self.cell_type = cell_type
        self.ref_dim = ref_dim
        self.polynomial_order = polynomial_order
        self.n_nodes = len(node_tuples)
        self.default_quadrature_order = 2 * polynomial_order
        self._node_tuples = np.asarray(node_tuples, dtype=np.int64)
        self._ref_coords_1d = ref_coords_1d

    def _eval_1d(self, r: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate 1D basis values and derivatives for the element's polynomial order."""
        if self.polynomial_order == 1:
            return _lagrange_1d_linear(r)
        if self.polynomial_order == 2:
            return _lagrange_1d_quadratic(r)
        raise NotImplementedError(f"Order {self.polynomial_order} 1D basis not implemented.")

    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate tensor-product shape functions at ``xi`` of shape ``(n_qp, ref_dim)``."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        vals_per_dim = [self._eval_1d(xi[:, d])[0] for d in range(self.ref_dim)]
        n_qp = xi.shape[0]
        N = np.ones((n_qp, self.n_nodes), dtype=np.float64)
        for d in range(self.ref_dim):
            N *= vals_per_dim[d][:, self._node_tuples[:, d]]
        return N

    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate tensor-product reference gradients dN/dxi at ``xi``."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        evals = [self._eval_1d(xi[:, d]) for d in range(self.ref_dim)]
        n_qp = xi.shape[0]
        dN = np.ones((n_qp, self.n_nodes, self.ref_dim), dtype=np.float64)
        # Differentiate along grad_dim while multiplying values along all other axes
        for grad_dim in range(self.ref_dim):
            for d in range(self.ref_dim):
                idx = self._node_tuples[:, d]
                factor = evals[d][1][:, idx] if d == grad_dim else evals[d][0][:, idx]
                dN[:, :, grad_dim] *= factor
        return dN

    def reference_nodes(self) -> NDArray[np.float64]:
        """Return reference node coordinates in VTK/meshio ordering."""
        return self._ref_coords_1d[self._node_tuples]


class SerendipityQuad8(ReferenceElement):
    """8-node quadratic serendipity quadrilateral on [-1, 1]^2."""

    cell_type = "quad8"
    ref_dim = 2
    n_nodes = 8
    polynomial_order = 2
    default_quadrature_order = 4

    _CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    _MIDS = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)

    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate 8-node serendipity shape functions at ``xi`` of shape ``(n_qp, 2)``."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        r, s = xi[:, 0], xi[:, 1]
        N = np.empty((xi.shape[0], 8), dtype=np.float64)
        for a in range(4):
            ra, sa = self._CORNERS[a]
            N[:, a] = 0.25 * (1.0 + ra * r) * (1.0 + sa * s) * (ra * r + sa * s - 1.0)
        N[:, 4] = 0.5 * (1.0 - r * r) * (1.0 - s)
        N[:, 5] = 0.5 * (1.0 + r) * (1.0 - s * s)
        N[:, 6] = 0.5 * (1.0 - r * r) * (1.0 + s)
        N[:, 7] = 0.5 * (1.0 - r) * (1.0 - s * s)
        return N

    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate 8-node serendipity reference gradients dN/dxi."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        r, s = xi[:, 0], xi[:, 1]
        dN = np.empty((xi.shape[0], 8, 2), dtype=np.float64)
        for a in range(4):
            ra, sa = self._CORNERS[a]
            dN[:, a, 0] = 0.25 * ra * (1.0 + sa * s) * (2.0 * ra * r + sa * s)
            dN[:, a, 1] = 0.25 * sa * (1.0 + ra * r) * (ra * r + 2.0 * sa * s)
        dN[:, 4, 0] = -r * (1.0 - s)
        dN[:, 4, 1] = -0.5 * (1.0 - r * r)
        dN[:, 5, 0] = 0.5 * (1.0 - s * s)
        dN[:, 5, 1] = -(1.0 + r) * s
        dN[:, 6, 0] = -r * (1.0 + s)
        dN[:, 6, 1] = 0.5 * (1.0 - r * r)
        dN[:, 7, 0] = -0.5 * (1.0 - s * s)
        dN[:, 7, 1] = -(1.0 - r) * s
        return dN

    def reference_nodes(self) -> NDArray[np.float64]:
        """Return corner followed by mid-edge reference node coordinates."""
        return np.vstack((self._CORNERS, self._MIDS))


class SerendipityHex20(ReferenceElement):
    """20-node quadratic serendipity hexahedron on [-1, 1]^3."""

    cell_type = "hex20"
    ref_dim = 3
    n_nodes = 20
    polynomial_order = 2
    default_quadrature_order = 4

    _CORNERS = np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    _MIDS = np.array(
        [
            [0.0, -1.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 1.0, -1.0],
            [-1.0, 0.0, -1.0],
            [0.0, -1.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate 20-node serendipity hexahedron shape functions at ``xi``."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
        N = np.empty((xi.shape[0], 20), dtype=np.float64)
        for a in range(8):
            ra, sa, ta = self._CORNERS[a]
            N[:, a] = 0.125 * (1.0 + ra * r) * (1.0 + sa * s) * (1.0 + ta * t) * (ra * r + sa * s + ta * t - 2.0)
        for idx in range(12):
            ra, sa, ta = self._MIDS[idx]
            a = 8 + idx
            if ra == 0.0:
                N[:, a] = 0.25 * (1.0 - r * r) * (1.0 + sa * s) * (1.0 + ta * t)
            elif sa == 0.0:
                N[:, a] = 0.25 * (1.0 + ra * r) * (1.0 - s * s) * (1.0 + ta * t)
            else:
                N[:, a] = 0.25 * (1.0 + ra * r) * (1.0 + sa * s) * (1.0 - t * t)
        return N

    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate 20-node serendipity reference gradients dN/dxi."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        r, s, t = xi[:, 0], xi[:, 1], xi[:, 2]
        dN = np.empty((xi.shape[0], 20, 3), dtype=np.float64)
        for a in range(8):
            ra, sa, ta = self._CORNERS[a]
            u = ra * r
            v = sa * s
            w = ta * t
            dN[:, a, 0] = 0.125 * ra * (1.0 + v) * (1.0 + w) * (2.0 * u + v + w - 1.0)
            dN[:, a, 1] = 0.125 * sa * (1.0 + u) * (1.0 + w) * (u + 2.0 * v + w - 1.0)
            dN[:, a, 2] = 0.125 * ta * (1.0 + u) * (1.0 + v) * (u + v + 2.0 * w - 1.0)
        for idx in range(12):
            ra, sa, ta = self._MIDS[idx]
            a = 8 + idx
            if ra == 0.0:
                dN[:, a, 0] = -0.5 * r * (1.0 + sa * s) * (1.0 + ta * t)
                dN[:, a, 1] = 0.25 * (1.0 - r * r) * sa * (1.0 + ta * t)
                dN[:, a, 2] = 0.25 * (1.0 - r * r) * (1.0 + sa * s) * ta
            elif sa == 0.0:
                dN[:, a, 0] = 0.25 * ra * (1.0 - s * s) * (1.0 + ta * t)
                dN[:, a, 1] = -0.5 * s * (1.0 + ra * r) * (1.0 + ta * t)
                dN[:, a, 2] = 0.25 * (1.0 + ra * r) * (1.0 - s * s) * ta
            else:
                dN[:, a, 0] = 0.25 * ra * (1.0 + sa * s) * (1.0 - t * t)
                dN[:, a, 1] = 0.25 * (1.0 + ra * r) * sa * (1.0 - t * t)
                dN[:, a, 2] = -0.5 * t * (1.0 + ra * r) * (1.0 + sa * s)
        return dN

    def reference_nodes(self) -> NDArray[np.float64]:
        """Return corner followed by mid-edge reference coordinates."""
        return np.vstack((self._CORNERS, self._MIDS))


class SimplexLagrangeElement(ReferenceElement):
    """Linear and quadratic Lagrange elements on triangles (tri3/tri6) and tetrahedra (tet4/tet10)."""

    def __init__(self, ref_dim: int, polynomial_order: int) -> None:
        """Initialize a simplex Lagrange reference element (order 1 or 2)."""
        if ref_dim not in (2, 3) or polynomial_order not in (1, 2):
            raise ValueError(f"Unsupported simplex dim={ref_dim}, order={polynomial_order}")
        self.ref_dim = ref_dim
        self.polynomial_order = polynomial_order
        if ref_dim == 2:
            self.cell_type = "tri3" if polynomial_order == 1 else "tri6"
            self.n_nodes = 3 if polynomial_order == 1 else 6
            self._edges = ((0, 1), (1, 2), (2, 0))
        else:
            self.cell_type = "tet4" if polynomial_order == 1 else "tet10"
            self.n_nodes = 4 if polynomial_order == 1 else 10
            # VTK/meshio tetra10 edge order (note: Gmsh native order is remapped by meshio)
            self._edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        self.default_quadrature_order = 2 * polynomial_order

    def _barycentric(self, xi: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return barycentric coords (n_qp, d+1) and their gradients wrt xi (d+1, d)."""
        n_qp = xi.shape[0]
        d = self.ref_dim
        lam = np.empty((n_qp, d + 1), dtype=np.float64)
        lam[:, 0] = 1.0 - np.sum(xi, axis=1)
        lam[:, 1:] = xi

        dlam = np.zeros((d + 1, d), dtype=np.float64)
        dlam[0, :] = -1.0
        for k in range(d):
            dlam[k + 1, k] = 1.0
        return lam, dlam

    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate simplex Lagrange shape functions at ``xi``."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        lam, _ = self._barycentric(xi)
        if self.polynomial_order == 1:
            return lam
        n_vert = self.ref_dim + 1
        N = np.empty((xi.shape[0], self.n_nodes), dtype=np.float64)
        N[:, :n_vert] = lam * (2.0 * lam - 1.0)
        for idx, (i, j) in enumerate(self._edges):
            N[:, n_vert + idx] = 4.0 * lam[:, i] * lam[:, j]
        return N

    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate simplex reference gradients dN/dxi via barycentric chain rule."""
        xi = np.atleast_2d(np.asarray(xi, dtype=np.float64))
        lam, dlam = self._barycentric(xi)
        n_vert = self.ref_dim + 1
        if self.polynomial_order == 1:
            return np.broadcast_to(dlam[None, :, :], (xi.shape[0], n_vert, self.ref_dim)).copy()
        dN = np.empty((xi.shape[0], self.n_nodes, self.ref_dim), dtype=np.float64)
        for v in range(n_vert):
            factor = (4.0 * lam[:, v] - 1.0)[:, None]
            dN[:, v, :] = factor * dlam[v, :][None, :]
        for idx, (i, j) in enumerate(self._edges):
            dN[:, n_vert + idx, :] = (
                4.0 * lam[:, i][:, None] * dlam[j, :][None, :]
                + 4.0 * lam[:, j][:, None] * dlam[i, :][None, :]
            )
        return dN

    def reference_nodes(self) -> NDArray[np.float64]:
        """Return vertex and (for quadratic) edge-midpoint reference coordinates."""
        verts = np.vstack((np.zeros((1, self.ref_dim), dtype=np.float64), np.eye(self.ref_dim, dtype=np.float64)))
        if self.polynomial_order == 1:
            return verts
        mids = np.array([0.5 * (verts[i] + verts[j]) for i, j in self._edges], dtype=np.float64)
        return np.vstack((verts, mids))


class PointElement(ReferenceElement):
    """0D vertex/point element for boundary nodes and point constraints on 1D manifolds."""

    def __init__(self) -> None:
        """Initialize 0D single-node point reference element."""
        self.cell_type = "point"
        self.ref_dim = 0
        self.n_nodes = 1
        self.polynomial_order = 0
        self.default_quadrature_order = 0

    def shape_functions(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate constant unity shape function at 0D reference point."""
        n_qp = int(np.atleast_2d(xi).shape[0])
        return np.ones((n_qp, 1), dtype=np.float64)

    def shape_gradients(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return empty (n_qp, 1, 0) gradients for 0D point element."""
        n_qp = int(np.atleast_2d(xi).shape[0])
        return np.empty((n_qp, 1, 0), dtype=np.float64)

    def reference_nodes(self) -> NDArray[np.float64]:
        """Return empty (1, 0) reference coordinate array."""
        return np.empty((1, 0), dtype=np.float64)


_REF_COORDS_LINEAR = np.array([-1.0, 1.0], dtype=np.float64)
_REF_COORDS_QUAD = np.array([-1.0, 1.0, 0.0], dtype=np.float64)

_ELEMENT_REGISTRY: Dict[str, ReferenceElement] = {
    "point": PointElement(),
    "line2": TensorProductLagrangeElement("line2", 1, 1, ((0,), (1,)), _REF_COORDS_LINEAR),
    "line3": TensorProductLagrangeElement("line3", 1, 2, ((0,), (1,), (2,)), _REF_COORDS_QUAD),
    "tri3": SimplexLagrangeElement(2, 1),
    "tri6": SimplexLagrangeElement(2, 2),
    "quad4": TensorProductLagrangeElement(
        "quad4", 2, 1, ((0, 0), (1, 0), (1, 1), (0, 1)), _REF_COORDS_LINEAR
    ),
    "quad8": SerendipityQuad8(),
    "quad9": TensorProductLagrangeElement(
        "quad9",
        2,
        2,
        ((0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (1, 2), (2, 1), (0, 2), (2, 2)),
        _REF_COORDS_QUAD,
    ),
    "tet4": SimplexLagrangeElement(3, 1),
    "tet10": SimplexLagrangeElement(3, 2),
    "hex8": TensorProductLagrangeElement(
        "hex8",
        3,
        1,
        (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ),
        _REF_COORDS_LINEAR,
    ),
    "hex20": SerendipityHex20(),
    "hex27": TensorProductLagrangeElement(
        "hex27",
        3,
        2,
        (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
            (2, 0, 0),
            (1, 2, 0),
            (2, 1, 0),
            (0, 2, 0),
            (2, 0, 1),
            (1, 2, 1),
            (2, 1, 1),
            (0, 2, 1),
            (0, 0, 2),
            (1, 0, 2),
            (1, 1, 2),
            (0, 1, 2),
            (0, 2, 2),
            (1, 2, 2),
            (2, 0, 2),
            (2, 1, 2),
            (2, 2, 0),
            (2, 2, 1),
            (2, 2, 2),
        ),
        _REF_COORDS_QUAD,
    ),
}


def register_reference_element(element: ReferenceElement) -> None:
    """Register a custom reference element (e.g., high-order spectral GLL elements)."""
    _ELEMENT_REGISTRY[element.cell_type.lower()] = element


def get_reference_element(cell_type: str) -> ReferenceElement:
    """Look up a registered ``ReferenceElement`` by canonical cell type name."""
    key = cell_type.lower()
    if key not in _ELEMENT_REGISTRY:
        raise ValueError(f"Unsupported cell_type '{cell_type}'. Available: {sorted(_ELEMENT_REGISTRY)}")
    return _ELEMENT_REGISTRY[key]
