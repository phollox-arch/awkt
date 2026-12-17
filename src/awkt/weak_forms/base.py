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

"""Base WeakForm interface and element evaluation context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.materials.material_db import Material
from awkt.mesh.geometry import TagIdentifier


@dataclass
class ElementEvalContext:
    """Vectorized quadrature data for a batch of elements sharing topology and material.

    Attributes:
        n_elem: Number of elements in the batch.
        n_qp: Number of quadrature points per element.
        n_nodes: Number of nodes per element.
        spatial_dim: Ambient spatial dimension (1, 2, or 3).
        ref_dim: Reference element topological dimension.
        N: Shape function values, shape ``(n_qp, n_nodes)``.
        grad_N: Physical shape gradients dN/dx, shape ``(n_elem, n_qp, n_nodes, spatial_dim)``
            (``None`` on lower-dimensional boundary manifolds where tangential gradients
            are not needed).
        jxw: Physical measure times quadrature weight ``|J| * w_q``, shape ``(n_elem, n_qp)``.
        coords: Physical coordinates of quadrature points, shape ``(n_elem, n_qp, spatial_dim)``.
        normals: Unit outward/surface normals for boundary batches if available,
            shape ``(n_elem, n_qp, spatial_dim)`` or ``None``.
        field_values: Current field values at quadrature points keyed by field name:
            ``(n_elem, n_qp)`` for scalar fields or ``(n_elem, n_qp, n_comp)`` for vector fields.
        field_gradients: Current field gradients at quadrature points keyed by field name:
            ``(n_elem, n_qp, spatial_dim)`` for scalar or ``(n_elem, n_qp, n_comp, spatial_dim)`` for vector.
        material: Resolved ``Material`` for this ``(domain, weak_form)``.
        time: Current simulation time.
        field_values_prev: Previous time-step field values at quadrature points (when
            invoked by ``TransientSolver``), keyed by field name.
        dt: Current time-step size (when invoked by ``TransientSolver``), or ``None``.
    """

    n_elem: int
    n_qp: int
    n_nodes: int
    spatial_dim: int
    ref_dim: int
    N: NDArray[np.float64]
    grad_N: Optional[NDArray[np.float64]]
    jxw: NDArray[np.float64]
    coords: NDArray[np.float64]
    normals: Optional[NDArray[np.float64]]
    field_values: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    field_gradients: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    material: Material = field(default_factory=lambda: Material(name="__empty__"))
    time: float = 0.0
    field_values_prev: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    dt: Optional[float] = None
    tangents: Optional[NDArray[np.float64]] = None
    edge_basis: Optional[Dict[str, NDArray[np.float64]]] = None
    edge_curl: Optional[Dict[str, NDArray[np.float64]]] = None
    polynomial_order: int = 1
    hess_N: Optional[NDArray[np.float64]] = None
    field_hessians: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    active_fields: Optional[Tuple[str, ...]] = None
    field_N: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    field_grad_N: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    connectivity: Optional[NDArray[np.int64]] = None
    n_mesh_nodes: int = 0


@dataclass
class FacetEvalContext:
    """Vectorized quadrature data for a batch of interior or domain-boundary facets.

    Attributes:
        n_facets: Number of facets in the batch.
        n_qp: Number of quadrature points per facet.
        spatial_dim: Ambient spatial dimension (1, 2, or 3).
        is_interior: ``True`` for interior ``L | R`` facets, ``False`` for boundary facets.
        n_nodes_L: Number of nodes on the ``L`` adjacent volume element.
        n_nodes_R: Number of nodes on the ``R`` adjacent volume element (0 on boundary).
        n_dofs_L: Total local DOFs contributed by ``L`` across ``WeakForm.fields``.
        n_dofs_R: Total local DOFs contributed by ``R`` across ``WeakForm.fields`` (0 on boundary).
        N_L: Shape functions of ``L`` evaluated at facet quadrature points, ``(n_facets, n_qp, n_nodes_L)``.
        N_R: Shape functions of ``R`` evaluated at facet quadrature points, ``(n_facets, n_qp, n_nodes_R)`` or ``None``.
        jxw: Facet measure times quadrature weight ``|J_f| * w_q``, shape ``(n_facets, n_qp)``.
        coords: Physical coordinates of facet quadrature points, ``(n_facets, n_qp, spatial_dim)``.
        normals: Unit normal pointing outward from ``L`` (from ``L`` to ``R`` on interior facets),
            shape ``(n_facets, n_qp, spatial_dim)``.
        field_values_L: Traces of fields from ``L`` at facet quadrature points.
        field_values_R: Traces of fields from ``R`` at facet quadrature points (empty on boundary).
        field_dofs_L: Number of local ``L`` DOFs per field name.
        field_dofs_R: Number of local ``R`` DOFs per field name.
        material_L: Resolved ``Material`` on ``L``.
        material_R: Resolved ``Material`` on ``R`` (or ``None`` on boundary).
        time: Current simulation time.
    """

    n_facets: int
    n_qp: int
    spatial_dim: int
    is_interior: bool
    n_nodes_L: int
    n_nodes_R: int
    n_dofs_L: int
    n_dofs_R: int
    N_L: NDArray[np.float64]
    N_R: Optional[NDArray[np.float64]]
    jxw: NDArray[np.float64]
    coords: NDArray[np.float64]
    normals: NDArray[np.float64]
    field_values_L: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    field_values_R: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    field_dofs_L: Dict[str, int] = field(default_factory=dict)
    field_dofs_R: Dict[str, int] = field(default_factory=dict)
    material_L: Material = field(default_factory=lambda: Material(name="__empty__"))
    material_R: Optional[Material] = None
    time: float = 0.0


class WeakForm(ABC):
    """Abstract base class for domain, boundary, and facet weak forms.

    Subclasses define the physics (residual, tangent Jacobian, and optional mass
    matrix) for one or more coupled fields on specified physical domain,
    boundary, or interior-facet tags.
    """

    def __init__(
        self,
        name: str,
        fields: Sequence[str],
        domains: Sequence[TagIdentifier],
        is_boundary: bool = False,
        quadrature_order: Optional[int] = None,
        requires_material: bool = True,
        is_interior_facet: bool = False,
        is_boundary_facet: bool = False,
        volume_domains: Optional[Sequence[TagIdentifier]] = None,
        manifold_dim: Optional[int] = None,
        supports_transient: bool = True,
    ) -> None:
        """Store weak form metadata, active fields, target domains, and integration order."""
        mode_count = int(bool(is_boundary)) + int(bool(is_interior_facet)) + int(bool(is_boundary_facet))
        if mode_count > 1:
            raise ValueError(
                f"WeakForm '{name}' may specify at most one of is_boundary, is_interior_facet, is_boundary_facet."
            )
        self.name = str(name)
        self.fields: Tuple[str, ...] = tuple(fields)
        # Subset of ``fields`` whose residual rows are populated by this weak form (for segregated filtering)
        self.row_fields: Tuple[str, ...] = self.fields
        self.domains: Tuple[TagIdentifier, ...] = tuple(domains)
        self.is_boundary = bool(is_boundary)
        self.is_interior_facet = bool(is_interior_facet)
        self.is_boundary_facet = bool(is_boundary_facet)
        self.volume_domains: Optional[Tuple[TagIdentifier, ...]] = (
            tuple(volume_domains) if volume_domains is not None else None
        )
        self.quadrature_order = quadrature_order
        self.requires_material = bool(requires_material)
        self.manifold_dim = int(manifold_dim) if manifold_dim is not None else None
        self.supports_transient = bool(supports_transient)

    @abstractmethod
    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element residual vectors of shape ``(n_elem, n_edof)``.

        Sign convention: ``R(u) = R_int(u) - f_ext = 0``, so at ``u = 0`` for a
        linear problem, ``K u = -R(0) = f_ext``.

        Transient contract: compute spatial/steady Galerkin residuals only and supply
        inertia via ``compute_element_mass``; ``ctx.field_values_prev`` and ``ctx.dt``
        should only enter stabilization strong-residual terms (e.g. SUPG/PSPG), never
        Galerkin accumulation terms.
        """

    @abstractmethod
    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element tangent/stiffness matrices of shape ``(n_elem, n_edof, n_edof)``."""

    def compute_element_mass(self, ctx: ElementEvalContext) -> Optional[NDArray[np.float64]]:
        """Return element mass/capacity matrices ``(n_elem, n_edof, n_edof)``, or ``None``."""
        return None

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` simultaneously. Override to share intermediate computations."""
        return self.compute_element_jacobian(ctx), self.compute_element_residual(ctx)


def project_element_qp_to_nodes(
    N_ref: NDArray[np.float64],
    jxw: NDArray[np.float64],
    *qp_arrays: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], List[NDArray[np.float64]]]:
    """Consistent element-local L2 projection of quadrature-point fields to element nodes.

    Solves the SPD element mass system ``M_e u_e = int N^T f dOmega`` per element and
    returns strictly positive element-volume weights ``vol_e`` (shape ``(E, n_nodes)``)
    along with the projected nodal values for each input array. Unlike row-sum mass
    lumping, this preserves exact corner-node values on quadratic elements (``tri6``,
    ``quad8``, ``tet10``, ``hex20``) where ``int N_corner <= 0``.
    """
    n_elem = jxw.shape[0]
    n_nodes = N_ref.shape[1]
    vol = np.sum(jxw, axis=1)  # (E,)
    weights = np.broadcast_to(vol[:, None], (n_elem, n_nodes))
    M_e = np.einsum("qa,qb,eq->eab", N_ref, N_ref, jxw)  # (E, n_nodes, n_nodes)

    # Regularize only if degenerate (under-integrated)
    if N_ref.shape[0] < n_nodes:
        # Fallback to pseudo-inverse if fewer QPs than nodes
        M_pinv = np.linalg.pinv(M_e)
        projected: List[NDArray[np.float64]] = []
        for arr in qp_arrays:
            if arr.ndim == 2:
                rhs = np.einsum("qa,eq,eq->ea", N_ref, arr, jxw)
                projected.append(np.einsum("eab,eb->ea", M_pinv, rhs))
            else:
                rhs = np.einsum("qa,eqc,eq->eac", N_ref, arr, jxw)
                projected.append(np.einsum("eab,ebc->eac", M_pinv, rhs))
        return weights, projected

    projected = []
    for arr in qp_arrays:
        if arr.ndim == 2:
            rhs = np.einsum("qa,eq,eq->ea", N_ref, arr, jxw)
            projected.append(np.linalg.solve(M_e, rhs[..., None])[..., 0])
        else:
            rhs = np.einsum("qa,eqc,eq->eac", N_ref, arr, jxw)
            projected.append(np.linalg.solve(M_e, rhs))
    return weights, projected
