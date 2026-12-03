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
from typing import Dict, Optional, Sequence, Tuple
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


class WeakForm(ABC):
    """Abstract base class for domain and boundary weak forms.

    Subclasses define the physics (residual, tangent Jacobian, and optional mass
    matrix) for one or more coupled fields on specified physical domain or
    boundary tags.
    """

    def __init__(
        self,
        name: str,
        fields: Sequence[str],
        domains: Sequence[TagIdentifier],
        is_boundary: bool = False,
        quadrature_order: Optional[int] = None,
        requires_material: bool = True,
    ) -> None:
        """Store weak form metadata, active fields, target domains, and integration order."""
        self.name = str(name)
        self.fields: Tuple[str, ...] = tuple(fields)
        self.domains: Tuple[TagIdentifier, ...] = tuple(domains)
        self.is_boundary = bool(is_boundary)
        self.quadrature_order = quadrature_order
        self.requires_material = bool(requires_material)

    @abstractmethod
    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element residual vectors of shape ``(n_elem, n_edof)``.

        Sign convention: ``R(u) = R_int(u) - f_ext = 0``, so at ``u = 0`` for a
        linear problem, ``K u = -R(0) = f_ext``.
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
