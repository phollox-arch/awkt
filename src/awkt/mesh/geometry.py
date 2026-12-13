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

"""Mesh geometry representation with Gmsh physical tag support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.reference_elements import get_reference_element


TagIdentifier = Union[int, str]


@dataclass
class ElementBlock:
    """Contiguous block of elements sharing the same topology/cell type.

    Attributes:
        cell_type: Canonical AWKT element name (e.g., ``'tri3'``, ``'quad4'``, ``'tet4'``, ``'hex8'``).
        connectivity: Integer node indices, shape ``(n_elements, n_nodes_per_elem)``.
        physical_tags: Physical group integer tag per element, shape ``(n_elements,)``.
    """

    cell_type: str
    connectivity: NDArray[np.int64]
    physical_tags: NDArray[np.int64]

    def __post_init__(self) -> None:
        """Validate and normalize connectivity and physical tag arrays to contiguous int64."""
        self.connectivity = np.ascontiguousarray(self.connectivity, dtype=np.int64)
        self.physical_tags = np.ascontiguousarray(self.physical_tags, dtype=np.int64)
        if self.connectivity.ndim != 2:
            raise ValueError("ElementBlock.connectivity must be a 2D array.")
        if self.physical_tags.shape != (self.connectivity.shape[0],):
            raise ValueError("ElementBlock.physical_tags must have length equal to n_elements.")
        ref = get_reference_element(self.cell_type)
        if self.connectivity.shape[1] != ref.n_nodes:
            raise ValueError(
                f"Cell type '{self.cell_type}' requires {ref.n_nodes} nodes per element, "
                f"got {self.connectivity.shape[1]}."
            )

    @property
    def n_elements(self) -> int:
        """Number of elements stored in this block."""
        return int(self.connectivity.shape[0])

    @property
    def ref_dim(self) -> int:
        """Topological dimension of this block's reference element."""
        return get_reference_element(self.cell_type).ref_dim


@dataclass(frozen=True)
class MeshQualityReport:
    """Element Jacobian and distortion diagnostics returned by ``Geometry.check_quality``.

    Attributes:
        n_volume_elements: Total number of inspected top-dimensional / manifold elements.
        min_det_j: Minimum quadrature-point Jacobian determinant (or manifold measure) observed.
        max_det_j: Maximum quadrature-point Jacobian determinant (or manifold measure) observed.
        n_inverted: Count of elements with at least one non-positive Jacobian determinant ``<= 0``.
        inverted_elements: Tuple of ``(block_idx, element_idx)`` pairs for non-positive Jacobians.
        is_valid: ``True`` when at least one volume element exists and ``n_inverted == 0``.
    """

    n_volume_elements: int
    min_det_j: float
    max_det_j: float
    n_inverted: int
    inverted_elements: Tuple[Tuple[int, int], ...] = ()

    @property
    def is_valid(self) -> bool:
        """Return True if all inspected elements have strictly positive Jacobian determinants."""
        return self.n_volume_elements > 0 and self.n_inverted == 0


@dataclass
class Geometry:
    """Finite element mesh geometry with physical tags inherited from Gmsh.

    Geometry strictly holds topological and coordinate data plus physical group
    tags—materials and physics are deliberately decoupled from Geometry.

    Attributes:
        coords: Node coordinates, shape ``(n_nodes, spatial_dim)``.
        blocks: List of ``ElementBlock`` objects (both volume and boundary blocks).
        physical_names: Mapping from physical group name to ``(tag_id, topological_dim)``.
    """

    coords: NDArray[np.float64]
    blocks: List[ElementBlock]
    physical_names: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Ensure coordinates are contiguous float64 and build reverse tag lookup."""
        self.coords = np.ascontiguousarray(self.coords, dtype=np.float64)
        if self.coords.ndim != 2 or self.coords.shape[1] not in (1, 2, 3):
            raise ValueError("Geometry.coords must have shape (n_nodes, dim) with dim in {1, 2, 3}.")
        self._tag_to_name: Dict[Tuple[int, int], str] = {
            (tag, dim): name for name, (tag, dim) in self.physical_names.items()
        }

    @property
    def n_nodes(self) -> int:
        """Total number of mesh vertices/nodes."""
        return int(self.coords.shape[0])

    @property
    def spatial_dim(self) -> int:
        """Ambient Euclidean space dimension (1, 2, or 3)."""
        return int(self.coords.shape[1])

    @property
    def topological_dim(self) -> int:
        """Maximum topological dimension present across element blocks."""
        if not self.blocks:
            return self.spatial_dim
        return max(b.ref_dim for b in self.blocks)

    def resolve_tag_with_dim(
        self, tag: TagIdentifier, dim: Optional[int] = None
    ) -> Tuple[int, Optional[int]]:
        """Resolve a physical group name or integer tag into ``(tag_id, tag_dim)``."""
        if isinstance(tag, (int, np.integer)):
            return int(tag), dim
        if tag in self.physical_names:
            tag_id, tag_dim = self.physical_names[tag]
            if dim is not None and tag_dim != dim:
                raise ValueError(
                    f"Physical group '{tag}' has dimension {tag_dim}, expected {dim}."
                )
            return int(tag_id), int(tag_dim)
        raise KeyError(f"Unknown physical tag '{tag}'. Available: {list(self.physical_names.keys())}")

    def resolve_tag(self, tag: TagIdentifier, dim: Optional[int] = None) -> int:
        """Resolve a physical group name or integer tag into its integer tag ID."""
        tag_id, _tag_dim = self.resolve_tag_with_dim(tag, dim=dim)
        return tag_id

    def resolve_tags(self, tags: Sequence[TagIdentifier], dim: Optional[int] = None) -> Tuple[int, ...]:
        """Resolve a sequence of tag names/IDs into a tuple of integer tag IDs."""
        return tuple(self.resolve_tag(t, dim=dim) for t in tags)

    def get_blocks_by_dim(self, ref_dim: int) -> List[Tuple[int, ElementBlock]]:
        """Return ``(block_index, block)`` pairs matching topological dimension ``ref_dim``."""
        return [(idx, blk) for idx, blk in enumerate(self.blocks) if blk.ref_dim == ref_dim]

    def get_element_indices(
        self,
        tags: Sequence[TagIdentifier],
        ref_dim: Optional[int] = None,
    ) -> List[Tuple[int, NDArray[np.int64]]]:
        """Return ``(block_idx, element_indices)`` for elements matching any of ``tags``.

        Named physical groups preserve their topological dimension even when ``ref_dim``
        is ``None``, preventing collisions between same-numbered groups of different
        dimensions (e.g. a 0D point tag ``1`` and a 2D surface tag ``1``).
        """
        resolved = [self.resolve_tag_with_dim(t, dim=ref_dim) for t in tags]
        matches: List[Tuple[int, NDArray[np.int64]]] = []
        for idx, blk in enumerate(self.blocks):
            if ref_dim is not None and blk.ref_dim != ref_dim:
                continue
            blk_tag_ids = [
                tid for tid, tdim in resolved if tdim is None or tdim == blk.ref_dim
            ]
            if not blk_tag_ids:
                continue
            mask = np.isin(blk.physical_tags, blk_tag_ids)
            elem_ids = np.flatnonzero(mask).astype(np.int64)
            if elem_ids.size > 0:
                matches.append((idx, elem_ids))
        return matches

    def get_nodes_by_tags(
        self,
        tags: Sequence[TagIdentifier],
        ref_dim: Optional[int] = None,
    ) -> NDArray[np.int64]:
        """Return sorted unique node IDs belonging to elements with the given physical tags."""
        node_chunks = []
        for blk_idx, elem_ids in self.get_element_indices(tags, ref_dim=ref_dim):
            node_chunks.append(self.blocks[blk_idx].connectivity[elem_ids].ravel())
        if not node_chunks:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(node_chunks)).astype(np.int64)

    def check_quality(self, raise_on_inverted: bool = False) -> MeshQualityReport:
        """Inspect quadrature-point Jacobian determinants across volume blocks for inverted elements.

        For embedded manifold blocks (``ref_dim < spatial_dim``), checks the positive
        Riemannian metric area/length measure ``sqrt(det(J^T J))``.
        """
        from awkt.mesh.quadrature import get_quadrature

        if not self.blocks:
            report = MeshQualityReport(
                n_volume_elements=0, min_det_j=0.0, max_det_j=0.0, n_inverted=0, inverted_elements=()
            )
            if raise_on_inverted:
                raise ValueError("Geometry has no element blocks to validate.")
            return report

        top_dim = self.topological_dim
        n_checked = 0
        min_det = float("inf")
        max_det = float("-inf")
        has_nonfinite = False
        bad: List[Tuple[int, int]] = []

        for blk_idx, blk in enumerate(self.blocks):
            if blk.ref_dim != top_dim or blk.n_elements == 0:
                continue
            ref = get_reference_element(blk.cell_type)
            quad = get_quadrature(blk.cell_type, ref.default_quadrature_order)
            check_pts = np.vstack([quad.points, ref.reference_nodes()])
            dN_ref = np.asarray(ref.shape_gradients(check_pts), dtype=np.float64)  # (Q+N, N, r)
            X_e = self.coords[blk.connectivity]  # (E, N, d)
            # J_{e,q,d,r} = sum_a X_{e,a,d} * dN_ref_{q,a,r}
            J = np.einsum("ead,qar->eqdr", X_e, dN_ref)
            if blk.ref_dim == self.spatial_dim:
                det_j = np.linalg.det(J)  # (E, Q)
            else:
                metric = np.einsum("eqdi,eqdj->eqij", J, J)
                det_g = np.linalg.det(metric)
                det_j = np.where(det_g > 0.0, np.sqrt(np.maximum(det_g, 0.0)), det_g)

            n_checked += blk.n_elements
            finite_mask = np.isfinite(det_j)
            if not np.all(finite_mask):
                has_nonfinite = True
            if np.any(finite_mask):
                min_det = min(min_det, float(np.min(det_j[finite_mask])))
                max_det = max(max_det, float(np.max(det_j[finite_mask])))
            bad_eids = np.flatnonzero(np.any((~finite_mask) | (det_j <= 0.0), axis=1))
            for eid in bad_eids:
                bad.append((blk_idx, int(eid)))

        if n_checked == 0:
            min_det = 0.0
            max_det = 0.0
        elif has_nonfinite:
            min_det = float("nan")
            if max_det == float("-inf"):
                max_det = float("nan")

        report = MeshQualityReport(
            n_volume_elements=n_checked,
            min_det_j=min_det,
            max_det_j=max_det,
            n_inverted=len(bad),
            inverted_elements=tuple(bad),
        )
        if raise_on_inverted and not report.is_valid:
            raise ValueError(
                f"Mesh quality check failed: {report.n_inverted} inverted/degenerate elements "
                f"(min_det_j={report.min_det_j:.3e}, sample={report.inverted_elements[:5]})."
            )
        return report
