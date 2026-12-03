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

    def resolve_tag(self, tag: TagIdentifier, dim: Optional[int] = None) -> int:
        """Resolve a physical group name or integer tag into its integer tag ID."""
        if isinstance(tag, (int, np.integer)):
            return int(tag)
        if tag in self.physical_names:
            tag_id, tag_dim = self.physical_names[tag]
            if dim is not None and tag_dim != dim:
                raise ValueError(
                    f"Physical group '{tag}' has dimension {tag_dim}, expected {dim}."
                )
            return int(tag_id)
        raise KeyError(f"Unknown physical tag '{tag}'. Available: {list(self.physical_names.keys())}")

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
        """Return ``(block_idx, element_indices)`` for elements matching any of ``tags``."""
        tag_ids = set(self.resolve_tags(tags, dim=ref_dim))
        matches: List[Tuple[int, NDArray[np.int64]]] = []
        for idx, blk in enumerate(self.blocks):
            if ref_dim is not None and blk.ref_dim != ref_dim:
                continue
            mask = np.isin(blk.physical_tags, list(tag_ids))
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
