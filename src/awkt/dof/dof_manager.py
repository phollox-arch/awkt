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

"""Monolithic global DOF manager supporting multi-field and multi-domain problems."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.dof.fields import DirichletBC, Field, flat_to_tensor, tensor_to_flat
from awkt.mesh.geometry import Geometry


_CELL_EDGES: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "line2": ((0, 1),),
    "tri3": ((0, 1), (1, 2), (2, 0)),
    "quad4": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tet4": ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
}

# Mapping from quadratic cell types to their corner-vertex linear sub-element (for Taylor-Hood)
LINEAR_SUB_CELL: Dict[str, Tuple[str, int]] = {
    "line3": ("line2", 2),
    "tri6": ("tri3", 3),
    "quad8": ("quad4", 4),
    "quad9": ("quad4", 4),
    "tet10": ("tet4", 4),
    "hex20": ("hex8", 8),
    "hex27": ("hex8", 8),
}


class DOFManager:
    """Maps nodal and element-wise field components across domains to global DOF indices.

    Attributes:
        geometry: Underlying ``Geometry``.
        fields: Ordered dictionary of registered ``Field`` objects.
        n_dofs: Total number of active global DOFs.
        node_dofs: Per-nodal-field array of shape ``(n_nodes, n_components)`` with
            global DOF indices (``-1`` where a field is inactive on a node).
        elem_dofs: Per-element-field mapping ``blk_idx -> (n_elem_in_block, n_components)``
            with global DOF indices (``-1`` where inactive).
        field_slices: Global contiguous ``slice`` for each field in the monolithic vector.
    """

    def __init__(self, geometry: Geometry, fields: Sequence[Field]) -> None:
        """Allocate contiguous field-blocked global DOF indices across active domain nodes/elements."""
        self.geometry = geometry
        self.fields: Dict[str, Field] = {}
        self.node_dofs: Dict[str, NDArray[np.int64]] = {}
        self.elem_dofs: Dict[str, Dict[int, NDArray[np.int64]]] = {}
        self.field_slices: Dict[str, slice] = {}

        topo_dim = geometry.topological_dim
        self._vol_blocks = geometry.get_blocks_by_dim(topo_dim)
        self.edge_dofs: Dict[str, Dict[int, NDArray[np.int64]]] = {}
        self.edge_signs: Dict[str, Dict[int, NDArray[np.float64]]] = {}
        self.edge_nodes: Dict[str, NDArray[np.int64]] = {}
        self.edge_lookup: Dict[str, Dict[Tuple[int, int], int]] = {}
        cursor = 0

        for fld in fields:
            if fld.name in self.fields:
                raise ValueError(f"Duplicate field name '{fld.name}'.")
            self.fields[fld.name] = fld
            target_dim = topo_dim if fld.manifold_dim is None else int(fld.manifold_dim)
            target_blocks = geometry.get_blocks_by_dim(target_dim)

            if fld.location == "nodal":
                if fld.order == 1:
                    if fld.domains is None:
                        matches_n = [
                            (blk_idx, np.arange(blk.n_elements, dtype=np.int64))
                            for blk_idx, blk in target_blocks
                        ]
                    else:
                        matches_n = geometry.get_element_indices(fld.domains, ref_dim=target_dim)
                    chunks = []
                    for blk_idx, elem_ids in matches_n:
                        if elem_ids.size == 0:
                            continue
                        blk = geometry.blocks[blk_idx]
                        sub_info = LINEAR_SUB_CELL.get(blk.cell_type)
                        if sub_info is not None:
                            chunks.append(blk.connectivity[elem_ids, : sub_info[1]].ravel())
                        else:
                            chunks.append(blk.connectivity[elem_ids].ravel())
                    active_nodes = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)
                elif fld.domains is None:
                    chunks = [
                        blk.connectivity.ravel()
                        for _idx, blk in target_blocks
                    ]
                    active_nodes = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)
                else:
                    active_nodes = geometry.get_nodes_by_tags(fld.domains, ref_dim=target_dim)

                dof_table = np.full((geometry.n_nodes, fld.n_components), -1, dtype=np.int64)
                n_active = active_nodes.size
                n_field_dofs = n_active * fld.n_components
                if n_active > 0:
                    dof_ids = np.arange(cursor, cursor + n_field_dofs, dtype=np.int64).reshape(
                        n_active, fld.n_components
                    )
                    dof_table[active_nodes, :] = dof_ids

                self.node_dofs[fld.name] = dof_table
                self.field_slices[fld.name] = slice(cursor, cursor + n_field_dofs)
                cursor += n_field_dofs
            elif fld.location == "edge":
                if fld.domains is None:
                    matches = [
                        (blk_idx, np.arange(blk.n_elements, dtype=np.int64))
                        for blk_idx, blk in target_blocks
                    ]
                else:
                    matches = geometry.get_element_indices(fld.domains, ref_dim=target_dim)

                edge_map: Dict[Tuple[int, int], int] = {}
                edge_pairs: List[Tuple[int, int]] = []
                blk_edge_dofs: Dict[int, NDArray[np.int64]] = {}
                blk_edge_signs: Dict[int, NDArray[np.float64]] = {}
                field_start = cursor

                for blk_idx, elem_ids in matches:
                    blk = geometry.blocks[blk_idx]
                    if blk.cell_type not in _CELL_EDGES:
                        raise ValueError(
                            f"Edge field '{fld.name}' supports cell types {tuple(_CELL_EDGES.keys())}, "
                            f"got '{blk.cell_type}'."
                        )
                    local_edges = _CELL_EDGES[blk.cell_type]
                    n_le = len(local_edges)
                    e_dofs = np.full((blk.n_elements, n_le * fld.n_components), -1, dtype=np.int64)
                    e_signs = np.ones((blk.n_elements, n_le), dtype=np.float64)
                    conn = blk.connectivity
                    for eid in elem_ids:
                        row_nodes = conn[eid]
                        for le_idx, (la, lb) in enumerate(local_edges):
                            va, vb = int(row_nodes[la]), int(row_nodes[lb])
                            if va < vb:
                                key = (va, vb)
                                sign = 1.0
                            else:
                                key = (vb, va)
                                sign = -1.0
                            e_signs[eid, le_idx] = sign
                            gid = edge_map.get(key)
                            if gid is None:
                                gid = len(edge_pairs)
                                edge_map[key] = gid
                                edge_pairs.append(key)
                            for c in range(fld.n_components):
                                e_dofs[eid, le_idx * fld.n_components + c] = cursor + gid * fld.n_components + c
                    blk_edge_dofs[blk_idx] = e_dofs
                    blk_edge_signs[blk_idx] = e_signs

                n_edges = len(edge_pairs)
                cursor += n_edges * fld.n_components
                self.edge_dofs[fld.name] = blk_edge_dofs
                self.edge_signs[fld.name] = blk_edge_signs
                self.edge_nodes[fld.name] = (
                    np.array(edge_pairs, dtype=np.int64) if edge_pairs else np.empty((0, 2), dtype=np.int64)
                )
                self.edge_lookup[fld.name] = edge_map
                self.field_slices[fld.name] = slice(field_start, cursor)
            else:
                if fld.domains is None:
                    matches = [
                        (blk_idx, np.arange(blk.n_elements, dtype=np.int64))
                        for blk_idx, blk in target_blocks
                    ]
                else:
                    matches = geometry.get_element_indices(fld.domains, ref_dim=target_dim)

                block_tables: Dict[int, NDArray[np.int64]] = {
                    blk_idx: np.full((blk.n_elements, fld.n_components), -1, dtype=np.int64)
                    for blk_idx, blk in target_blocks
                }
                field_start = cursor
                for blk_idx, elem_ids in matches:
                    if elem_ids.size == 0:
                        continue
                    n_blk_dofs = elem_ids.size * fld.n_components
                    dof_ids = np.arange(cursor, cursor + n_blk_dofs, dtype=np.int64).reshape(
                        elem_ids.size, fld.n_components
                    )
                    block_tables[blk_idx][elem_ids, :] = dof_ids
                    cursor += n_blk_dofs

                self.elem_dofs[fld.name] = block_tables
                self.field_slices[fld.name] = slice(field_start, cursor)

        self.n_dofs: int = cursor

    def element_dofs(
        self,
        field_name: str,
        connectivity: NDArray[np.int64],
        blk_idx: Optional[int] = None,
        elem_ids: Optional[NDArray[np.int64]] = None,
    ) -> NDArray[np.int64]:
        """Return global DOF indices of shape ``(n_elem, n_local_dofs)`` for one field."""
        fld = self.fields[field_name]
        if fld.location == "nodal":
            conn_use = connectivity
            if fld.order == 1 and blk_idx is not None:
                sub_info = LINEAR_SUB_CELL.get(self.geometry.blocks[blk_idx].cell_type)
                if sub_info is not None:
                    conn_use = connectivity[:, : sub_info[1]]
            table = self.node_dofs[field_name]
            edofs = table[conn_use]  # (n_elem, n_field_nodes, n_comp)
            if np.any(edofs < 0):
                raise ValueError(
                    f"Element batch references nodes where field '{field_name}' is inactive."
                )
            return edofs.reshape(conn_use.shape[0], -1)

        if fld.location == "edge":
            if blk_idx is not None and blk_idx in self.edge_dofs[field_name]:
                blk_table = self.edge_dofs[field_name][blk_idx]
                edofs = blk_table if elem_ids is None else blk_table[elem_ids]
                if not np.any(edofs < 0):
                    return np.ascontiguousarray(edofs, dtype=np.int64)
            # Boundary / arbitrary sub-manifold block fallback via canonical edge lookup
            if blk_idx is None:
                raise ValueError(
                    f"Edge field '{field_name}' requires blk_idx when resolving element_dofs."
                )
            cell_type = self.geometry.blocks[blk_idx].cell_type
            edofs_b, _ = self.resolve_edge_dofs_and_signs(field_name, connectivity, cell_type)
            return edofs_b

        if blk_idx is None:
            raise ValueError(
                f"Element-wise field '{field_name}' requires blk_idx when resolving element_dofs."
            )
        blk_table = self.elem_dofs[field_name].get(blk_idx)
        if blk_table is None:
            raise ValueError(f"Element-wise field '{field_name}' is not defined on block {blk_idx}.")
        edofs = blk_table if elem_ids is None else blk_table[elem_ids]
        if np.any(edofs < 0):
            raise ValueError(
                f"Element batch references elements where field '{field_name}' is inactive."
            )
        return np.ascontiguousarray(edofs, dtype=np.int64)

    def element_dofs_for_fields(
        self,
        field_names: Sequence[str],
        connectivity: NDArray[np.int64],
        blk_idx: Optional[int] = None,
        elem_ids: Optional[NDArray[np.int64]] = None,
    ) -> NDArray[np.int64]:
        """Concatenate element DOFs across multiple fields in field-blocked local order."""
        if len(field_names) == 1:
            return self.element_dofs(field_names[0], connectivity, blk_idx=blk_idx, elem_ids=elem_ids)
        return np.hstack(
            [self.element_dofs(fname, connectivity, blk_idx=blk_idx, elem_ids=elem_ids) for fname in field_names]
        )

    def resolve_edge_dofs_and_signs(
        self,
        field_name: str,
        connectivity: NDArray[np.int64],
        cell_type: str,
        blk_idx: Optional[int] = None,
        elem_ids: Optional[NDArray[np.int64]] = None,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Resolve global edge DOFs ``(E, n_local_edges * C)`` and orientation signs ``(E, n_local_edges)``."""
        fld = self.fields[field_name]
        if fld.location != "edge":
            raise ValueError(f"Field '{field_name}' is not an edge field.")
        if blk_idx is not None and blk_idx in self.edge_dofs[field_name]:
            ed = self.edge_dofs[field_name][blk_idx]
            sg = self.edge_signs[field_name][blk_idx]
            ed = ed if elem_ids is None else ed[elem_ids]
            sg = sg if elem_ids is None else sg[elem_ids]
            if not np.any(ed < 0):
                return np.ascontiguousarray(ed, dtype=np.int64), np.ascontiguousarray(sg, dtype=np.float64)

        if cell_type not in _CELL_EDGES:
            raise ValueError(f"Unsupported cell_type '{cell_type}' for edge lookup.")
        local_edges = _CELL_EDGES[cell_type]
        n_elem = connectivity.shape[0]
        n_le = len(local_edges)
        edofs = np.empty((n_elem, n_le * fld.n_components), dtype=np.int64)
        signs = np.empty((n_elem, n_le), dtype=np.float64)
        edge_map = self.edge_lookup[field_name]
        field_start = self.field_slices[field_name].start
        for e in range(n_elem):
            row = connectivity[e]
            for le_idx, (la, lb) in enumerate(local_edges):
                va, vb = int(row[la]), int(row[lb])
                if va < vb:
                    key, sign = (va, vb), 1.0
                else:
                    key, sign = (vb, va), -1.0
                gid = edge_map.get(key)
                if gid is None:
                    raise ValueError(
                        f"Boundary/element edge {key} is not in edge field '{field_name}'."
                    )
                signs[e, le_idx] = sign
                for c in range(fld.n_components):
                    edofs[e, le_idx * fld.n_components + c] = field_start + gid * fld.n_components + c
        return edofs, signs

    def extract_block_field(
        self,
        global_vec: NDArray[np.float64],
        field_name: str,
        blk_idx: int,
        fill_inactive: float = 0.0,
    ) -> NDArray[np.float64]:
        """Extract element-wise values for ``field_name`` on volume block ``blk_idx``."""
        fld = self.fields[field_name]
        if fld.location != "element":
            raise ValueError(f"extract_block_field only applies to 'element' fields, got '{fld.location}'.")
        table = self.elem_dofs[field_name][blk_idx]
        out_dtype = np.result_type(global_vec.dtype, np.float64)
        out = np.full(table.shape, fill_inactive, dtype=out_dtype)
        mask = table >= 0
        out[mask] = global_vec[table[mask]]
        if fld.n_components == 1:
            return out[:, 0]
        return out

    def extract_field(
        self,
        global_vec: NDArray[np.float64],
        field_name: str,
        fill_inactive: float = 0.0,
    ) -> NDArray[np.float64]:
        """Extract nodal, edge, or element-wise values for ``field_name`` from a global vector.

        Returns shape ``(n_items,)`` for scalar fields or ``(n_items, n_comp)`` for multi-component fields.
        """
        fld = self.fields[field_name]
        if fld.location == "nodal":
            table = self.node_dofs[field_name]
            out_dtype = np.result_type(global_vec.dtype, np.float64)
            out = np.full((self.geometry.n_nodes, fld.n_components), fill_inactive, dtype=out_dtype)
            mask = table >= 0
            out[mask] = global_vec[table[mask]]
            if fld.order == 1:
                # Linearly interpolate corner-vertex DOFs to mid-edge/face/interior nodes for export
                from awkt.mesh.reference_elements import get_reference_element

                target_dim = self.geometry.topological_dim if fld.manifold_dim is None else int(fld.manifold_dim)
                for _blk_idx, blk in self.geometry.get_blocks_by_dim(target_dim):
                    sub_info = LINEAR_SUB_CELL.get(blk.cell_type)
                    if sub_info is None:
                        continue
                    lin_type, n_corner = sub_info
                    ref_q = get_reference_element(blk.cell_type)
                    ref_l = get_reference_element(lin_type)
                    interp = ref_l.shape_functions(ref_q.reference_nodes()[n_corner:])  # (N_mid, n_corner)
                    corner_vals = out[blk.connectivity[:, :n_corner]]  # (E, n_corner, C)
                    mid_vals = np.einsum("ma,eac->emc", interp, corner_vals)
                    mid_nodes = blk.connectivity[:, n_corner:]
                    mid_inactive = table[mid_nodes, 0] < 0
                    if np.any(mid_inactive):
                        out[mid_nodes[mid_inactive]] = mid_vals[mid_inactive]
            if fld.n_components == 1:
                return out[:, 0]
            return out

        if fld.location == "edge":
            raw_edge = np.asarray(global_vec[self.field_slices[field_name]])
            n_edges = self.edge_nodes[field_name].shape[0]
            if fld.n_components == 1:
                return raw_edge.reshape(n_edges)
            return raw_edge.reshape(n_edges, fld.n_components)

        target_dim = self.geometry.topological_dim if fld.manifold_dim is None else int(fld.manifold_dim)
        target_blocks = self.geometry.get_blocks_by_dim(target_dim)
        chunks = [
            self.extract_block_field(global_vec, field_name, blk_idx, fill_inactive=fill_inactive)
            for blk_idx, _blk in target_blocks
        ]
        if not chunks:
            return np.empty(0, dtype=np.float64) if fld.n_components == 1 else np.empty((0, fld.n_components), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    def extract_tensor_field(
        self,
        global_vec: NDArray[np.float64],
        field_name: str,
        fill_inactive: float = 0.0,
    ) -> NDArray[np.float64]:
        """Extract a 2nd-order tensor field reshaped to ``(n_items, dim, dim)``."""
        fld = self.fields[field_name]
        if fld.tensor_shape is None or len(fld.tensor_shape) != 2 or fld.tensor_shape[0] != fld.tensor_shape[1]:
            raise ValueError(
                f"Field '{field_name}' does not have a square 2nd-order tensor_shape, got {fld.tensor_shape}."
            )
        raw = self.extract_field(global_vec, field_name, fill_inactive=fill_inactive)
        return flat_to_tensor(raw, dim=fld.tensor_shape[0], symmetric=fld.symmetric)

    def insert_field(
        self,
        global_vec: NDArray[np.float64],
        field_name: str,
        nodal_values: NDArray[np.float64],
    ) -> None:
        """Write nodal or element-wise values for ``field_name`` into ``global_vec`` in-place."""
        fld = self.fields[field_name]
        if fld.location == "edge":
            raise ValueError(
                f"insert_field does not support 'edge' field '{field_name}'; assign edge DOFs directly via field_slices."
            )
        arr = np.asarray(nodal_values, dtype=np.float64)
        if fld.tensor_shape is not None and arr.ndim == 3 and arr.shape[1:] == fld.tensor_shape:
            arr = tensor_to_flat(arr, symmetric=fld.symmetric)
        if fld.n_components == 1 and arr.ndim == 1:
            arr = arr[:, None]

        if fld.location == "nodal":
            expected = (self.geometry.n_nodes, fld.n_components)
            if arr.shape != expected:
                raise ValueError(
                    f"Field '{field_name}' expects nodal array shape {expected}, got {arr.shape}."
                )
            table = self.node_dofs[field_name]
            mask = table >= 0
            global_vec[table[mask]] = arr[mask]
            return

        target_dim = self.geometry.topological_dim if fld.manifold_dim is None else int(fld.manifold_dim)
        target_blocks = self.geometry.get_blocks_by_dim(target_dim)
        total_elem = sum(blk.n_elements for _bi, blk in target_blocks)
        expected = (total_elem, fld.n_components)
        if arr.shape != expected:
            raise ValueError(
                f"Element field '{field_name}' expects array shape {expected}, got {arr.shape}."
            )
        offset = 0
        for blk_idx, blk in target_blocks:
            table = self.elem_dofs[field_name][blk_idx]
            sub = arr[offset : offset + blk.n_elements]
            mask = table >= 0
            global_vec[table[mask]] = sub[mask]
            offset += blk.n_elements

    def collect_dirichlet(
        self,
        bcs: Sequence[DirichletBC],
        time: float = 0.0,
    ) -> Tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
        """Evaluate Dirichlet BCs and partition global DOFs into constrained and free sets.

        Later entries in ``bcs`` override earlier ones if DOFs overlap.

        Returns:
            ``(dirichlet_dofs, dirichlet_values, free_dofs)`` where ``dirichlet_dofs``
            and ``free_dofs`` are sorted 1D integer arrays.
        """
        dof_to_val: Dict[int, float] = {}
        bdim = max(0, self.geometry.topological_dim - 1)

        for bc in bcs:
            if bc.field_name not in self.fields:
                raise KeyError(f"DirichletBC references unknown field '{bc.field_name}'.")
            fld = self.fields[bc.field_name]
            if fld.location == "element":
                raise ValueError(
                    f"DirichletBC cannot constrain element-wise field '{fld.name}' "
                    f"(location='{fld.location}'); use a boundary facet weak form instead."
                )
            comps = bc.components if bc.components is not None else tuple(range(fld.n_components))
            for c in comps:
                if c < 0 or c >= fld.n_components:
                    raise ValueError(
                        f"Component {c} out of range for field '{fld.name}' (n_components={fld.n_components})."
                    )

            if fld.location == "edge":
                matches_b = self.geometry.get_element_indices(bc.boundaries, ref_dim=bdim)
                if not matches_b:
                    matches_b = self.geometry.get_element_indices(bc.boundaries, ref_dim=None)
                b_edge_ids: set[int] = set()
                edge_lookup = self.edge_lookup[bc.field_name]
                for blk_idx_b, eids_b in matches_b:
                    blk_b = self.geometry.blocks[blk_idx_b]
                    local_edges = _CELL_EDGES.get(blk_b.cell_type)
                    if local_edges is None:
                        continue
                    for eid in eids_b:
                        rn = blk_b.connectivity[eid]
                        for la, lb in local_edges:
                            va, vb = int(rn[la]), int(rn[lb])
                            key = (va, vb) if va < vb else (vb, va)
                            gid = edge_lookup.get(key)
                            if gid is not None:
                                b_edge_ids.add(gid)
                if not b_edge_ids:
                    continue
                gids = np.array(sorted(b_edge_ids), dtype=np.int64)
                enodes = self.edge_nodes[bc.field_name][gids]
                p0 = self.geometry.coords[enodes[:, 0]]
                p1 = self.geometry.coords[enodes[:, 1]]
                edge_vecs = p1 - p0
                mids = 0.5 * (p0 + p1)
                field_start = self.field_slices[bc.field_name].start
                if callable(bc.value):
                    raw_e = np.asarray(bc.value(mids, time), dtype=np.float64)
                    if raw_e.ndim == 2 and raw_e.shape[1] == self.geometry.spatial_dim:
                        if len(comps) > 1 and np.any(raw_e != 0.0):
                            raise ValueError(
                                f"Ambiguous vector DirichletBC on multi-component edge field '{fld.name}'; "
                                "specify components=(c,) for each component."
                            )
                        circ = np.sum(raw_e * edge_vecs, axis=1)
                        vals_e = np.broadcast_to(circ[:, None], (gids.size, len(comps)))
                    elif raw_e.ndim == 1 and raw_e.shape[0] == gids.size:
                        vals_e = np.broadcast_to(raw_e[:, None], (gids.size, len(comps)))
                    else:
                        vals_e = np.broadcast_to(raw_e, (gids.size, len(comps)))
                else:
                    raw_arr = np.asarray(bc.value, dtype=np.float64)
                    if raw_arr.ndim == 1 and raw_arr.shape[0] == self.geometry.spatial_dim:
                        if len(comps) > 1 and np.any(raw_arr != 0.0):
                            raise ValueError(
                                f"Ambiguous vector DirichletBC on multi-component edge field '{fld.name}'; "
                                "specify components=(c,) for each component."
                            )
                        circ = edge_vecs @ raw_arr
                        vals_e = np.broadcast_to(circ[:, None], (gids.size, len(comps)))
                    else:
                        vals_e = np.broadcast_to(raw_arr, (gids.size, len(comps)))
                for row_i, gid in enumerate(gids):
                    for col_j, comp_idx in enumerate(comps):
                        dof_to_val[int(field_start + gid * fld.n_components + comp_idx)] = float(
                            vals_e[row_i, col_j]
                        )
                continue

            node_chunks: List[NDArray[np.int64]] = []
            for b in bc.boundaries:
                if isinstance(b, str):
                    # Named physical group carries its exact topological dimension
                    b_nodes = self.geometry.get_nodes_by_tags((b,), ref_dim=None)
                else:
                    b_nodes = self.geometry.get_nodes_by_tags((b,), ref_dim=bdim)
                    if b_nodes.size == 0 and bdim > 0:
                        # Fallback to lower-dimensional entities (e.g. 0D points), never volume
                        for lower_dim in range(bdim - 1, -1, -1):
                            b_nodes = self.geometry.get_nodes_by_tags((b,), ref_dim=lower_dim)
                            if b_nodes.size > 0:
                                break
                if b_nodes.size > 0:
                    node_chunks.append(b_nodes)
            nodes = np.unique(np.concatenate(node_chunks)).astype(np.int64) if node_chunks else np.empty(0, dtype=np.int64)
            if nodes.size == 0:
                continue

            table = self.node_dofs[bc.field_name]
            coords = self.geometry.coords[nodes]

            if callable(bc.value):
                raw = np.asarray(bc.value(coords, time), dtype=np.float64)
            else:
                raw = np.asarray(bc.value, dtype=np.float64)

            if raw.ndim == 0:
                vals = np.full((nodes.size, len(comps)), float(raw), dtype=np.float64)
            elif raw.ndim == 1:
                if raw.shape[0] == nodes.size and len(comps) == 1:
                    vals = raw[:, None]
                elif raw.shape[0] == len(comps):
                    vals = np.broadcast_to(raw[None, :], (nodes.size, len(comps))).copy()
                elif raw.shape[0] == fld.n_components:
                    vals = np.broadcast_to(raw[list(comps)][None, :], (nodes.size, len(comps))).copy()
                else:
                    raise ValueError(f"Incompatible DirichletBC value shape {raw.shape}.")
            elif raw.ndim == 2:
                if raw.shape == (nodes.size, len(comps)):
                    vals = raw
                elif raw.shape == (nodes.size, fld.n_components):
                    vals = raw[:, list(comps)]
                else:
                    raise ValueError(f"Incompatible DirichletBC value shape {raw.shape}.")
            else:
                raise ValueError(f"Incompatible DirichletBC value ndim={raw.ndim}.")

            for i_node, node_id in enumerate(nodes):
                for j_comp, comp_idx in enumerate(comps):
                    gdof = int(table[node_id, comp_idx])
                    if gdof >= 0:
                        dof_to_val[gdof] = float(vals[i_node, j_comp])

        if not dof_to_val:
            free = np.arange(self.n_dofs, dtype=np.int64)
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), free

        d_dofs = np.array(sorted(dof_to_val.keys()), dtype=np.int64)
        d_vals = np.array([dof_to_val[int(d)] for d in d_dofs], dtype=np.float64)
        is_fixed = np.zeros(self.n_dofs, dtype=np.bool_)
        is_fixed[d_dofs] = True
        free_dofs = np.flatnonzero(~is_fixed).astype(np.int64)
        return d_dofs, d_vals, free_dofs

    def initialize_vector(
        self,
        initial_values=None,
        *,
        source_file=None,
        field_map=None,
        transforms=None,
        bcs=None,
        bc_blend_radius: float = 0.0,
        time: float = 0.0,
        k_neighbors: int = 4,
        validate_meshes: bool = True,
        max_bbox_rel_diff: float = 0.05,
        max_hausdorff_rel: float = 0.10,
        max_outside_frac: float = 0.05,
    ) -> NDArray[np.float64]:
        """Build an initial DOF vector ``u0`` from constants, callables, and/or a VTU file.

        Delegates to :func:`awkt.io.field_transfer.build_initial_solution`, validating
        geometric mesh correlation whenever interpolating from a saved solution file
        and optionally blending the interior smoothly into target ``bcs``.
        """
        from awkt.io.field_transfer import build_initial_solution

        return build_initial_solution(
            self,
            initial_values=initial_values,
            source_file=source_file,
            field_map=field_map,
            transforms=transforms,
            bcs=bcs,
            bc_blend_radius=bc_blend_radius,
            time=time,
            k_neighbors=k_neighbors,
            validate_meshes=validate_meshes,
            max_bbox_rel_diff=max_bbox_rel_diff,
            max_hausdorff_rel=max_hausdorff_rel,
            max_outside_frac=max_outside_frac,
        )
