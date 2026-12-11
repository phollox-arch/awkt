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
        cursor = 0

        for fld in fields:
            if fld.name in self.fields:
                raise ValueError(f"Duplicate field name '{fld.name}'.")
            self.fields[fld.name] = fld

            if fld.location == "nodal":
                if fld.domains is None:
                    chunks = [
                        blk.connectivity.ravel()
                        for _idx, blk in self._vol_blocks
                    ]
                    active_nodes = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)
                else:
                    active_nodes = geometry.get_nodes_by_tags(fld.domains, ref_dim=topo_dim)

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
            else:
                if fld.domains is None:
                    matches = [
                        (blk_idx, np.arange(blk.n_elements, dtype=np.int64))
                        for blk_idx, blk in self._vol_blocks
                    ]
                else:
                    matches = geometry.get_element_indices(fld.domains, ref_dim=topo_dim)

                block_tables: Dict[int, NDArray[np.int64]] = {
                    blk_idx: np.full((blk.n_elements, fld.n_components), -1, dtype=np.int64)
                    for blk_idx, blk in self._vol_blocks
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
            table = self.node_dofs[field_name]
            edofs = table[connectivity]  # (n_elem, n_nodes, n_comp)
            if np.any(edofs < 0):
                raise ValueError(
                    f"Element batch references nodes where field '{field_name}' is inactive."
                )
            return edofs.reshape(connectivity.shape[0], -1)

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
        out = np.full(table.shape, fill_inactive, dtype=np.float64)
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
        """Extract nodal or element-wise values for ``field_name`` from a global vector.

        Returns shape ``(n_items,)`` for scalar fields or ``(n_items, n_comp)`` for multi-component fields.
        """
        fld = self.fields[field_name]
        if fld.location == "nodal":
            table = self.node_dofs[field_name]
            out = np.full((self.geometry.n_nodes, fld.n_components), fill_inactive, dtype=np.float64)
            mask = table >= 0
            out[mask] = global_vec[table[mask]]
            if fld.n_components == 1:
                return out[:, 0]
            return out

        chunks = [
            self.extract_block_field(global_vec, field_name, blk_idx, fill_inactive=fill_inactive)
            for blk_idx, _blk in self._vol_blocks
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
        arr = np.asarray(nodal_values, dtype=np.float64)
        if fld.tensor_shape is not None and arr.ndim == 3 and arr.shape[1:] == fld.tensor_shape:
            arr = tensor_to_flat(arr, symmetric=fld.symmetric)
        if fld.n_components == 1 and arr.ndim == 1:
            arr = arr[:, None]

        if fld.location == "nodal":
            table = self.node_dofs[field_name]
            mask = table >= 0
            global_vec[table[mask]] = arr[mask]
            return

        offset = 0
        for blk_idx, blk in self._vol_blocks:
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
            if fld.location != "nodal":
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

            nodes = self.geometry.get_nodes_by_tags(bc.boundaries, ref_dim=bdim)
            if nodes.size == 0:
                # Also check if boundary elements exist at lower dim (e.g. 0D or mixed)
                nodes = self.geometry.get_nodes_by_tags(bc.boundaries, ref_dim=None)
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
