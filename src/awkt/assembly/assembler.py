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

"""Global sparse matrix and residual vector assembler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from awkt.assembly.numba_kernels import (
    compute_boundary_kinematics_numba,
    compute_manifold_kinematics_numba,
    compute_volume_kinematics_numba,
    map_elem_to_csr_numba,
    scatter_colored_matrix_numba,
    scatter_colored_system_numba,
    scatter_colored_vector_numba,
)
from awkt.assembly.sparsity import (
    CSRSparsityPattern,
    build_csr_pattern,
    greedy_element_coloring,
)
from awkt.dof.dof_manager import _CELL_EDGES, LINEAR_SUB_CELL, DOFManager
from awkt.dof.fields import DirichletBC
from awkt.materials.material_db import Material, MaterialDB
from awkt.mesh.facets import (
    FacetBatchData,
    _build_volume_facet_lookup,
    extract_boundary_facets,
    extract_interior_facets,
    orient_boundary_normals_outward,
)
from awkt.mesh.geometry import Geometry
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element
from awkt.weak_forms.base import ElementEvalContext, FacetEvalContext, WeakForm


@dataclass
class _AssemblyBatch:
    """Precomputed kinematics, DOF mapping, CSR slots, and colors for one (weak_form, block, tag)."""

    weak_form: WeakForm
    blk_idx: int
    elem_ids: NDArray[np.int64]
    connectivity: NDArray[np.int64]
    elem_dofs: NDArray[np.int64]
    elem_to_csr: NDArray[np.int64]
    color_offsets: NDArray[np.int64]
    color_elems: NDArray[np.int64]
    material: Material
    N_ref: NDArray[np.float64]
    grad_N: Optional[NDArray[np.float64]]
    jxw: NDArray[np.float64]
    qp_coords: NDArray[np.float64]
    normals: Optional[NDArray[np.float64]]
    ref_dim: int
    tangents: Optional[NDArray[np.float64]] = None
    edge_basis: Optional[Dict[str, NDArray[np.float64]]] = None
    edge_curl: Optional[Dict[str, NDArray[np.float64]]] = None
    edge_dofs_map: Optional[Dict[str, NDArray[np.int64]]] = None
    polynomial_order: int = 1
    hess_N: Optional[NDArray[np.float64]] = None
    field_N: Dict[str, NDArray[np.float64]] = field(default_factory=dict)
    field_grad_N: Dict[str, NDArray[np.float64]] = field(default_factory=dict)


def _compute_nedelec_basis(
    cell_type: str,
    N_ref: NDArray[np.float64],
    grad_N: NDArray[np.float64],
    edge_signs: NDArray[np.float64],
    tangents: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]:
    """Compute Whitney 1-form H(curl) edge basis ``(E, Q, n_edges, d)`` and curl."""
    if cell_type not in ("tri3", "tet4"):
        raise ValueError(
            f"Whitney H(curl) edge basis is only supported on simplex elements ('tri3', 'tet4'), got '{cell_type}'."
        )
    local_edges = _CELL_EDGES[cell_type]
    gN_phys = np.einsum("eqar,eqrd->eqad", grad_N, tangents) if tangents is not None else grad_N
    E, Q, _N, d = gN_phys.shape
    n_le = len(local_edges)

    W = np.empty((E, Q, n_le, d), dtype=np.float64)
    for k, (a, b) in enumerate(local_edges):
        W[:, :, k, :] = edge_signs[:, None, k, None] * (
            N_ref[None, :, a, None] * gN_phys[:, :, b, :]
            - N_ref[None, :, b, None] * gN_phys[:, :, a, :]
        )

    curl_W: Optional[NDArray[np.float64]] = None
    if cell_type == "tet4" or (cell_type == "tri3" and d == 3):
        curl_W = np.empty((E, Q, n_le, 3), dtype=np.float64)
        for k, (a, b) in enumerate(local_edges):
            curl_W[:, :, k, :] = 2.0 * edge_signs[:, None, k, None] * np.cross(
                gN_phys[:, :, a, :], gN_phys[:, :, b, :]
            )
    elif cell_type == "tri3" and d == 2:
        curl_W = np.empty((E, Q, n_le), dtype=np.float64)
        for k, (a, b) in enumerate(local_edges):
            curl_W[:, :, k] = 2.0 * edge_signs[:, None, k] * (
                gN_phys[:, :, a, 0] * gN_phys[:, :, b, 1]
                - gN_phys[:, :, a, 1] * gN_phys[:, :, b, 0]
            )
    return W, curl_W


@dataclass
class _FacetBatch:
    """Precomputed facet kinematics, L/R traces, DOF mapping, CSR slots, and colors."""

    weak_form: WeakForm
    facet_data: FacetBatchData
    conn_L: NDArray[np.int64]
    conn_R: Optional[NDArray[np.int64]]
    elem_dofs: NDArray[np.int64]
    elem_to_csr: NDArray[np.int64]
    color_offsets: NDArray[np.int64]
    color_elems: NDArray[np.int64]
    material_L: Material
    material_R: Optional[Material]
    n_dofs_L: int
    n_dofs_R: int
    field_dofs_L: Dict[str, int]
    field_dofs_R: Dict[str, int]


class Assembler:
    """Assembles global stiffness/Jacobian, mass, and residual arrays across weak forms.

    Precomputes isoparametric element and facet kinematics, CSR sparsity patterns,
    CSR slot mappings, and race-free element colorings once at initialization, then
    executes parallel Numba scatter kernels during linear, nonlinear, and
    transient solves.
    """

    def __init__(
        self,
        geometry: Geometry,
        dof_manager: DOFManager,
        material_db: MaterialDB,
        weak_forms: Sequence[WeakForm],
    ) -> None:
        """Precompute element/facet kinematics, CSR sparsity, CSR slot maps, and colorings."""
        self.geometry = geometry
        self.dof_manager = dof_manager
        self.material_db = material_db
        self.weak_forms: Tuple[WeakForm, ...] = tuple(weak_forms)
        self._batches: List[_AssemblyBatch] = []
        self._facet_batches: List[_FacetBatch] = []

        topo_dim = geometry.topological_dim
        pending = []
        pending_facets = []
        vol_facet_lookup = None

        for wf in self.weak_forms:
            if wf.is_interior_facet or wf.is_boundary_facet:
                if wf.is_interior_facet:
                    fbatches = extract_interior_facets(
                        geometry, wf.domains, quadrature_order=wf.quadrature_order
                    )
                else:
                    fbatches = extract_boundary_facets(
                        geometry,
                        wf.domains,
                        volume_domains=wf.volume_domains,
                        quadrature_order=wf.quadrature_order,
                    )

                for fb in fbatches:
                    blk_L = geometry.blocks[fb.blk_L]
                    conn_L = np.ascontiguousarray(blk_L.connectivity[fb.elem_ids_L], dtype=np.int64)
                    edofs_L_parts = []
                    field_dofs_L: Dict[str, int] = {}
                    for fname in wf.fields:
                        part = dof_manager.element_dofs(
                            fname, conn_L, blk_idx=fb.blk_L, elem_ids=fb.elem_ids_L
                        )
                        field_dofs_L[fname] = int(part.shape[1])
                        edofs_L_parts.append(part)
                    edofs_L = edofs_L_parts[0] if len(edofs_L_parts) == 1 else np.hstack(edofs_L_parts)
                    n_dofs_L = int(edofs_L.shape[1])

                    mat_L = self._resolve_material(wf, fb.tag_L)

                    conn_R: Optional[NDArray[np.int64]] = None
                    mat_R: Optional[Material] = None
                    field_dofs_R: Dict[str, int] = {}
                    n_dofs_R = 0
                    if fb.is_interior:
                        assert fb.blk_R is not None and fb.elem_ids_R is not None and fb.tag_R is not None
                        blk_R = geometry.blocks[fb.blk_R]
                        conn_R = np.ascontiguousarray(blk_R.connectivity[fb.elem_ids_R], dtype=np.int64)
                        edofs_R_parts = []
                        for fname in wf.fields:
                            part_R = dof_manager.element_dofs(
                                fname, conn_R, blk_idx=fb.blk_R, elem_ids=fb.elem_ids_R
                            )
                            field_dofs_R[fname] = int(part_R.shape[1])
                            edofs_R_parts.append(part_R)
                        edofs_R = edofs_R_parts[0] if len(edofs_R_parts) == 1 else np.hstack(edofs_R_parts)
                        n_dofs_R = int(edofs_R.shape[1])
                        edofs = np.ascontiguousarray(np.hstack((edofs_L, edofs_R)), dtype=np.int64)
                        mat_R = self._resolve_material(wf, fb.tag_R)
                    else:
                        edofs = np.ascontiguousarray(edofs_L, dtype=np.int64)

                    color_offsets, color_elems = greedy_element_coloring(edofs, dof_manager.n_dofs)
                    pending_facets.append(
                        (
                            wf,
                            fb,
                            conn_L,
                            conn_R,
                            edofs,
                            color_offsets,
                            color_elems,
                            mat_L,
                            mat_R,
                            n_dofs_L,
                            n_dofs_R,
                            field_dofs_L,
                            field_dofs_R,
                        )
                    )
                continue

            if wf.manifold_dim is not None:
                target_dim = wf.manifold_dim
            else:
                target_dim = max(0, topo_dim - 1) if wf.is_boundary else topo_dim
            matches = geometry.get_element_indices(wf.domains, ref_dim=target_dim)
            if not matches and wf.is_boundary and target_dim > 0:
                # Allow named lower-dimensional boundary groups (e.g. 0D point loads),
                # but never fall back to volume elements (ref_dim == topo_dim).
                if all(isinstance(d, str) for d in wf.domains):
                    cand = geometry.get_element_indices(wf.domains, ref_dim=None)
                    matches = [
                        (bi, eids) for bi, eids in cand if geometry.blocks[bi].ref_dim < topo_dim
                    ]
            if not matches:
                raise ValueError(
                    f"WeakForm '{wf.name}' found no matching elements for domains {wf.domains} "
                    f"(expected ref_dim={target_dim})."
                )

            has_edge_field = any(dof_manager.fields[fn].location == "edge" for fn in wf.fields)

            for blk_idx, elem_ids in matches:
                blk = geometry.blocks[blk_idx]
                tags_subset = blk.physical_tags[elem_ids]
                unique_tags = np.unique(tags_subset)

                for tag_id in unique_tags:
                    sub_mask = tags_subset == tag_id
                    sub_elem_ids = np.ascontiguousarray(elem_ids[sub_mask], dtype=np.int64)
                    conn = np.ascontiguousarray(blk.connectivity[sub_elem_ids], dtype=np.int64)
                    edofs = np.ascontiguousarray(
                        dof_manager.element_dofs_for_fields(
                            wf.fields, conn, blk_idx=blk_idx, elem_ids=sub_elem_ids
                        ),
                        dtype=np.int64,
                    )

                    mat = self._resolve_material(wf, int(tag_id), ref_dim=blk.ref_dim)

                    ref_elem = get_reference_element(blk.cell_type)
                    q_order = wf.quadrature_order if wf.quadrature_order is not None else ref_elem.default_quadrature_order
                    quad = get_quadrature(blk.cell_type, min_order=q_order)
                    xi = quad.points
                    N_ref = np.ascontiguousarray(ref_elem.shape_functions(xi), dtype=np.float64)
                    dN_ref = np.ascontiguousarray(ref_elem.shape_gradients(xi), dtype=np.float64)
                    w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

                    tangents: Optional[NDArray[np.float64]] = None
                    if wf.is_boundary and not has_edge_field:
                        jxw, qp_coords, normals = compute_boundary_kinematics_numba(
                            geometry.coords, conn, N_ref, dN_ref, w_ref
                        )
                        if vol_facet_lookup is None:
                            vol_facet_lookup = _build_volume_facet_lookup(geometry)
                        normals = orient_boundary_normals_outward(
                            geometry, blk.cell_type, conn, normals, vol_facet_lookup=vol_facet_lookup
                        )
                        grad_N = None
                    elif ref_elem.ref_dim == geometry.spatial_dim:
                        grad_N, jxw, qp_coords = compute_volume_kinematics_numba(
                            geometry.coords, conn, N_ref, dN_ref, w_ref
                        )
                        normals = None
                    elif wf.manifold_dim is not None or (wf.is_boundary and has_edge_field):
                        grad_N, jxw, qp_coords, normals, tangents = compute_manifold_kinematics_numba(
                            geometry.coords, conn, N_ref, dN_ref, w_ref
                        )
                    else:
                        raise ValueError(
                            f"Volume WeakForm '{wf.name}' requires spatial_dim == ref_dim "
                            f"(or manifold_dim set), got spatial_dim={geometry.spatial_dim}, ref_dim={ref_elem.ref_dim}."
                        )

                    edge_basis_dict: Optional[Dict[str, NDArray[np.float64]]] = None
                    edge_curl_dict: Optional[Dict[str, NDArray[np.float64]]] = None
                    edge_dofs_dict: Optional[Dict[str, NDArray[np.int64]]] = None
                    if has_edge_field and grad_N is not None:
                        edge_basis_dict = {}
                        edge_curl_dict = {}
                        edge_dofs_dict = {}
                        for fn in wf.fields:
                            fld = dof_manager.fields[fn]
                            if fld.location == "edge":
                                f_edofs, f_signs = dof_manager.resolve_edge_dofs_and_signs(
                                    fn, conn, blk.cell_type, blk_idx=blk_idx, elem_ids=sub_elem_ids
                                )
                                W_e, cW_e = _compute_nedelec_basis(
                                    blk.cell_type, N_ref, grad_N, f_signs, tangents=tangents
                                )
                                edge_basis_dict[fn] = W_e
                                if cW_e is not None:
                                    edge_curl_dict[fn] = cW_e
                                edge_dofs_dict[fn] = f_edofs

                    hess_N: Optional[NDArray[np.float64]] = None
                    J_inv_vol: Optional[NDArray[np.float64]] = None
                    if (
                        not wf.is_boundary
                        and ref_elem.ref_dim == geometry.spatial_dim
                        and ref_elem.polynomial_order >= 2
                        and grad_N is not None
                    ):
                        # Physical Hessian d^2 N_a / (dx_j dx_k) via isoparametric chain rule
                        d2N_ref = np.ascontiguousarray(ref_elem.shape_hessians(xi), dtype=np.float64)  # (Q, N, d, d)
                        X_e = geometry.coords[conn]  # (E, N, d)
                        J_mat = np.einsum("eal,qam->eqlm", X_e, dN_ref)  # (E, Q, d, d): dx_l / dxi_m
                        J_inv_vol = np.linalg.inv(J_mat)  # (E, Q, d, d): dxi_m / dx_j
                        d2x_dxi2 = np.einsum("eal,qamn->eqlmn", X_e, d2N_ref)  # (E, Q, d, d, d)
                        corr = np.einsum("eqal,eqlmn->eqamn", grad_N, d2x_dxi2)  # (E, Q, N, d, d)
                        diff_ref = d2N_ref[None, :, :, :, :] - corr  # (E, Q, N, d, d)
                        hess_N = np.ascontiguousarray(
                            np.einsum("eqmj,eqnk,eqamn->eqajk", J_inv_vol, J_inv_vol, diff_ref),
                            dtype=np.float64,
                        )

                    # Mixed-order (Taylor-Hood) per-field linear sub-basis on quadratic elements
                    field_N_dict: Dict[str, NDArray[np.float64]] = {}
                    field_grad_N_dict: Dict[str, NDArray[np.float64]] = {}
                    sub_info = LINEAR_SUB_CELL.get(blk.cell_type)
                    if sub_info is not None:
                        lin_type, _n_corner = sub_info
                        need_lin = [
                            fn
                            for fn in wf.fields
                            if dof_manager.fields[fn].location == "nodal"
                            and dof_manager.fields[fn].order == 1
                        ]
                        if need_lin:
                            ref_lin = get_reference_element(lin_type)
                            N_lin = np.ascontiguousarray(ref_lin.shape_functions(xi), dtype=np.float64)
                            grad_N_lin: Optional[NDArray[np.float64]] = None
                            if grad_N is not None and ref_elem.ref_dim == geometry.spatial_dim:
                                if J_inv_vol is None:
                                    X_e = geometry.coords[conn]
                                    J_mat = np.einsum("eal,qam->eqlm", X_e, dN_ref)
                                    J_inv_vol = np.linalg.inv(J_mat)
                                dN_lin_ref = np.ascontiguousarray(
                                    ref_lin.shape_gradients(xi), dtype=np.float64
                                )
                                grad_N_lin = np.ascontiguousarray(
                                    np.einsum("qam,eqmj->eqaj", dN_lin_ref, J_inv_vol), dtype=np.float64
                                )
                            for fn in need_lin:
                                field_N_dict[fn] = N_lin
                                if grad_N_lin is not None:
                                    field_grad_N_dict[fn] = grad_N_lin

                    color_offsets, color_elems = greedy_element_coloring(edofs, dof_manager.n_dofs)
                    pending.append(
                        (
                            wf,
                            blk_idx,
                            sub_elem_ids,
                            conn,
                            edofs,
                            color_offsets,
                            color_elems,
                            mat,
                            N_ref,
                            grad_N,
                            jxw,
                            qp_coords,
                            normals,
                            ref_elem.ref_dim,
                            tangents,
                            edge_basis_dict,
                            edge_curl_dict,
                            edge_dofs_dict,
                            ref_elem.polynomial_order,
                            hess_N,
                            field_N_dict,
                            field_grad_N_dict,
                        )
                    )

        all_edofs = [item[4] for item in pending] + [item[4] for item in pending_facets]
        self.pattern: CSRSparsityPattern = build_csr_pattern(dof_manager.n_dofs, all_edofs)

        for (
            wf,
            blk_idx,
            sub_elem_ids,
            conn,
            edofs,
            color_offsets,
            color_elems,
            mat,
            N_ref,
            grad_N,
            jxw,
            qp_coords,
            normals,
            ref_dim,
            tangents,
            edge_basis_dict,
            edge_curl_dict,
            edge_dofs_dict,
            poly_order,
            hess_N,
            field_N_dict,
            field_grad_N_dict,
        ) in pending:
            slots = map_elem_to_csr_numba(edofs, self.pattern.indptr, self.pattern.indices)
            self._batches.append(
                _AssemblyBatch(
                    weak_form=wf,
                    blk_idx=blk_idx,
                    elem_ids=sub_elem_ids,
                    connectivity=conn,
                    elem_dofs=edofs,
                    elem_to_csr=slots,
                    color_offsets=color_offsets,
                    color_elems=color_elems,
                    material=mat,
                    N_ref=N_ref,
                    grad_N=grad_N,
                    jxw=jxw,
                    qp_coords=qp_coords,
                    normals=normals,
                    ref_dim=ref_dim,
                    tangents=tangents,
                    edge_basis=edge_basis_dict,
                    edge_curl=edge_curl_dict,
                    edge_dofs_map=edge_dofs_dict,
                    polynomial_order=poly_order,
                    hess_N=hess_N,
                    field_N=field_N_dict,
                    field_grad_N=field_grad_N_dict,
                )
            )

        for (
            wf,
            fb,
            conn_L,
            conn_R,
            edofs,
            color_offsets,
            color_elems,
            mat_L,
            mat_R,
            n_dofs_L,
            n_dofs_R,
            field_dofs_L,
            field_dofs_R,
        ) in pending_facets:
            slots = map_elem_to_csr_numba(edofs, self.pattern.indptr, self.pattern.indices)
            self._facet_batches.append(
                _FacetBatch(
                    weak_form=wf,
                    facet_data=fb,
                    conn_L=conn_L,
                    conn_R=conn_R,
                    elem_dofs=edofs,
                    elem_to_csr=slots,
                    color_offsets=color_offsets,
                    color_elems=color_elems,
                    material_L=mat_L,
                    material_R=mat_R,
                    n_dofs_L=n_dofs_L,
                    n_dofs_R=n_dofs_R,
                    field_dofs_L=field_dofs_L,
                    field_dofs_R=field_dofs_R,
                )
            )

    def _resolve_material(
        self, wf: WeakForm, tag_id: int, ref_dim: Optional[int] = None
    ) -> Material:
        """Resolve material for ``(tag_id, wf)``, falling back if ``requires_material=False``."""
        if wf.requires_material:
            return self.material_db.resolve(int(tag_id), wf, geometry=self.geometry, ref_dim=ref_dim)
        try:
            return self.material_db.resolve(int(tag_id), wf, geometry=self.geometry, ref_dim=ref_dim)
        except KeyError:
            return Material(name="__inline__")

    def _interpolate_fields(
        self,
        batch: _AssemblyBatch,
        vec: NDArray[np.float64],
        compute_gradients: bool,
    ) -> Tuple[Dict[str, NDArray[np.float64]], Dict[str, NDArray[np.float64]]]:
        """Interpolate nodal/element fields (and optionally gradients) from ``vec``."""
        n_elem = batch.connectivity.shape[0]
        n_qp, _n_nodes = batch.N_ref.shape
        dim = self.geometry.spatial_dim

        field_values: Dict[str, NDArray[np.float64]] = {}
        field_gradients: Dict[str, NDArray[np.float64]] = {}

        for fname in batch.weak_form.fields:
            fld = self.dof_manager.fields[fname]
            if fld.location == "nodal":
                table = self.dof_manager.node_dofs[fname]
                N_f = batch.field_N.get(fname, batch.N_ref)
                grad_N_f = batch.field_grad_N.get(fname, batch.grad_N)
                conn_f = batch.connectivity[:, : N_f.shape[1]] if fname in batch.field_N else batch.connectivity
                node_dofs = table[conn_f]  # (E, N_f, C)
                u_elem = vec[node_dofs]  # (E, N_f, C)
                if fld.n_components == 1:
                    u_s = u_elem[:, :, 0]
                    field_values[fname] = np.einsum("qa,ea->eq", N_f, u_s)
                    if compute_gradients and grad_N_f is not None:
                        field_gradients[fname] = np.einsum("eqad,ea->eqd", grad_N_f, u_s)
                else:
                    field_values[fname] = np.einsum("qa,eac->eqc", N_f, u_elem)
                    if compute_gradients and grad_N_f is not None:
                        field_gradients[fname] = np.einsum("eqad,eac->eqcd", grad_N_f, u_elem)
            elif fld.location == "edge":
                assert batch.edge_dofs_map is not None and batch.edge_basis is not None
                edofs_e = batch.edge_dofs_map[fname]  # (E, n_le * C)
                u_edge = vec[edofs_e]
                W_e = batch.edge_basis[fname]  # (E, Q, n_le, d)
                if fld.n_components == 1:
                    field_values[fname] = np.einsum("eqkd,ek->eqd", W_e, u_edge)
                    if compute_gradients and batch.edge_curl is not None and fname in batch.edge_curl:
                        cW = batch.edge_curl[fname]
                        if cW.ndim == 3:
                            field_gradients[fname] = np.einsum("eqk,ek->eq", cW, u_edge)
                        else:
                            field_gradients[fname] = np.einsum("eqkd,ek->eqd", cW, u_edge)
                else:
                    n_le = W_e.shape[2]
                    u_ec = u_edge.reshape(n_elem, n_le, fld.n_components)
                    field_values[fname] = np.einsum("eqkd,ekc->eqcd", W_e, u_ec)
                    if compute_gradients and batch.edge_curl is not None and fname in batch.edge_curl:
                        cW = batch.edge_curl[fname]
                        if cW.ndim == 3:
                            field_gradients[fname] = np.einsum("eqk,ekc->eqc", cW, u_ec)
                        else:
                            field_gradients[fname] = np.einsum("eqkd,ekc->eqcd", cW, u_ec)
            else:
                edofs = self.dof_manager.elem_dofs[fname][batch.blk_idx][batch.elem_ids]  # (E, C)
                u_elem = vec[edofs]
                if fld.n_components == 1:
                    field_values[fname] = np.broadcast_to(u_elem[:, 0:1], (n_elem, n_qp)).copy()
                    if compute_gradients and batch.grad_N is not None:
                        field_gradients[fname] = np.zeros((n_elem, n_qp, dim), dtype=np.float64)
                else:
                    field_values[fname] = np.broadcast_to(
                        u_elem[:, None, :], (n_elem, n_qp, fld.n_components)
                    ).copy()
                    if compute_gradients and batch.grad_N is not None:
                        field_gradients[fname] = np.zeros(
                            (n_elem, n_qp, fld.n_components, dim), dtype=np.float64
                        )

        return field_values, field_gradients

    def _build_context(
        self,
        batch: _AssemblyBatch,
        u: Optional[NDArray[np.float64]],
        time: float,
        u_prev: Optional[NDArray[np.float64]] = None,
        dt: Optional[float] = None,
        active_fields: Optional[Tuple[str, ...]] = None,
    ) -> ElementEvalContext:
        """Interpolate current (and optional previous) fields and gradients for ``batch``."""
        n_elem = batch.connectivity.shape[0]
        n_qp, n_nodes = batch.N_ref.shape
        dim = self.geometry.spatial_dim

        if u is None:
            u = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)

        field_values, field_gradients = self._interpolate_fields(batch, u, compute_gradients=True)
        field_hessians: Dict[str, NDArray[np.float64]] = {}
        if batch.hess_N is not None:
            for fname in batch.weak_form.fields:
                fld = self.dof_manager.fields[fname]
                if fld.location == "nodal" and fname not in batch.field_N:
                    table = self.dof_manager.node_dofs[fname]
                    u_elem = u[table[batch.connectivity]]
                    if fld.n_components == 1:
                        field_hessians[fname] = np.einsum("ea,eqajk->eqjk", u_elem[:, :, 0], batch.hess_N)
                    else:
                        field_hessians[fname] = np.einsum("eac,eqajk->eqcjk", u_elem, batch.hess_N)
        field_values_prev: Dict[str, NDArray[np.float64]] = {}
        if u_prev is not None:
            field_values_prev, _ = self._interpolate_fields(batch, u_prev, compute_gradients=False)

        return ElementEvalContext(
            n_elem=n_elem,
            n_qp=n_qp,
            n_nodes=n_nodes,
            spatial_dim=dim,
            ref_dim=batch.ref_dim,
            N=batch.N_ref,
            grad_N=batch.grad_N,
            jxw=batch.jxw,
            coords=batch.qp_coords,
            normals=batch.normals,
            field_values=field_values,
            field_gradients=field_gradients,
            material=batch.material,
            time=time,
            field_values_prev=field_values_prev,
            dt=dt,
            tangents=batch.tangents,
            edge_basis=batch.edge_basis,
            edge_curl=batch.edge_curl,
            polynomial_order=batch.polynomial_order,
            hess_N=batch.hess_N,
            field_hessians=field_hessians,
            active_fields=active_fields,
            field_N=batch.field_N,
            field_grad_N=batch.field_grad_N,
            connectivity=batch.connectivity,
            n_mesh_nodes=self.geometry.n_nodes,
        )

    def _eval_facet_field_trace(
        self,
        fname: str,
        blk_idx: int,
        elem_ids: NDArray[np.int64],
        conn: NDArray[np.int64],
        N_trace: NDArray[np.float64],
        u: NDArray[np.float64],
        n_facets: int,
        n_qp: int,
    ) -> NDArray[np.float64]:
        """Evaluate nodal or element-wise field trace at facet quadrature points."""
        fld = self.dof_manager.fields[fname]
        if fld.location == "nodal":
            node_dofs = self.dof_manager.node_dofs[fname][conn]  # (F, N, C)
            u_elem = u[node_dofs]
            if fld.n_components == 1:
                return np.einsum("fqa,fa->fq", N_trace, u_elem[:, :, 0])
            return np.einsum("fqa,fac->fqc", N_trace, u_elem)

        edofs = self.dof_manager.elem_dofs[fname][blk_idx][elem_ids]  # (F, C)
        u_elem = u[edofs]
        if fld.n_components == 1:
            return np.broadcast_to(u_elem[:, 0:1], (n_facets, n_qp)).copy()
        return np.broadcast_to(u_elem[:, None, :], (n_facets, n_qp, fld.n_components)).copy()

    def _build_facet_context(
        self,
        batch: _FacetBatch,
        u: Optional[NDArray[np.float64]],
        time: float,
    ) -> FacetEvalContext:
        """Interpolate L/R field traces to facet quadrature points for ``batch``."""
        fb = batch.facet_data
        n_facets, n_qp, n_nodes_L = fb.N_L.shape
        n_nodes_R = fb.N_R.shape[2] if fb.N_R is not None else 0

        if u is None:
            u = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)

        vals_L: Dict[str, NDArray[np.float64]] = {}
        vals_R: Dict[str, NDArray[np.float64]] = {}
        for fname in batch.weak_form.fields:
            vals_L[fname] = self._eval_facet_field_trace(
                fname, fb.blk_L, fb.elem_ids_L, batch.conn_L, fb.N_L, u, n_facets, n_qp
            )
            if fb.is_interior:
                assert fb.blk_R is not None and fb.elem_ids_R is not None and batch.conn_R is not None and fb.N_R is not None
                vals_R[fname] = self._eval_facet_field_trace(
                    fname, fb.blk_R, fb.elem_ids_R, batch.conn_R, fb.N_R, u, n_facets, n_qp
                )

        return FacetEvalContext(
            n_facets=n_facets,
            n_qp=n_qp,
            spatial_dim=self.geometry.spatial_dim,
            is_interior=fb.is_interior,
            n_nodes_L=n_nodes_L,
            n_nodes_R=n_nodes_R,
            n_dofs_L=batch.n_dofs_L,
            n_dofs_R=batch.n_dofs_R,
            N_L=fb.N_L,
            N_R=fb.N_R,
            jxw=fb.jxw,
            coords=fb.qp_coords,
            normals=fb.normals,
            field_values_L=vals_L,
            field_values_R=vals_R,
            field_dofs_L=batch.field_dofs_L,
            field_dofs_R=batch.field_dofs_R,
            material_L=batch.material_L,
            material_R=batch.material_R,
            time=time,
        )

    @staticmethod
    def _batch_matches_active(wf: WeakForm, active_set: Optional[set[str]]) -> bool:
        """Return True when ``active_set`` is None or intersects ``wf.row_fields``."""
        if active_set is None:
            return True
        row_fields = getattr(wf, "row_fields", wf.fields)
        return any(fn in active_set for fn in row_fields)

    def _active_row_mask(self, active_set: set[str]) -> NDArray[np.bool_]:
        """Return boolean mask of length ``n_dofs`` that is True on rows belonging to ``active_set``."""
        mask = np.zeros(self.dof_manager.n_dofs, dtype=bool)
        for fname in active_set:
            if fname in self.dof_manager.field_slices:
                mask[self.dof_manager.field_slices[fname]] = True
        return mask

    def _mask_csr_rows(self, data: NDArray[np.float64], active_row_mask: NDArray[np.bool_]) -> None:
        """Zero out CSR entries whose row index is inactive."""
        if data.size == 0:
            return
        row_counts = np.diff(self.pattern.indptr)
        row_ids = np.repeat(np.arange(self.pattern.n_dofs, dtype=np.int64), row_counts)
        data[~active_row_mask[row_ids]] = 0.0

    def assemble_residual(
        self,
        u: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        u_prev: Optional[NDArray[np.float64]] = None,
        dt: Optional[float] = None,
        active_fields: Optional[Sequence[str]] = None,
    ) -> NDArray[np.float64]:
        """Assemble global residual vector ``R(u)`` (optionally restricted to ``active_fields`` rows)."""
        active_set = set(active_fields) if active_fields is not None else None
        needs_row_mask = False
        R = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)
        for batch in self._batches:
            if not self._batch_matches_active(batch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(batch.weak_form, "row_fields", batch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            ctx = self._build_context(batch, u=u, time=time, u_prev=u_prev, dt=dt)
            Re = np.ascontiguousarray(batch.weak_form.compute_element_residual(ctx), dtype=np.float64)
            if Re.shape != batch.elem_dofs.shape:
                raise ValueError(
                    f"WeakForm '{batch.weak_form.name}' returned residual shape {Re.shape}, "
                    f"expected {batch.elem_dofs.shape}."
                )
            scatter_colored_vector_numba(
                R, Re, batch.elem_dofs, batch.color_offsets, batch.color_elems
            )
        for fbatch in self._facet_batches:
            if not self._batch_matches_active(fbatch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(fbatch.weak_form, "row_fields", fbatch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            fctx = self._build_facet_context(fbatch, u=u, time=time)
            Re = np.ascontiguousarray(fbatch.weak_form.compute_element_residual(fctx), dtype=np.float64)
            if Re.shape != fbatch.elem_dofs.shape:
                raise ValueError(
                    f"Facet WeakForm '{fbatch.weak_form.name}' returned residual shape {Re.shape}, "
                    f"expected {fbatch.elem_dofs.shape}."
                )
            scatter_colored_vector_numba(
                R, Re, fbatch.elem_dofs, fbatch.color_offsets, fbatch.color_elems
            )
        if needs_row_mask and active_set is not None:
            R[~self._active_row_mask(active_set)] = 0.0
        return R

    def assemble_jacobian(
        self,
        u: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        u_prev: Optional[NDArray[np.float64]] = None,
        dt: Optional[float] = None,
        active_fields: Optional[Sequence[str]] = None,
    ) -> sp.csr_matrix:
        """Assemble global tangent/stiffness matrix ``J(u)`` in CSR format (optionally restricted to ``active_fields`` rows)."""
        active_tuple = tuple(active_fields) if active_fields is not None else None
        active_set = set(active_tuple) if active_tuple is not None else None
        needs_row_mask = False
        data = np.zeros(self.pattern.nnz, dtype=np.float64)
        for batch in self._batches:
            if not self._batch_matches_active(batch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(batch.weak_form, "row_fields", batch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            ctx = self._build_context(batch, u=u, time=time, u_prev=u_prev, dt=dt, active_fields=active_tuple)
            Ke = np.ascontiguousarray(batch.weak_form.compute_element_jacobian(ctx), dtype=np.float64)
            exp_k = (batch.elem_dofs.shape[0], batch.elem_dofs.shape[1], batch.elem_dofs.shape[1])
            if Ke.shape != exp_k:
                raise ValueError(
                    f"WeakForm '{batch.weak_form.name}' returned Jacobian shape {Ke.shape}, expected {exp_k}."
                )
            scatter_colored_matrix_numba(
                data, Ke, batch.elem_to_csr, batch.color_offsets, batch.color_elems
            )
        for fbatch in self._facet_batches:
            if not self._batch_matches_active(fbatch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(fbatch.weak_form, "row_fields", fbatch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            fctx = self._build_facet_context(fbatch, u=u, time=time)
            Ke = np.ascontiguousarray(fbatch.weak_form.compute_element_jacobian(fctx), dtype=np.float64)
            exp_fk = (fbatch.elem_dofs.shape[0], fbatch.elem_dofs.shape[1], fbatch.elem_dofs.shape[1])
            if Ke.shape != exp_fk:
                raise ValueError(
                    f"Facet WeakForm '{fbatch.weak_form.name}' returned Jacobian shape {Ke.shape}, expected {exp_fk}."
                )
            scatter_colored_matrix_numba(
                data, Ke, fbatch.elem_to_csr, fbatch.color_offsets, fbatch.color_elems
            )
        if needs_row_mask and active_set is not None:
            self._mask_csr_rows(data, self._active_row_mask(active_set))
        return self.pattern.make_csr_matrix(data)

    def assemble_system(
        self,
        u: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        u_prev: Optional[NDArray[np.float64]] = None,
        dt: Optional[float] = None,
        active_fields: Optional[Sequence[str]] = None,
    ) -> Tuple[sp.csr_matrix, NDArray[np.float64]]:
        """Simultaneously assemble ``(J(u), R(u))`` in one parallel pass (optionally restricted to ``active_fields`` rows)."""
        active_tuple = tuple(active_fields) if active_fields is not None else None
        active_set = set(active_tuple) if active_tuple is not None else None
        needs_row_mask = False
        data = np.zeros(self.pattern.nnz, dtype=np.float64)
        R = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)
        for batch in self._batches:
            if not self._batch_matches_active(batch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(batch.weak_form, "row_fields", batch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            ctx = self._build_context(batch, u=u, time=time, u_prev=u_prev, dt=dt, active_fields=active_tuple)
            Ke, Re = batch.weak_form.compute_element_system(ctx)
            Ke_c = np.ascontiguousarray(Ke, dtype=np.float64)
            Re_c = np.ascontiguousarray(Re, dtype=np.float64)
            exp_r = batch.elem_dofs.shape
            exp_k = (exp_r[0], exp_r[1], exp_r[1])
            if Re_c.shape != exp_r or Ke_c.shape != exp_k:
                raise ValueError(
                    f"WeakForm '{batch.weak_form.name}' returned system shapes ({Ke_c.shape}, {Re_c.shape}), "
                    f"expected ({exp_k}, {exp_r})."
                )
            scatter_colored_system_numba(
                data,
                R,
                Ke_c,
                Re_c,
                batch.elem_dofs,
                batch.elem_to_csr,
                batch.color_offsets,
                batch.color_elems,
            )
        for fbatch in self._facet_batches:
            if not self._batch_matches_active(fbatch.weak_form, active_set):
                continue
            if active_set is not None and not set(getattr(fbatch.weak_form, "row_fields", fbatch.weak_form.fields)).issubset(active_set):
                needs_row_mask = True
            fctx = self._build_facet_context(fbatch, u=u, time=time)
            Ke, Re = fbatch.weak_form.compute_element_system(fctx)
            Ke_c = np.ascontiguousarray(Ke, dtype=np.float64)
            Re_c = np.ascontiguousarray(Re, dtype=np.float64)
            scatter_colored_system_numba(
                data,
                R,
                Ke_c,
                Re_c,
                fbatch.elem_dofs,
                fbatch.elem_to_csr,
                fbatch.color_offsets,
                fbatch.color_elems,
            )
        if needs_row_mask and active_set is not None:
            row_mask = self._active_row_mask(active_set)
            R[~row_mask] = 0.0
            self._mask_csr_rows(data, row_mask)
        return self.pattern.make_csr_matrix(data), R

    def assemble_mass(
        self, u: Optional[NDArray[np.float64]] = None, time: float = 0.0
    ) -> sp.csr_matrix:
        """Assemble global consistent mass/capacity matrix ``M`` in CSR format."""
        data = np.zeros(self.pattern.nnz, dtype=np.float64)
        for batch in self._batches:
            ctx = self._build_context(batch, u=u, time=time)
            Me = batch.weak_form.compute_element_mass(ctx)
            if Me is None:
                continue
            Me_c = np.ascontiguousarray(Me, dtype=np.float64)
            scatter_colored_matrix_numba(
                data, Me_c, batch.elem_to_csr, batch.color_offsets, batch.color_elems
            )
        return self.pattern.make_csr_matrix(data)

    def apply_dirichlet_elimination(
        self,
        K: sp.csr_matrix,
        rhs: NDArray[np.float64],
        bcs: Sequence[DirichletBC],
        time: float = 0.0,
        lifting: bool = True,
    ) -> Tuple[sp.csr_matrix, NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
        """Symmetrically eliminate Dirichlet DOFs via static condensation / lifting.

        Given ``K u = rhs`` and constrained values ``u_D = d_vals``, returns:
        ``(K_FF, rhs_eff, free_dofs, d_dofs, d_vals)`` where
        ``rhs_eff = rhs[free_dofs] - K_FD @ d_vals`` (if ``lifting=True``) or
        ``rhs[free_dofs]`` (if ``lifting=False``, e.g., Newton incremental step).
        """
        d_dofs, d_vals, free_dofs = self.dof_manager.collect_dirichlet(bcs, time=time)
        if d_dofs.size == 0:
            return K, rhs.copy(), free_dofs, d_dofs, d_vals

        K_ff = K[free_dofs, :][:, free_dofs].tocsr()
        rhs_ff = rhs[free_dofs].copy()
        if lifting and np.any(d_vals != 0.0):
            K_fd = K[free_dofs, :][:, d_dofs]
            rhs_ff -= K_fd @ d_vals
        return K_ff, rhs_ff, free_dofs, d_dofs, d_vals

    def reconstruct_solution(
        self,
        u_free: NDArray[np.float64],
        free_dofs: NDArray[np.int64],
        d_dofs: NDArray[np.int64],
        d_vals: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Reconstruct full global vector from free and constrained DOF values."""
        u = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)
        u[free_dofs] = u_free
        if d_dofs.size > 0:
            u[d_dofs] = d_vals
        return u
