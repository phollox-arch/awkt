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

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from awkt.assembly.numba_kernels import (
    compute_boundary_kinematics_numba,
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
from awkt.dof.dof_manager import DOFManager
from awkt.dof.fields import DirichletBC
from awkt.materials.material_db import Material, MaterialDB
from awkt.mesh.geometry import Geometry
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element
from awkt.weak_forms.base import ElementEvalContext, WeakForm


@dataclass
class _AssemblyBatch:
    """Precomputed kinematics, DOF mapping, CSR slots, and colors for one (weak_form, block, tag)."""

    weak_form: WeakForm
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


class Assembler:
    """Assembles global stiffness/Jacobian, mass, and residual arrays across weak forms.

    Precomputes isoparametric element kinematics, CSR sparsity patterns, CSR slot
    mappings, and race-free element colorings once at initialization, then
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
        """Precompute element kinematics, CSR sparsity, CSR slot maps, and element colorings."""
        self.geometry = geometry
        self.dof_manager = dof_manager
        self.material_db = material_db
        self.weak_forms: Tuple[WeakForm, ...] = tuple(weak_forms)
        self._batches: List[_AssemblyBatch] = []

        topo_dim = geometry.topological_dim
        pending = []

        for wf in self.weak_forms:
            target_dim = max(0, topo_dim - 1) if wf.is_boundary else topo_dim
            matches = geometry.get_element_indices(wf.domains, ref_dim=target_dim)
            if not matches and wf.is_boundary:
                matches = geometry.get_element_indices(wf.domains, ref_dim=None)
            if not matches:
                raise ValueError(
                    f"WeakForm '{wf.name}' found no matching elements for domains {wf.domains} "
                    f"(expected ref_dim={target_dim})."
                )

            for blk_idx, elem_ids in matches:
                blk = geometry.blocks[blk_idx]
                tags_subset = blk.physical_tags[elem_ids]
                unique_tags = np.unique(tags_subset)

                for tag_id in unique_tags:
                    sub_mask = tags_subset == tag_id
                    sub_elem_ids = elem_ids[sub_mask]
                    conn = np.ascontiguousarray(blk.connectivity[sub_elem_ids], dtype=np.int64)
                    edofs = np.ascontiguousarray(
                        dof_manager.element_dofs_for_fields(wf.fields, conn), dtype=np.int64
                    )

                    if wf.requires_material:
                        mat = material_db.resolve(int(tag_id), wf, geometry=geometry)
                    else:
                        try:
                            mat = material_db.resolve(int(tag_id), wf, geometry=geometry)
                        except KeyError:
                            mat = Material(name="__inline__")

                    ref_elem = get_reference_element(blk.cell_type)
                    q_order = wf.quadrature_order if wf.quadrature_order is not None else ref_elem.default_quadrature_order
                    quad = get_quadrature(blk.cell_type, min_order=q_order)
                    xi = quad.points
                    N_ref = np.ascontiguousarray(ref_elem.shape_functions(xi), dtype=np.float64)
                    dN_ref = np.ascontiguousarray(ref_elem.shape_gradients(xi), dtype=np.float64)
                    w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

                    if wf.is_boundary:
                        jxw, qp_coords, normals = compute_boundary_kinematics_numba(
                            geometry.coords, conn, N_ref, dN_ref, w_ref
                        )
                        grad_N = None
                    else:
                        if ref_elem.ref_dim != geometry.spatial_dim:
                            raise ValueError(
                                f"Volume WeakForm '{wf.name}' requires spatial_dim == ref_dim, "
                                f"got spatial_dim={geometry.spatial_dim}, ref_dim={ref_elem.ref_dim}."
                            )
                        grad_N, jxw, qp_coords = compute_volume_kinematics_numba(
                            geometry.coords, conn, N_ref, dN_ref, w_ref
                        )
                        normals = None

                    color_offsets, color_elems = greedy_element_coloring(edofs, dof_manager.n_dofs)
                    pending.append(
                        (wf, conn, edofs, color_offsets, color_elems, mat, N_ref, grad_N, jxw, qp_coords, normals, ref_elem.ref_dim)
                    )

        self.pattern: CSRSparsityPattern = build_csr_pattern(
            dof_manager.n_dofs, [item[2] for item in pending]
        )

        for (wf, conn, edofs, color_offsets, color_elems, mat, N_ref, grad_N, jxw, qp_coords, normals, ref_dim) in pending:
            slots = map_elem_to_csr_numba(edofs, self.pattern.indptr, self.pattern.indices)
            self._batches.append(
                _AssemblyBatch(
                    weak_form=wf,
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
                )
            )

    def _build_context(
        self,
        batch: _AssemblyBatch,
        u: Optional[NDArray[np.float64]],
        time: float,
    ) -> ElementEvalContext:
        """Interpolate current nodal fields and gradients to quadrature points for ``batch``."""
        n_elem = batch.connectivity.shape[0]
        n_qp, n_nodes = batch.N_ref.shape
        dim = self.geometry.spatial_dim

        if u is None:
            u = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)

        field_values: Dict[str, NDArray[np.float64]] = {}
        field_gradients: Dict[str, NDArray[np.float64]] = {}

        for fname in batch.weak_form.fields:
            fld = self.dof_manager.fields[fname]
            table = self.dof_manager.node_dofs[fname]
            node_dofs = table[batch.connectivity]  # (E, N, C)
            u_elem = u[node_dofs]  # (E, N, C)
            if fld.n_components == 1:
                u_s = u_elem[:, :, 0]
                field_values[fname] = np.einsum("qa,ea->eq", batch.N_ref, u_s)
                if batch.grad_N is not None:
                    field_gradients[fname] = np.einsum("eqad,ea->eqd", batch.grad_N, u_s)
            else:
                field_values[fname] = np.einsum("qa,eac->eqc", batch.N_ref, u_elem)
                if batch.grad_N is not None:
                    field_gradients[fname] = np.einsum("eqad,eac->eqcd", batch.grad_N, u_elem)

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
        )

    def assemble_residual(
        self, u: Optional[NDArray[np.float64]] = None, time: float = 0.0
    ) -> NDArray[np.float64]:
        """Assemble global residual vector ``R(u)``."""
        R = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)
        for batch in self._batches:
            ctx = self._build_context(batch, u=u, time=time)
            Re = np.ascontiguousarray(batch.weak_form.compute_element_residual(ctx), dtype=np.float64)
            scatter_colored_vector_numba(
                R, Re, batch.elem_dofs, batch.color_offsets, batch.color_elems
            )
        return R

    def assemble_jacobian(
        self, u: Optional[NDArray[np.float64]] = None, time: float = 0.0
    ) -> sp.csr_matrix:
        """Assemble global tangent/stiffness matrix ``J(u)`` in CSR format."""
        data = np.zeros(self.pattern.nnz, dtype=np.float64)
        for batch in self._batches:
            ctx = self._build_context(batch, u=u, time=time)
            Ke = np.ascontiguousarray(batch.weak_form.compute_element_jacobian(ctx), dtype=np.float64)
            scatter_colored_matrix_numba(
                data, Ke, batch.elem_to_csr, batch.color_offsets, batch.color_elems
            )
        return self.pattern.make_csr_matrix(data)

    def assemble_system(
        self, u: Optional[NDArray[np.float64]] = None, time: float = 0.0
    ) -> Tuple[sp.csr_matrix, NDArray[np.float64]]:
        """Simultaneously assemble ``(J(u), R(u))`` in one parallel pass."""
        data = np.zeros(self.pattern.nnz, dtype=np.float64)
        R = np.zeros(self.dof_manager.n_dofs, dtype=np.float64)
        for batch in self._batches:
            ctx = self._build_context(batch, u=u, time=time)
            Ke, Re = batch.weak_form.compute_element_system(ctx)
            Ke_c = np.ascontiguousarray(Ke, dtype=np.float64)
            Re_c = np.ascontiguousarray(Re, dtype=np.float64)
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
