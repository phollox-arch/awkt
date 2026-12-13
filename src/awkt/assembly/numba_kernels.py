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

"""Numba-accelerated parallel kernels for isoparametric kinematics and CSR assembly."""

from __future__ import annotations

import warnings
import numpy as np
from numpy.typing import NDArray

try:
    from numba import njit, prange

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - fallback when numba is not installed
    HAS_NUMBA = False
    warnings.warn(
        "numba is not installed; AWKT assembly kernels will run in pure-Python fallback mode. "
        "Install numba for parallel JIT-compiled assembly.",
        RuntimeWarning,
        stacklevel=2,
    )
    prange = range

    def njit(*_args, **_kwargs):
        """No-op fallback decorator used when ``numba`` is not installed."""
        def _decorator(fn):
            """Return the wrapped function unmodified."""
            return fn

        return _decorator


@njit(parallel=True, cache=True)
def _compute_volume_kinematics_kernel(
    coords: NDArray[np.float64],
    conn: NDArray[np.int64],
    N_ref: NDArray[np.float64],
    dN_ref: NDArray[np.float64],
    quad_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute physical gradients, |J|*w, qp_coords, and min_detJ per element in parallel."""
    n_elem = conn.shape[0]
    n_nodes = conn.shape[1]
    n_qp = N_ref.shape[0]
    dim = coords.shape[1]

    grad_N = np.zeros((n_elem, n_qp, n_nodes, dim), dtype=np.float64)
    jxw = np.zeros((n_elem, n_qp), dtype=np.float64)
    qp_coords = np.empty((n_elem, n_qp, dim), dtype=np.float64)
    min_det_elem = np.empty(n_elem, dtype=np.float64)

    for e in prange(n_elem):
        min_det = 1e308
        for q in range(n_qp):
            # Physical coordinates & Jacobian J[i, k] = dx_i / dxi_k
            J = np.zeros((dim, dim), dtype=np.float64)
            for d in range(dim):
                qp_coords[e, q, d] = 0.0

            for a in range(n_nodes):
                nid = conn[e, a]
                n_val = N_ref[q, a]
                for i in range(dim):
                    x_ai = coords[nid, i]
                    qp_coords[e, q, i] += n_val * x_ai
                    for k in range(dim):
                        J[i, k] += x_ai * dN_ref[q, a, k]

            invJ = np.zeros((dim, dim), dtype=np.float64)
            detJ = 0.0
            if dim == 1:
                detJ = J[0, 0]
                if np.isnan(detJ) or detJ < min_det:
                    min_det = detJ
                if not np.isfinite(detJ) or detJ <= 0.0:
                    continue
                invJ[0, 0] = 1.0 / detJ
            elif dim == 2:
                detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                if np.isnan(detJ) or detJ < min_det:
                    min_det = detJ
                if not np.isfinite(detJ) or detJ <= 0.0:
                    continue
                inv_det = 1.0 / detJ
                invJ[0, 0] = J[1, 1] * inv_det
                invJ[0, 1] = -J[0, 1] * inv_det
                invJ[1, 0] = -J[1, 0] * inv_det
                invJ[1, 1] = J[0, 0] * inv_det
            else:
                # Closed-form 3x3 cofactor inversion avoids LAPACK overhead inside prange
                c00 = J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]
                c01 = -(J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
                c02 = J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]
                c10 = -(J[0, 1] * J[2, 2] - J[0, 2] * J[2, 1])
                c11 = J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]
                c12 = -(J[0, 0] * J[2, 1] - J[0, 1] * J[2, 0])
                c20 = J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]
                c21 = -(J[0, 0] * J[1, 2] - J[0, 2] * J[1, 0])
                c22 = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
                detJ = J[0, 0] * c00 + J[0, 1] * c01 + J[0, 2] * c02
                if np.isnan(detJ) or detJ < min_det:
                    min_det = detJ
                if not np.isfinite(detJ) or detJ <= 0.0:
                    continue
                inv_det = 1.0 / detJ
                # Transpose of cofactor matrix divided by detJ gives J^{-1}
                invJ[0, 0] = c00 * inv_det
                invJ[0, 1] = c10 * inv_det
                invJ[0, 2] = c20 * inv_det
                invJ[1, 0] = c01 * inv_det
                invJ[1, 1] = c11 * inv_det
                invJ[1, 2] = c21 * inv_det
                invJ[2, 0] = c02 * inv_det
                invJ[2, 1] = c12 * inv_det
                invJ[2, 2] = c22 * inv_det

            jxw[e, q] = detJ * quad_weights[q]

            # grad_N = (dN/dxi) * J^{-1} maps reference gradients to physical space
            for a in range(n_nodes):
                for i in range(dim):
                    acc = 0.0
                    for k in range(dim):
                        acc += dN_ref[q, a, k] * invJ[k, i]
                    grad_N[e, q, a, i] = acc
        min_det_elem[e] = min_det

    return grad_N, jxw, qp_coords, min_det_elem


def compute_volume_kinematics_numba(
    coords: NDArray[np.float64],
    conn: NDArray[np.int64],
    N_ref: NDArray[np.float64],
    dN_ref: NDArray[np.float64],
    quad_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute physical gradients, |J|*w, and quadrature coordinates, validating ``det(J) > 0``.

    Assumes ``spatial_dim == ref_dim`` (1, 2, or 3). Raises ``ValueError`` if any
    quadrature point has non-positive Jacobian determinant (inverted or degenerate cell).
    """
    grad_N, jxw, qp_coords, min_det_elem = _compute_volume_kinematics_kernel(
        coords, conn, N_ref, dN_ref, quad_weights
    )
    if min_det_elem.size > 0:
        bad = np.flatnonzero((~np.isfinite(min_det_elem)) | (min_det_elem <= 0.0))
        if bad.size > 0:
            first = int(bad[0])
            raise ValueError(
                f"Degenerate or inverted volume element detected at batch element index {first} "
                f"(min det(J) = {float(min_det_elem[first]):.3e}). "
                "Check element node ordering or run Geometry.check_quality()."
            )
    return grad_N, jxw, qp_coords


@njit(parallel=True, cache=True)
def compute_boundary_kinematics_numba(
    coords: NDArray[np.float64],
    conn: NDArray[np.int64],
    N_ref: NDArray[np.float64],
    dN_ref: NDArray[np.float64],
    quad_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute boundary surface/line measure |J|*w, quadrature coords, and unit normals."""
    n_elem = conn.shape[0]
    n_nodes = conn.shape[1]
    n_qp = N_ref.shape[0]
    spatial_dim = coords.shape[1]
    ref_dim = dN_ref.shape[2]

    jxw = np.empty((n_elem, n_qp), dtype=np.float64)
    qp_coords = np.empty((n_elem, n_qp, spatial_dim), dtype=np.float64)
    normals = np.zeros((n_elem, n_qp, spatial_dim), dtype=np.float64)

    for e in prange(n_elem):
        for q in range(n_qp):
            J = np.zeros((spatial_dim, ref_dim), dtype=np.float64)
            for i in range(spatial_dim):
                qp_coords[e, q, i] = 0.0

            for a in range(n_nodes):
                nid = conn[e, a]
                n_val = N_ref[q, a]
                for i in range(spatial_dim):
                    x_ai = coords[nid, i]
                    qp_coords[e, q, i] += n_val * x_ai
                    for k in range(ref_dim):
                        J[i, k] += x_ai * dN_ref[q, a, k]

            if ref_dim == 1 and spatial_dim == 2:
                # 1D boundary curve in 2D: surface measure ||t|| and right-hand unit normal (t_y, -t_x)/||t||
                tx = J[0, 0]
                ty = J[1, 0]
                norm = np.sqrt(tx * tx + ty * ty)
                jxw[e, q] = norm * quad_weights[q]
                if norm > 0.0:
                    normals[e, q, 0] = ty / norm
                    normals[e, q, 1] = -tx / norm
            elif ref_dim == 2 and spatial_dim == 3:
                # 2D boundary surface in 3D: area measure and normal from cross product (dx/dxi_0 x dx/dxi_1)
                cx = J[1, 0] * J[2, 1] - J[2, 0] * J[1, 1]
                cy = J[2, 0] * J[0, 1] - J[0, 0] * J[2, 1]
                cz = J[0, 0] * J[1, 1] - J[1, 0] * J[0, 1]
                norm = np.sqrt(cx * cx + cy * cy + cz * cz)
                jxw[e, q] = norm * quad_weights[q]
                if norm > 0.0:
                    normals[e, q, 0] = cx / norm
                    normals[e, q, 1] = cy / norm
                    normals[e, q, 2] = cz / norm
            elif ref_dim == 1 and spatial_dim == 3:
                tx = J[0, 0]
                ty = J[1, 0]
                tz = J[2, 0]
                norm = np.sqrt(tx * tx + ty * ty + tz * tz)
                jxw[e, q] = norm * quad_weights[q]
            else:
                # 0D point or equal-dim fallback
                jxw[e, q] = quad_weights[q]

    return jxw, qp_coords, normals


@njit(parallel=True, cache=True)
def _compute_manifold_kinematics_kernel(
    coords: NDArray[np.float64],
    conn: NDArray[np.int64],
    N_ref: NDArray[np.float64],
    dN_ref: NDArray[np.float64],
    quad_weights: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute local orthonormal tangent frame, gradients, measure, normals, and min_measure per element."""
    n_elem = conn.shape[0]
    n_nodes = conn.shape[1]
    n_qp = N_ref.shape[0]
    spatial_dim = coords.shape[1]
    ref_dim = dN_ref.shape[2]

    grad_N = np.zeros((n_elem, n_qp, n_nodes, ref_dim), dtype=np.float64)
    jxw = np.zeros((n_elem, n_qp), dtype=np.float64)
    qp_coords = np.empty((n_elem, n_qp, spatial_dim), dtype=np.float64)
    normals = np.zeros((n_elem, n_qp, spatial_dim), dtype=np.float64)
    tangents = np.zeros((n_elem, n_qp, ref_dim, spatial_dim), dtype=np.float64)
    min_measure = np.empty(n_elem, dtype=np.float64)

    for e in prange(n_elem):
        e_min = 1e308
        for q in range(n_qp):
            J = np.zeros((spatial_dim, ref_dim), dtype=np.float64)
            for i in range(spatial_dim):
                qp_coords[e, q, i] = 0.0

            for a in range(n_nodes):
                nid = conn[e, a]
                n_val = N_ref[q, a]
                for i in range(spatial_dim):
                    x_ai = coords[nid, i]
                    qp_coords[e, q, i] += n_val * x_ai
                    for k in range(ref_dim):
                        J[i, k] += x_ai * dN_ref[q, a, k]

            if ref_dim == 1:
                norm_sq = 0.0
                for i in range(spatial_dim):
                    norm_sq += J[i, 0] * J[i, 0]
                norm = np.sqrt(norm_sq)
                if np.isnan(norm) or norm < e_min:
                    e_min = norm
                jxw[e, q] = norm * quad_weights[q]
                if not np.isfinite(norm) or norm <= 0.0:
                    continue
                inv_l = 1.0 / norm
                for i in range(spatial_dim):
                    tangents[e, q, 0, i] = J[i, 0] * inv_l
                for a in range(n_nodes):
                    grad_N[e, q, a, 0] = dN_ref[q, a, 0] * inv_l
                if spatial_dim == 2:
                    normals[e, q, 0] = -tangents[e, q, 0, 1]
                    normals[e, q, 1] = tangents[e, q, 0, 0]
                elif spatial_dim == 3:
                    tx, ty, tz = tangents[e, q, 0, 0], tangents[e, q, 0, 1], tangents[e, q, 0, 2]
                    # Pick reference axis least aligned with t to form deterministic unit normal
                    rx, ry, rz = 0.0, 0.0, 1.0
                    if abs(tz) > 0.9:
                        rx, ry, rz = 0.0, 1.0, 0.0
                    nx = ry * tz - rz * ty
                    ny = rz * tx - rx * tz
                    nz = rx * ty - ry * tx
                    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
                    if n_len > 0.0:
                        normals[e, q, 0] = nx / n_len
                        normals[e, q, 1] = ny / n_len
                        normals[e, q, 2] = nz / n_len
            elif ref_dim == 2 and spatial_dim == 3:
                cx = J[1, 0] * J[2, 1] - J[2, 0] * J[1, 1]
                cy = J[2, 0] * J[0, 1] - J[0, 0] * J[2, 1]
                cz = J[0, 0] * J[1, 1] - J[1, 0] * J[0, 1]
                area = np.sqrt(cx * cx + cy * cy + cz * cz)
                if np.isnan(area) or area < e_min:
                    e_min = area
                jxw[e, q] = area * quad_weights[q]
                if not np.isfinite(area) or area <= 0.0:
                    continue
                nx, ny, nz = cx / area, cy / area, cz / area
                normals[e, q, 0], normals[e, q, 1], normals[e, q, 2] = nx, ny, nz

                g0_norm = np.sqrt(J[0, 0] * J[0, 0] + J[1, 0] * J[1, 0] + J[2, 0] * J[2, 0])
                e1x, e1y, e1z = J[0, 0] / g0_norm, J[1, 0] / g0_norm, J[2, 0] / g0_norm
                # e2 = n x e1 completes right-handed orthonormal surface basis
                e2x = ny * e1z - nz * e1y
                e2y = nz * e1x - nx * e1z
                e2z = nx * e1y - ny * e1x
                tangents[e, q, 0, 0], tangents[e, q, 0, 1], tangents[e, q, 0, 2] = e1x, e1y, e1z
                tangents[e, q, 1, 0], tangents[e, q, 1, 1], tangents[e, q, 1, 2] = e2x, e2y, e2z

                # 2x2 Jacobian in local (e1, e2) coordinates
                j00 = e1x * J[0, 0] + e1y * J[1, 0] + e1z * J[2, 0]
                j01 = e1x * J[0, 1] + e1y * J[1, 1] + e1z * J[2, 1]
                j10 = e2x * J[0, 0] + e2y * J[1, 0] + e2z * J[2, 0]
                j11 = e2x * J[0, 1] + e2y * J[1, 1] + e2z * J[2, 1]
                inv_det = 1.0 / (j00 * j11 - j01 * j10)
                inv00 = j11 * inv_det
                inv01 = -j01 * inv_det
                inv10 = -j10 * inv_det
                inv11 = j00 * inv_det
                for a in range(n_nodes):
                    d0 = dN_ref[q, a, 0]
                    d1 = dN_ref[q, a, 1]
                    grad_N[e, q, a, 0] = d0 * inv00 + d1 * inv10
                    grad_N[e, q, a, 1] = d0 * inv01 + d1 * inv11
            else:
                if 1.0 < e_min:
                    e_min = 1.0
        min_measure[e] = e_min

    return grad_N, jxw, qp_coords, normals, tangents, min_measure


def compute_manifold_kinematics_numba(
    coords: NDArray[np.float64],
    conn: NDArray[np.int64],
    N_ref: NDArray[np.float64],
    dN_ref: NDArray[np.float64],
    quad_weights: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute local orthonormal tangent frame, surface/curve gradients, measure, and normals.

    Supports embedded 1D curves in 2D/3D (beams, pipes) and 2D surfaces in 3D (shells).
    Raises ``ValueError`` if any manifold element has zero length or zero surface area.
    """
    grad_N, jxw, qp_coords, normals, tangents, min_measure = _compute_manifold_kinematics_kernel(
        coords, conn, N_ref, dN_ref, quad_weights
    )
    if min_measure.size > 0:
        bad = np.flatnonzero((~np.isfinite(min_measure)) | (min_measure <= 0.0))
        if bad.size > 0:
            first = int(bad[0])
            raise ValueError(
                f"Degenerate manifold element detected at batch element index {first} "
                f"(min surface/curve measure = {float(min_measure[first]):.3e})."
            )
    return grad_N, jxw, qp_coords, normals, tangents


@njit(parallel=True, cache=True)
def map_elem_to_csr_numba(
    elem_dofs: NDArray[np.int64],
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Map every local (e, i, j) entry to its CSR ``data`` array offset via binary search."""
    n_elem, n_edof = elem_dofs.shape
    slots = np.empty((n_elem, n_edof, n_edof), dtype=np.int64)

    for e in prange(n_elem):
        for i in range(n_edof):
            row = elem_dofs[e, i]
            row_start = indptr[row]
            row_end = indptr[row + 1]
            for j in range(n_edof):
                col = elem_dofs[e, j]
                # CSR row indices are sorted ascending, so binary search finds the exact data slot in O(log nnz_row)
                lo = row_start
                hi = row_end - 1
                found = -1
                while lo <= hi:
                    mid = (lo + hi) >> 1
                    mid_col = indices[mid]
                    if mid_col < col:
                        lo = mid + 1
                    elif mid_col > col:
                        hi = mid - 1
                    else:
                        found = mid
                        break
                slots[e, i, j] = found
    return slots


@njit(parallel=True, cache=True)
def scatter_colored_system_numba(
    csr_data: NDArray[np.float64],
    global_vec: NDArray[np.float64],
    Ke_all: NDArray[np.float64],
    Re_all: NDArray[np.float64],
    elem_dofs: NDArray[np.int64],
    elem_to_csr: NDArray[np.int64],
    color_offsets: NDArray[np.int64],
    color_elems: NDArray[np.int64],
) -> None:
    """Assemble element matrices and vectors into CSR data & global vector without data races."""
    n_colors = color_offsets.shape[0] - 1
    n_edof = elem_dofs.shape[1]

    # Outer loop over colors is sequential; elements within one color share zero DOFs so prange is race-free
    for c in range(n_colors):
        start = color_offsets[c]
        end = color_offsets[c + 1]
        for idx in prange(start, end):
            e = color_elems[idx]
            for i in range(n_edof):
                gdof = elem_dofs[e, i]
                global_vec[gdof] += Re_all[e, i]
                for j in range(n_edof):
                    slot = elem_to_csr[e, i, j]
                    csr_data[slot] += Ke_all[e, i, j]


@njit(parallel=True, cache=True)
def scatter_colored_matrix_numba(
    csr_data: NDArray[np.float64],
    Ke_all: NDArray[np.float64],
    elem_to_csr: NDArray[np.int64],
    color_offsets: NDArray[np.int64],
    color_elems: NDArray[np.int64],
) -> None:
    """Assemble element matrices into CSR data in parallel using element graph coloring."""
    n_colors = color_offsets.shape[0] - 1
    n_edof = Ke_all.shape[1]

    # Outer loop over colors is sequential; elements within one color share zero DOFs so prange is race-free
    for c in range(n_colors):
        start = color_offsets[c]
        end = color_offsets[c + 1]
        for idx in prange(start, end):
            e = color_elems[idx]
            for i in range(n_edof):
                for j in range(n_edof):
                    slot = elem_to_csr[e, i, j]
                    csr_data[slot] += Ke_all[e, i, j]


@njit(parallel=True, cache=True)
def scatter_colored_vector_numba(
    global_vec: NDArray[np.float64],
    Re_all: NDArray[np.float64],
    elem_dofs: NDArray[np.int64],
    color_offsets: NDArray[np.int64],
    color_elems: NDArray[np.int64],
) -> None:
    """Assemble element vectors into global vector in parallel using element graph coloring."""
    n_colors = color_offsets.shape[0] - 1
    n_edof = elem_dofs.shape[1]

    # Outer loop over colors is sequential; elements within one color share zero DOFs so prange is race-free
    for c in range(n_colors):
        start = color_offsets[c]
        end = color_offsets[c + 1]
        for idx in prange(start, end):
            e = color_elems[idx]
            for i in range(n_edof):
                global_vec[elem_dofs[e, i]] += Re_all[e, i]
