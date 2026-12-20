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

"""Finite-Time Lyapunov Exponent (FTLE) computation for 2D/3D steady & transient flows.

Supports:
- Both **2D and 3D** unstructured meshes (any AWKT linear or quadratic element
  type, decomposed cleanly into simplices with a Numba spatial hash grid so
  non-convex domains with holes are handled exactly).
- Both **transient flows** (time-dependent velocity snapshots or ``.pvd``
  collections) and **steady flows** (streamline-based integration).
- Both **adaptive RKF45** (Runge-Kutta-Fehlberg 4(5), default) and fixed-step
  **RK4** Lagrangian particle integrators parallelized with Numba ``prange``.
- Forward (``T > 0``, repelling LCS) and backward (``T < 0``, attracting LCS)
  integration.
- Direct ``.vtu`` / ``.pvd`` postprocessing via ``compute_ftle_from_vtu`` that
  appends ``"FTLE"`` directly to an existing ``.vtu`` without re-solving.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from awkt.assembly.numba_kernels import njit, prange
from awkt.dof.dof_manager import DOFManager
from awkt.io.vtk_writer import append_vtu_fields, read_pvd, read_vtu_geometry
from awkt.mesh.geometry import Geometry


# ---------------------------------------------------------------------------
# Simplex Decomposition & Spatial Hash Grid for Arbitrary 2D/3D Meshes
# ---------------------------------------------------------------------------

# 5-tetrahedra decomposition of a hex8 cell (matches VTK/AWKT hex8 node order)
_HEX8_TO_TET4 = (
    (0, 1, 3, 4),
    (1, 2, 3, 6),
    (1, 4, 5, 6),
    (3, 4, 6, 7),
    (1, 3, 4, 6),
)


def _decompose_to_simplices(geometry: Geometry) -> NDArray[np.int64]:
    """Decompose all volume blocks of a 2D/3D ``Geometry`` into ``tri3`` or ``tet4`` simplices."""
    dim = geometry.topological_dim
    vol_blocks = geometry.get_blocks_by_dim(dim)
    if not vol_blocks:
        raise ValueError("Geometry contains no volume element blocks.")

    chunks: List[NDArray[np.int64]] = []
    for _idx, blk in vol_blocks:
        c = blk.connectivity
        ct = blk.cell_type
        if dim == 2:
            if ct == "tri3":
                chunks.append(c)
            elif ct == "tri6":
                # 4 sub-triangles from corner (0,1,2) + mid-edge (3,4,5) nodes
                chunks.append(c[:, [0, 3, 5]])
                chunks.append(c[:, [3, 1, 4]])
                chunks.append(c[:, [5, 4, 2]])
                chunks.append(c[:, [3, 4, 5]])
            elif ct in ("quad4", "quad8", "quad9"):
                chunks.append(c[:, [0, 1, 2]])
                chunks.append(c[:, [0, 2, 3]])
            else:
                raise ValueError(f"Unsupported 2D cell type '{ct}' for FTLE.")
        else:
            if ct == "tet4":
                chunks.append(c)
            elif ct == "tet10":
                chunks.append(c[:, [0, 4, 6, 7]])
                chunks.append(c[:, [4, 1, 5, 8]])
                chunks.append(c[:, [6, 5, 2, 9]])
                chunks.append(c[:, [7, 8, 9, 3]])
                chunks.append(c[:, [4, 5, 6, 7]])
                chunks.append(c[:, [4, 5, 7, 8]])
                chunks.append(c[:, [5, 6, 7, 9]])
                chunks.append(c[:, [5, 7, 8, 9]])
            elif ct in ("hex8", "hex20", "hex27"):
                for tet in _HEX8_TO_TET4:
                    chunks.append(c[:, list(tet)])
            else:
                raise ValueError(f"Unsupported 3D cell type '{ct}' for FTLE.")

    return np.ascontiguousarray(np.vstack(chunks), dtype=np.int64)


def _build_spatial_hash(
    coords: NDArray[np.float64],
    simplices: NDArray[np.int64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Build a CSR uniform spatial hash grid mapping grid bins to candidate simplex indices."""
    dim = coords.shape[1]
    n_simp = simplices.shape[0]
    p_min = np.min(coords, axis=0)
    p_max = np.max(coords, axis=0)
    span = np.maximum(p_max - p_min, 1e-12)
    # Pad slightly so boundary nodes map cleanly inside [0, n_bins - 1]
    p_min = p_min - 1e-6 * span
    p_max = p_max + 1e-6 * span
    span = p_max - p_min

    target_bins = max(1, int(round((n_simp / 4.0) ** (1.0 / dim))))
    target_bins = min(target_bins, 48 if dim == 3 else 128)
    n_bins = np.maximum(1, np.round(target_bins * (span / np.max(span))).astype(np.int64))
    inv_h = n_bins.astype(np.float64) / span

    simp_pts = coords[simplices]  # (S, dim+1, dim)
    s_min = np.min(simp_pts, axis=1)
    s_max = np.max(simp_pts, axis=1)
    i_min = np.clip(np.floor((s_min - p_min) * inv_h).astype(np.int64), 0, n_bins - 1)
    i_max = np.clip(np.floor((s_max - p_min) * inv_h).astype(np.int64), 0, n_bins - 1)

    total_bins = int(np.prod(n_bins))
    counts = np.zeros(total_bins, dtype=np.int64)

    if dim == 2:
        nx, ny = int(n_bins[0]), int(n_bins[1])
        for s in range(n_simp):
            for ix in range(i_min[s, 0], i_max[s, 0] + 1):
                base = ix * ny
                for iy in range(i_min[s, 1], i_max[s, 1] + 1):
                    counts[base + iy] += 1
        indptr = np.zeros(total_bins + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        cells = np.empty(int(indptr[-1]), dtype=np.int64)
        cursor = indptr[:-1].copy()
        for s in range(n_simp):
            for ix in range(i_min[s, 0], i_max[s, 0] + 1):
                base = ix * ny
                for iy in range(i_min[s, 1], i_max[s, 1] + 1):
                    b = base + iy
                    cells[cursor[b]] = s
                    cursor[b] += 1
    else:
        nx, ny, nz = int(n_bins[0]), int(n_bins[1]), int(n_bins[2])
        for s in range(n_simp):
            for ix in range(i_min[s, 0], i_max[s, 0] + 1):
                bx = ix * ny
                for iy in range(i_min[s, 1], i_max[s, 1] + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(i_min[s, 2], i_max[s, 2] + 1):
                        counts[bxy + iz] += 1
        indptr = np.zeros(total_bins + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        cells = np.empty(int(indptr[-1]), dtype=np.int64)
        cursor = indptr[:-1].copy()
        for s in range(n_simp):
            for ix in range(i_min[s, 0], i_max[s, 0] + 1):
                bx = ix * ny
                for iy in range(i_min[s, 1], i_max[s, 1] + 1):
                    bxy = (bx + iy) * nz
                    for iz in range(i_min[s, 2], i_max[s, 2] + 1):
                        b = bxy + iz
                        cells[cursor[b]] = s
                        cursor[b] += 1

    return (
        np.ascontiguousarray(p_min, dtype=np.float64),
        np.ascontiguousarray(inv_h, dtype=np.float64),
        np.ascontiguousarray(n_bins, dtype=np.int64),
        indptr,
        cells,
    )


# ---------------------------------------------------------------------------
# Numba Kernels: Exact Simplex Velocity Lookup + RK4 & Adaptive RKF45
# ---------------------------------------------------------------------------


@njit(cache=True)
def _eval_vel_2d(
    x: float,
    y: float,
    t: float,
    coords: NDArray[np.float64],
    simplices: NDArray[np.int64],
    times: NDArray[np.float64],
    vel_snaps: NDArray[np.float64],
    p_min: NDArray[np.float64],
    inv_h: NDArray[np.float64],
    n_bins: NDArray[np.int64],
    indptr: NDArray[np.int64],
    cells: NDArray[np.int64],
) -> Tuple[bool, float, float]:
    """Evaluate 2D velocity at ``(x, y, t)`` via exact triangle barycentric lookup."""
    ix = int(np.floor((x - p_min[0]) * inv_h[0]))
    iy = int(np.floor((y - p_min[1]) * inv_h[1]))
    if ix < 0 or ix >= n_bins[0] or iy < 0 or iy >= n_bins[1]:
        return False, 0.0, 0.0

    b = ix * n_bins[1] + iy
    start = indptr[b]
    stop = indptr[b + 1]
    tol = -1e-9

    # Temporal interpolation bracket
    n_t = times.shape[0]
    if n_t == 1:
        it0, it1, alpha_t = 0, 0, 0.0
    elif t <= times[0]:
        it0, it1, alpha_t = 0, 0, 0.0
    elif t >= times[n_t - 1]:
        it0, it1, alpha_t = n_t - 1, n_t - 1, 0.0
    else:
        lo = 0
        hi = n_t - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if times[mid] <= t:
                lo = mid
            else:
                hi = mid
        it0 = lo
        it1 = hi
        dt_snap = times[it1] - times[it0]
        alpha_t = (t - times[it0]) / dt_snap if dt_snap > 0.0 else 0.0

    for idx in range(start, stop):
        s = cells[idx]
        n0 = simplices[s, 0]
        n1 = simplices[s, 1]
        n2 = simplices[s, 2]
        x0, y0 = coords[n0, 0], coords[n0, 1]
        x1, y1 = coords[n1, 0], coords[n1, 1]
        x2, y2 = coords[n2, 0], coords[n2, 1]

        d00 = x1 - x0
        d01 = x2 - x0
        d10 = y1 - y0
        d11 = y2 - y0
        det = d00 * d11 - d01 * d10
        if abs(det) < 1e-24:
            continue
        inv_det = 1.0 / det
        rx = x - x0
        ry = y - y0
        l1 = (d11 * rx - d01 * ry) * inv_det
        l2 = (-d10 * rx + d00 * ry) * inv_det
        l0 = 1.0 - l1 - l2
        if l0 >= tol and l1 >= tol and l2 >= tol:
            vx0 = l0 * vel_snaps[it0, n0, 0] + l1 * vel_snaps[it0, n1, 0] + l2 * vel_snaps[it0, n2, 0]
            vy0 = l0 * vel_snaps[it0, n0, 1] + l1 * vel_snaps[it0, n1, 1] + l2 * vel_snaps[it0, n2, 1]
            if it0 == it1:
                return True, vx0, vy0
            vx1 = l0 * vel_snaps[it1, n0, 0] + l1 * vel_snaps[it1, n1, 0] + l2 * vel_snaps[it1, n2, 0]
            vy1 = l0 * vel_snaps[it1, n0, 1] + l1 * vel_snaps[it1, n1, 1] + l2 * vel_snaps[it1, n2, 1]
            return True, (1.0 - alpha_t) * vx0 + alpha_t * vx1, (1.0 - alpha_t) * vy0 + alpha_t * vy1

    return False, 0.0, 0.0


@njit(cache=True)
def _eval_vel_3d(
    x: float,
    y: float,
    z: float,
    t: float,
    coords: NDArray[np.float64],
    simplices: NDArray[np.int64],
    times: NDArray[np.float64],
    vel_snaps: NDArray[np.float64],
    p_min: NDArray[np.float64],
    inv_h: NDArray[np.float64],
    n_bins: NDArray[np.int64],
    indptr: NDArray[np.int64],
    cells: NDArray[np.int64],
) -> Tuple[bool, float, float, float]:
    """Evaluate 3D velocity at ``(x, y, z, t)`` via exact tetrahedron barycentric lookup."""
    ix = int(np.floor((x - p_min[0]) * inv_h[0]))
    iy = int(np.floor((y - p_min[1]) * inv_h[1]))
    iz = int(np.floor((z - p_min[2]) * inv_h[2]))
    if ix < 0 or ix >= n_bins[0] or iy < 0 or iy >= n_bins[1] or iz < 0 or iz >= n_bins[2]:
        return False, 0.0, 0.0, 0.0

    b = (ix * n_bins[1] + iy) * n_bins[2] + iz
    start = indptr[b]
    stop = indptr[b + 1]
    tol = -1e-8

    n_t = times.shape[0]
    if n_t == 1:
        it0, it1, alpha_t = 0, 0, 0.0
    elif t <= times[0]:
        it0, it1, alpha_t = 0, 0, 0.0
    elif t >= times[n_t - 1]:
        it0, it1, alpha_t = n_t - 1, n_t - 1, 0.0
    else:
        lo = 0
        hi = n_t - 1
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if times[mid] <= t:
                lo = mid
            else:
                hi = mid
        it0 = lo
        it1 = hi
        dt_snap = times[it1] - times[it0]
        alpha_t = (t - times[it0]) / dt_snap if dt_snap > 0.0 else 0.0

    for idx in range(start, stop):
        s = cells[idx]
        n0 = simplices[s, 0]
        n1 = simplices[s, 1]
        n2 = simplices[s, 2]
        n3 = simplices[s, 3]
        x0, y0, z0 = coords[n0, 0], coords[n0, 1], coords[n0, 2]
        a00 = coords[n1, 0] - x0
        a01 = coords[n2, 0] - x0
        a02 = coords[n3, 0] - x0
        a10 = coords[n1, 1] - y0
        a11 = coords[n2, 1] - y0
        a12 = coords[n3, 1] - y0
        a20 = coords[n1, 2] - z0
        a21 = coords[n2, 2] - z0
        a22 = coords[n3, 2] - z0

        # Cofactors of 3x3 Jacobian
        c00 = a11 * a22 - a12 * a21
        c01 = a12 * a20 - a10 * a22
        c02 = a10 * a21 - a11 * a20
        det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) < 1e-24:
            continue
        inv_det = 1.0 / det
        rx = x - x0
        ry = y - y0
        rz = z - z0

        c10 = a02 * a21 - a01 * a22
        c11 = a00 * a22 - a02 * a20
        c12 = a01 * a20 - a00 * a21
        c20 = a01 * a12 - a02 * a11
        c21 = a02 * a10 - a00 * a12
        c22 = a00 * a11 - a01 * a10

        l1 = (c00 * rx + c10 * ry + c20 * rz) * inv_det
        l2 = (c01 * rx + c11 * ry + c21 * rz) * inv_det
        l3 = (c02 * rx + c12 * ry + c22 * rz) * inv_det
        l0 = 1.0 - l1 - l2 - l3
        if l0 >= tol and l1 >= tol and l2 >= tol and l3 >= tol:
            vx0 = (
                l0 * vel_snaps[it0, n0, 0]
                + l1 * vel_snaps[it0, n1, 0]
                + l2 * vel_snaps[it0, n2, 0]
                + l3 * vel_snaps[it0, n3, 0]
            )
            vy0 = (
                l0 * vel_snaps[it0, n0, 1]
                + l1 * vel_snaps[it0, n1, 1]
                + l2 * vel_snaps[it0, n2, 1]
                + l3 * vel_snaps[it0, n3, 1]
            )
            vz0 = (
                l0 * vel_snaps[it0, n0, 2]
                + l1 * vel_snaps[it0, n1, 2]
                + l2 * vel_snaps[it0, n2, 2]
                + l3 * vel_snaps[it0, n3, 2]
            )
            if it0 == it1:
                return True, vx0, vy0, vz0
            vx1 = (
                l0 * vel_snaps[it1, n0, 0]
                + l1 * vel_snaps[it1, n1, 0]
                + l2 * vel_snaps[it1, n2, 0]
                + l3 * vel_snaps[it1, n3, 0]
            )
            vy1 = (
                l0 * vel_snaps[it1, n0, 1]
                + l1 * vel_snaps[it1, n1, 1]
                + l2 * vel_snaps[it1, n2, 1]
                + l3 * vel_snaps[it1, n3, 1]
            )
            vz1 = (
                l0 * vel_snaps[it1, n0, 2]
                + l1 * vel_snaps[it1, n1, 2]
                + l2 * vel_snaps[it1, n2, 2]
                + l3 * vel_snaps[it1, n3, 2]
            )
            om = 1.0 - alpha_t
            return True, om * vx0 + alpha_t * vx1, om * vy0 + alpha_t * vy1, om * vz0 + alpha_t * vz1

    return False, 0.0, 0.0, 0.0


@njit(parallel=True, cache=True)
def _advect_particles_2d(
    seeds: NDArray[np.float64],
    t0: float,
    T: float,
    use_rkf45: bool,
    n_steps: int,
    rtol: float,
    atol: float,
    coords: NDArray[np.float64],
    simplices: NDArray[np.int64],
    times: NDArray[np.float64],
    vel_snaps: NDArray[np.float64],
    p_min: NDArray[np.float64],
    inv_h: NDArray[np.float64],
    n_bins: NDArray[np.int64],
    indptr: NDArray[np.int64],
    cells: NDArray[np.int64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint8]]:
    """Advect 2D Lagrangian particles over ``[t0, t0 + T]`` via RKF45 or RK4."""
    n_p = seeds.shape[0]
    end_pos = seeds.copy()
    t_eff = np.zeros(n_p, dtype=np.float64)
    inside_init = np.zeros(n_p, dtype=np.uint8)
    sign = 1.0 if T >= 0.0 else -1.0
    abs_T = abs(T)
    h_init = abs_T / max(n_steps, 1)
    h_min = max(abs_T * 1e-6, 1e-12)
    h_max = abs_T

    for i in prange(n_p):
        px = seeds[i, 0]
        py = seeds[i, 1]
        ok0, _, _ = _eval_vel_2d(px, py, t0, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
        if not ok0:
            continue
        inside_init[i] = 1
        t_cur = t0
        traveled = 0.0

        if not use_rkf45:
            h = sign * h_init
            for _ in range(n_steps):
                ok1, k1x, k1y = _eval_vel_2d(px, py, t_cur, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok1:
                    break
                ok2, k2x, k2y = _eval_vel_2d(px + 0.5 * h * k1x, py + 0.5 * h * k1y, t_cur + 0.5 * h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok2:
                    break
                ok3, k3x, k3y = _eval_vel_2d(px + 0.5 * h * k2x, py + 0.5 * h * k2y, t_cur + 0.5 * h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok3:
                    break
                ok4, k4x, k4y = _eval_vel_2d(px + h * k3x, py + h * k3y, t_cur + h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok4:
                    break
                px += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                py += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                t_cur += h
                traveled += abs(h)
        else:
            # Adaptive Runge-Kutta-Fehlberg 4(5)
            h_mag = h_init
            max_sub = max(n_steps * 20, 400)
            for _ in range(max_sub):
                rem = abs_T - traveled
                if rem <= 1e-12 * max(1.0, abs_T):
                    break
                if h_mag > rem:
                    h_mag = rem
                h = sign * h_mag

                ok1, k1x, k1y = _eval_vel_2d(px, py, t_cur, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok1:
                    break
                ok2, k2x, k2y = _eval_vel_2d(
                    px + h * (0.25 * k1x), py + h * (0.25 * k1y), t_cur + 0.25 * h,
                    coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                )
                ok3, k3x, k3y = (
                    _eval_vel_2d(
                        px + h * ((3.0 / 32.0) * k1x + (9.0 / 32.0) * k2x),
                        py + h * ((3.0 / 32.0) * k1y + (9.0 / 32.0) * k2y),
                        t_cur + (3.0 / 8.0) * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok2
                    else (False, 0.0, 0.0)
                )
                ok4, k4x, k4y = (
                    _eval_vel_2d(
                        px + h * ((1932.0 / 2197.0) * k1x - (7200.0 / 2197.0) * k2x + (7296.0 / 2197.0) * k3x),
                        py + h * ((1932.0 / 2197.0) * k1y - (7200.0 / 2197.0) * k2y + (7296.0 / 2197.0) * k3y),
                        t_cur + (12.0 / 13.0) * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok3
                    else (False, 0.0, 0.0)
                )
                ok5, k5x, k5y = (
                    _eval_vel_2d(
                        px + h * ((439.0 / 216.0) * k1x - 8.0 * k2x + (3680.0 / 513.0) * k3x - (845.0 / 4104.0) * k4x),
                        py + h * ((439.0 / 216.0) * k1y - 8.0 * k2y + (3680.0 / 513.0) * k3y - (845.0 / 4104.0) * k4y),
                        t_cur + h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok4
                    else (False, 0.0, 0.0)
                )
                ok6, k6x, k6y = (
                    _eval_vel_2d(
                        px + h * (-(8.0 / 27.0) * k1x + 2.0 * k2x - (3544.0 / 2565.0) * k3x + (1859.0 / 4104.0) * k4x - (11.0 / 40.0) * k5x),
                        py + h * (-(8.0 / 27.0) * k1y + 2.0 * k2y - (3544.0 / 2565.0) * k3y + (1859.0 / 4104.0) * k4y - (11.0 / 40.0) * k5y),
                        t_cur + 0.5 * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok5
                    else (False, 0.0, 0.0)
                )

                if not ok6:
                    if h_mag <= h_min * 1.01:
                        break
                    h_mag = max(h_min, 0.5 * h_mag)
                    continue

                # 5th-order solution & 4th-5th embedded error estimate
                nx = px + h * ((16.0 / 135.0) * k1x + (6656.0 / 12825.0) * k3x + (28561.0 / 56430.0) * k4x - (9.0 / 50.0) * k5x + (2.0 / 55.0) * k6x)
                ny = py + h * ((16.0 / 135.0) * k1y + (6656.0 / 12825.0) * k3y + (28561.0 / 56430.0) * k4y - (9.0 / 50.0) * k5y + (2.0 / 55.0) * k6y)
                ex = h * ((1.0 / 360.0) * k1x - (128.0 / 4275.0) * k3x - (2197.0 / 75240.0) * k4x + (1.0 / 50.0) * k5x + (2.0 / 55.0) * k6x)
                ey = h * ((1.0 / 360.0) * k1y - (128.0 / 4275.0) * k3y - (2197.0 / 75240.0) * k4y + (1.0 / 50.0) * k5y + (2.0 / 55.0) * k6y)

                scx = atol + rtol * max(abs(px), abs(nx))
                scy = atol + rtol * max(abs(py), abs(ny))
                err = np.sqrt(0.5 * ((ex / scx) ** 2 + (ey / scy) ** 2))
                if err <= 1.0 or h_mag <= h_min * 1.01:
                    px = nx
                    py = ny
                    t_cur += h
                    traveled += h_mag
                    fac = 2.0 if err < 1e-12 else min(2.0, max(0.25, 0.84 * (err ** -0.2)))
                    h_mag = min(h_max, max(h_min, h_mag * fac))
                else:
                    fac = max(0.2, min(0.5, 0.84 * (err ** -0.25)))
                    h_mag = max(h_min, h_mag * fac)

        end_pos[i, 0] = px
        end_pos[i, 1] = py
        t_eff[i] = traveled

    return end_pos, t_eff, inside_init


@njit(parallel=True, cache=True)
def _advect_particles_3d(
    seeds: NDArray[np.float64],
    t0: float,
    T: float,
    use_rkf45: bool,
    n_steps: int,
    rtol: float,
    atol: float,
    coords: NDArray[np.float64],
    simplices: NDArray[np.int64],
    times: NDArray[np.float64],
    vel_snaps: NDArray[np.float64],
    p_min: NDArray[np.float64],
    inv_h: NDArray[np.float64],
    n_bins: NDArray[np.int64],
    indptr: NDArray[np.int64],
    cells: NDArray[np.int64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint8]]:
    """Advect 3D Lagrangian particles over ``[t0, t0 + T]`` via RKF45 or RK4."""
    n_p = seeds.shape[0]
    end_pos = seeds.copy()
    t_eff = np.zeros(n_p, dtype=np.float64)
    inside_init = np.zeros(n_p, dtype=np.uint8)
    sign = 1.0 if T >= 0.0 else -1.0
    abs_T = abs(T)
    h_init = abs_T / max(n_steps, 1)
    h_min = max(abs_T * 1e-6, 1e-12)
    h_max = abs_T

    for i in prange(n_p):
        px = seeds[i, 0]
        py = seeds[i, 1]
        pz = seeds[i, 2]
        ok0, _, _, _ = _eval_vel_3d(px, py, pz, t0, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
        if not ok0:
            continue
        inside_init[i] = 1
        t_cur = t0
        traveled = 0.0

        if not use_rkf45:
            h = sign * h_init
            for _ in range(n_steps):
                ok1, k1x, k1y, k1z = _eval_vel_3d(px, py, pz, t_cur, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok1:
                    break
                ok2, k2x, k2y, k2z = _eval_vel_3d(px + 0.5 * h * k1x, py + 0.5 * h * k1y, pz + 0.5 * h * k1z, t_cur + 0.5 * h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok2:
                    break
                ok3, k3x, k3y, k3z = _eval_vel_3d(px + 0.5 * h * k2x, py + 0.5 * h * k2y, pz + 0.5 * h * k2z, t_cur + 0.5 * h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok3:
                    break
                ok4, k4x, k4y, k4z = _eval_vel_3d(px + h * k3x, py + h * k3y, pz + h * k3z, t_cur + h, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok4:
                    break
                px += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                py += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
                pz += (h / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
                t_cur += h
                traveled += abs(h)
        else:
            h_mag = h_init
            max_sub = max(n_steps * 20, 400)
            for _ in range(max_sub):
                rem = abs_T - traveled
                if rem <= 1e-12 * max(1.0, abs_T):
                    break
                if h_mag > rem:
                    h_mag = rem
                h = sign * h_mag

                ok1, k1x, k1y, k1z = _eval_vel_3d(px, py, pz, t_cur, coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells)
                if not ok1:
                    break
                ok2, k2x, k2y, k2z = _eval_vel_3d(
                    px + h * (0.25 * k1x), py + h * (0.25 * k1y), pz + h * (0.25 * k1z), t_cur + 0.25 * h,
                    coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                )
                ok3, k3x, k3y, k3z = (
                    _eval_vel_3d(
                        px + h * ((3.0 / 32.0) * k1x + (9.0 / 32.0) * k2x),
                        py + h * ((3.0 / 32.0) * k1y + (9.0 / 32.0) * k2y),
                        pz + h * ((3.0 / 32.0) * k1z + (9.0 / 32.0) * k2z),
                        t_cur + (3.0 / 8.0) * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok2
                    else (False, 0.0, 0.0, 0.0)
                )
                ok4, k4x, k4y, k4z = (
                    _eval_vel_3d(
                        px + h * ((1932.0 / 2197.0) * k1x - (7200.0 / 2197.0) * k2x + (7296.0 / 2197.0) * k3x),
                        py + h * ((1932.0 / 2197.0) * k1y - (7200.0 / 2197.0) * k2y + (7296.0 / 2197.0) * k3y),
                        pz + h * ((1932.0 / 2197.0) * k1z - (7200.0 / 2197.0) * k2z + (7296.0 / 2197.0) * k3z),
                        t_cur + (12.0 / 13.0) * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok3
                    else (False, 0.0, 0.0, 0.0)
                )
                ok5, k5x, k5y, k5z = (
                    _eval_vel_3d(
                        px + h * ((439.0 / 216.0) * k1x - 8.0 * k2x + (3680.0 / 513.0) * k3x - (845.0 / 4104.0) * k4x),
                        py + h * ((439.0 / 216.0) * k1y - 8.0 * k2y + (3680.0 / 513.0) * k3y - (845.0 / 4104.0) * k4y),
                        pz + h * ((439.0 / 216.0) * k1z - 8.0 * k2z + (3680.0 / 513.0) * k3z - (845.0 / 4104.0) * k4z),
                        t_cur + h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok4
                    else (False, 0.0, 0.0, 0.0)
                )
                ok6, k6x, k6y, k6z = (
                    _eval_vel_3d(
                        px + h * (-(8.0 / 27.0) * k1x + 2.0 * k2x - (3544.0 / 2565.0) * k3x + (1859.0 / 4104.0) * k4x - (11.0 / 40.0) * k5x),
                        py + h * (-(8.0 / 27.0) * k1y + 2.0 * k2y - (3544.0 / 2565.0) * k3y + (1859.0 / 4104.0) * k4y - (11.0 / 40.0) * k5y),
                        pz + h * (-(8.0 / 27.0) * k1z + 2.0 * k2z - (3544.0 / 2565.0) * k3z + (1859.0 / 4104.0) * k4z - (11.0 / 40.0) * k5z),
                        t_cur + 0.5 * h,
                        coords, simplices, times, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
                    )
                    if ok5
                    else (False, 0.0, 0.0, 0.0)
                )

                if not ok6:
                    if h_mag <= h_min * 1.01:
                        break
                    h_mag = max(h_min, 0.5 * h_mag)
                    continue

                nx = px + h * ((16.0 / 135.0) * k1x + (6656.0 / 12825.0) * k3x + (28561.0 / 56430.0) * k4x - (9.0 / 50.0) * k5x + (2.0 / 55.0) * k6x)
                ny = py + h * ((16.0 / 135.0) * k1y + (6656.0 / 12825.0) * k3y + (28561.0 / 56430.0) * k4y - (9.0 / 50.0) * k5y + (2.0 / 55.0) * k6y)
                nz = pz + h * ((16.0 / 135.0) * k1z + (6656.0 / 12825.0) * k3z + (28561.0 / 56430.0) * k4z - (9.0 / 50.0) * k5z + (2.0 / 55.0) * k6z)
                ex = h * ((1.0 / 360.0) * k1x - (128.0 / 4275.0) * k3x - (2197.0 / 75240.0) * k4x + (1.0 / 50.0) * k5x + (2.0 / 55.0) * k6x)
                ey = h * ((1.0 / 360.0) * k1y - (128.0 / 4275.0) * k3y - (2197.0 / 75240.0) * k4y + (1.0 / 50.0) * k5y + (2.0 / 55.0) * k6y)
                ez = h * ((1.0 / 360.0) * k1z - (128.0 / 4275.0) * k3z - (2197.0 / 75240.0) * k4z + (1.0 / 50.0) * k5z + (2.0 / 55.0) * k6z)

                scx = atol + rtol * max(abs(px), abs(nx))
                scy = atol + rtol * max(abs(py), abs(ny))
                scz = atol + rtol * max(abs(pz), abs(nz))
                err = np.sqrt((1.0 / 3.0) * ((ex / scx) ** 2 + (ey / scy) ** 2 + (ez / scz) ** 2))
                if err <= 1.0 or h_mag <= h_min * 1.01:
                    px = nx
                    py = ny
                    pz = nz
                    t_cur += h
                    traveled += h_mag
                    fac = 2.0 if err < 1e-12 else min(2.0, max(0.25, 0.84 * (err ** -0.2)))
                    h_mag = min(h_max, max(h_min, h_mag * fac))
                else:
                    fac = max(0.2, min(0.5, 0.84 * (err ** -0.25)))
                    h_mag = max(h_min, h_mag * fac)

        end_pos[i, 0] = px
        end_pos[i, 1] = py
        end_pos[i, 2] = pz
        t_eff[i] = traveled

    return end_pos, t_eff, inside_init


# ---------------------------------------------------------------------------
# Public API: compute_ftle & compute_ftle_from_vtu
# ---------------------------------------------------------------------------


def compute_ftle(
    geometry: Geometry,
    velocities: Union[NDArray[np.float64], Sequence[NDArray[np.float64]]],
    T: float,
    *,
    times: Optional[Sequence[float]] = None,
    t0: Optional[float] = None,
    dof_manager: Optional[DOFManager] = None,
    vel_field: str = "v",
    seed_points: Optional[NDArray[np.float64]] = None,
    integrator: Literal["rkf45", "rk4"] = "rkf45",
    n_steps: int = 20,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    perturbation_eps: Optional[float] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Compute Finite-Time Lyapunov Exponents (FTLE) on a 2D or 3D AWKT mesh.

    Supports both **steady flows** (pass a single velocity array or global DOF
    vector for streamline-based FTLE) and **transient flows** (pass a sequence
    or ``(n_times, n_nodes, dim)`` array together with ``times``).

    Parameters
    ----------
    geometry : Geometry
        2D or 3D mesh geometry.
    velocities : ndarray or sequence of ndarrays
        - Steady: nodal array ``(n_nodes, dim)`` (or 1D global DOF vector when
          ``dof_manager`` is provided).
        - Transient: ``(n_times, n_nodes, dim)`` array or list of nodal arrays
          (or list of 1D global DOF vectors when ``dof_manager`` is provided).
    T : float
        Integration horizon (``T > 0`` for forward/repelling LCS, ``T < 0`` for
        backward/attracting LCS). Must be non-zero.
    times : sequence of float, optional
        Timestamps corresponding to transient ``velocities``. Omit for steady
        streamline FTLE.
    t0 : float, optional
        Initial integration time (defaults to ``times[0]`` when ``T > 0`` or
        ``times[-1]`` when ``T < 0``, or ``0.0`` for steady flows).
    dof_manager : DOFManager, optional
        Used to extract ``vel_field`` when ``velocities`` contains 1D global DOF vectors.
    vel_field : str, default="v"
        Field name in ``dof_manager``.
    seed_points : ndarray of shape ``(M, dim)``, optional
        Custom tracer seed coordinates; defaults to all mesh nodes ``geometry.coords``.
    integrator : {"rkf45", "rk4"}, default="rkf45"
        Lagrangian advection scheme (adaptive Runge-Kutta-Fehlberg 4(5) or
        fixed-step 4th-order Runge-Kutta).
    n_steps : int, default=20
        Number of fixed steps (for ``"rk4"``) or initial step divisor ``|T| / n_steps``
        (for ``"rkf45"``).
    rtol, atol : float
        Relative and absolute tolerances for adaptive ``"rkf45"``.
    perturbation_eps : float, optional
        Finite-difference stencil spacing ``delta`` for the flow-map Jacobian
        ``F = d(phi)/dx_0`` (defaults to ``1e-4 * L_char``).

    Returns
    -------
    dict[str, ndarray]
        - ``"FTLE"``: ``(M,)`` Finite-Time Lyapunov Exponent field (``1 / s``).
        - ``"flow_map_end"``: ``(M, dim)`` advected end coordinates ``phi(x_0)``.
        - ``"flow_map_displacement"``: ``(M, dim)`` displacement ``phi(x_0) - x_0``.
        - ``"residence_time"``: ``(M,)`` actual time spent inside the domain before exit or ``|T|``.
    """
    dim = geometry.topological_dim
    if dim not in (2, 3):
        raise ValueError(f"compute_ftle supports 2D and 3D meshes; got topological_dim={dim}.")
    if T == 0.0 or not np.isfinite(T):
        raise ValueError(f"Integration horizon T must be finite and non-zero; got {T}.")
    int_norm = integrator.lower()
    if int_norm not in ("rkf45", "rk4"):
        raise ValueError(f"integrator must be 'rkf45' or 'rk4'; got {integrator!r}.")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1; got {n_steps}.")

    def _to_nodal(v_raw: NDArray[np.float64]) -> NDArray[np.float64]:
        arr = np.asarray(v_raw, dtype=np.float64)
        if arr.ndim == 1:
            if dof_manager is None:
                raise ValueError("dof_manager is required when passing 1D global DOF vectors.")
            arr = np.asarray(dof_manager.extract_field(arr, vel_field), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != geometry.n_nodes or arr.shape[1] < dim:
            raise ValueError(
                f"Nodal velocity must have shape ({geometry.n_nodes}, {dim}); got {arr.shape}."
            )
        return np.ascontiguousarray(arr[:, :dim], dtype=np.float64)

    # Normalize velocities into (n_times, n_nodes, dim)
    if isinstance(velocities, np.ndarray) and velocities.ndim == 3:
        vel_snaps = np.ascontiguousarray(velocities[:, :, :dim], dtype=np.float64)
    elif isinstance(velocities, np.ndarray) and velocities.ndim in (1, 2):
        vel_snaps = _to_nodal(velocities)[None, :, :]
    else:
        snap_list = [_to_nodal(v) for v in velocities]
        if not snap_list:
            raise ValueError("velocities sequence must not be empty.")
        vel_snaps = np.ascontiguousarray(np.stack(snap_list, axis=0), dtype=np.float64)

    n_snaps = vel_snaps.shape[0]
    if times is None:
        if n_snaps > 1:
            raise ValueError("times must be provided for multi-snapshot transient velocities.")
        times_arr = np.array([0.0], dtype=np.float64)
    else:
        times_arr = np.asarray(times, dtype=np.float64).ravel()
        if times_arr.size != n_snaps:
            raise ValueError(f"len(times)={times_arr.size} does not match n_snapshots={n_snaps}.")
        if n_snaps > 1 and np.any(np.diff(times_arr) <= 0.0):
            raise ValueError("times must be strictly increasing.")

    if t0 is None:
        t_start = float(times_arr[0] if T > 0.0 else times_arr[-1])
    else:
        t_start = float(t0)

    coords = np.ascontiguousarray(geometry.coords[:, :dim], dtype=np.float64)
    simplices = _decompose_to_simplices(geometry)
    p_min, inv_h, n_bins, indptr, cells = _build_spatial_hash(coords, simplices)

    seeds = coords if seed_points is None else np.ascontiguousarray(np.asarray(seed_points, dtype=np.float64)[:, :dim])
    n_seeds = seeds.shape[0]
    span = np.max(np.max(coords, axis=0) - np.min(coords, axis=0))
    eps = float(perturbation_eps) if perturbation_eps is not None else max(1e-4 * float(span), 1e-8)

    # Build (1 + 2*dim) perturbation stencil per seed: center, then (+/- e_d) for each axis
    n_per = 1 + 2 * dim
    stencil = np.empty((n_seeds * n_per, dim), dtype=np.float64)
    stencil[0::n_per] = seeds
    for d in range(dim):
        p_plus = seeds.copy()
        p_plus[:, d] += eps
        p_minus = seeds.copy()
        p_minus[:, d] -= eps
        stencil[1 + 2 * d :: n_per] = p_plus
        stencil[2 + 2 * d :: n_per] = p_minus

    use_rkf45 = int_norm == "rkf45"
    if dim == 2:
        end_all, teff_all, in_all = _advect_particles_2d(
            stencil, t_start, float(T), use_rkf45, int(n_steps), float(rtol), float(atol),
            coords, simplices, times_arr, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
        )
    else:
        end_all, teff_all, in_all = _advect_particles_3d(
            stencil, t_start, float(T), use_rkf45, int(n_steps), float(rtol), float(atol),
            coords, simplices, times_arr, vel_snaps, p_min, inv_h, n_bins, indptr, cells,
        )

    end_rs = end_all.reshape(n_seeds, n_per, dim)
    teff_rs = teff_all.reshape(n_seeds, n_per)
    in_rs = in_all.reshape(n_seeds, n_per)

    phi_c = end_rs[:, 0, :]
    t_res = teff_rs[:, 0]

    # Assemble flow-map Jacobian F[i, row, col] = d(phi_row) / d(x0_col)
    F = np.zeros((n_seeds, dim, dim), dtype=np.float64)
    for d in range(dim):
        p_pos = end_rs[:, 1 + 2 * d, :]
        p_neg = end_rs[:, 2 + 2 * d, :]
        ok_p = in_rs[:, 1 + 2 * d] == 1
        ok_m = in_rs[:, 2 + 2 * d] == 1
        ok_c = in_rs[:, 0] == 1

        both = ok_p & ok_m
        only_p = ok_p & (~ok_m) & ok_c
        only_m = (~ok_p) & ok_m & ok_c

        col = np.zeros((n_seeds, dim), dtype=np.float64)
        col[both] = (p_pos[both] - p_neg[both]) / (2.0 * eps)
        col[only_p] = (p_pos[only_p] - phi_c[only_p]) / eps
        col[only_m] = (phi_c[only_m] - p_neg[only_m]) / eps
        # Fallback to identity column if isolated point had no valid stencil
        none_ok = ~(both | only_p | only_m)
        col[none_ok, d] = 1.0
        F[:, :, d] = col

    # Right Cauchy-Green tensor C = F^T F; FTLE = ln(sqrt(lambda_max(C))) / |T_eff|
    C = np.einsum("nji,njk->nik", F, F)
    C = 0.5 * (C + np.swapaxes(C, -1, -2))
    lam_max = np.maximum(np.linalg.eigvalsh(C)[:, -1], 1.0)
    denom = np.where(t_res > 1e-12, t_res, abs(float(T)))
    ftle = np.where(t_res > 1e-12, (0.5 / denom) * np.log(lam_max), 0.0)

    return {
        "FTLE": ftle,
        "flow_map_end": phi_c,
        "flow_map_displacement": phi_c - seeds,
        "residence_time": t_res,
    }


def compute_ftle_from_vtu(
    vtu_or_pvd: Union[str, Path, Sequence[Tuple[float, Union[str, Path]]]],
    T: float,
    *,
    velocity_field: str = "velocity",
    t0: Optional[float] = None,
    integrator: Literal["rkf45", "rk4"] = "rkf45",
    n_steps: int = 20,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    perturbation_eps: Optional[float] = None,
    field_name: str = "FTLE",
    append_to_vtu: bool = True,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Compute FTLE directly from an existing ``.vtu`` (steady) or ``.pvd`` (transient) without re-solving.

    When ``append_to_vtu=True`` (default), writes ``field_name`` (default ``"FTLE"``)
    and ``"residence_time"`` directly into the target ``.vtu`` file (or ``output_path``),
    preserving all existing fields.
    """
    target_vtu: Path
    times_seq: Optional[List[float]] = None

    if isinstance(vtu_or_pvd, (str, Path)):
        p = Path(vtu_or_pvd)
        if p.suffix.lower() == ".pvd":
            entries = read_pvd(p)
            if not entries:
                raise ValueError(f"PVD file '{p}' contains no DataSet entries.")
            geom, first_pd = read_vtu_geometry(entries[0][1])
            if velocity_field not in first_pd:
                raise KeyError(
                    f"Velocity field '{velocity_field}' not found in '{entries[0][1]}'. "
                    f"Available: {list(first_pd.keys())}"
                )
            times_seq = [t for t, _ in entries]
            vel_list = [first_pd[velocity_field]]
            for _, vtu_i in entries[1:]:
                _, pd_i = read_vtu_geometry(vtu_i, spatial_dim=geom.spatial_dim)
                vel_list.append(pd_i[velocity_field])
            velocities: Union[NDArray[np.float64], Sequence[NDArray[np.float64]]] = vel_list
            # Target snapshot closest to t0 (or first/last based on sign of T)
            t_ref = float(t0) if t0 is not None else (times_seq[0] if T > 0.0 else times_seq[-1])
            best_idx = int(np.argmin(np.abs(np.asarray(times_seq) - t_ref)))
            target_vtu = entries[best_idx][1]
        else:
            geom, pdata = read_vtu_geometry(p)
            if velocity_field not in pdata:
                raise KeyError(
                    f"Velocity field '{velocity_field}' not found in '{p}'. "
                    f"Available: {list(pdata.keys())}"
                )
            velocities = pdata[velocity_field]
            target_vtu = p
    else:
        entries = [(float(t), Path(fp)) for t, fp in vtu_or_pvd]
        if not entries:
            raise ValueError("Empty (time, vtu_path) sequence provided.")
        geom, first_pd = read_vtu_geometry(entries[0][1])
        times_seq = [t for t, _ in entries]
        vel_list = [first_pd[velocity_field]]
        for _, vtu_i in entries[1:]:
            _, pd_i = read_vtu_geometry(vtu_i, spatial_dim=geom.spatial_dim)
            vel_list.append(pd_i[velocity_field])
        velocities = vel_list
        t_ref = float(t0) if t0 is not None else (times_seq[0] if T > 0.0 else times_seq[-1])
        best_idx = int(np.argmin(np.abs(np.asarray(times_seq) - t_ref)))
        target_vtu = entries[best_idx][1]

    res = compute_ftle(
        geom,
        velocities,
        T,
        times=times_seq,
        t0=t0,
        integrator=integrator,
        n_steps=n_steps,
        rtol=rtol,
        atol=atol,
        perturbation_eps=perturbation_eps,
    )

    if append_to_vtu:
        append_vtu_fields(
            target_vtu,
            point_data={
                field_name: res["FTLE"],
                f"{field_name}_residence_time": res["residence_time"],
            },
            output_path=output_path,
        )
    return res
