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

"""Shared turbulence helpers: smooth positivity, exact 2D/3D wall distance, and eddy-viscosity formulas."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from awkt.assembly.numba_kernels import njit
from awkt.mesh.geometry import Geometry, TagIdentifier
from awkt.weak_forms.base import ElementEvalContext


WallDistanceSource = Union[
    float,
    Callable[[NDArray[np.float64]], NDArray[np.float64]],
    Callable[[NDArray[np.float64], float], NDArray[np.float64]],
]


def _smooth_pos(x: NDArray[np.float64], eps: float = 1e-12) -> NDArray[np.float64]:
    """Smooth C-infinity strictly positive ``max(x, 0)`` approximation."""
    return 0.5 * (x + np.sqrt(x * x + eps * eps))


def _smooth_max(
    a: NDArray[np.float64], b: Union[float, NDArray[np.float64]], eps: float = 1e-12
) -> NDArray[np.float64]:
    """Smooth C-infinity approximation to ``max(a, b)``."""
    return b + _smooth_pos(a - b, eps=eps)


@njit(cache=True)
def _exact_dist_segments_2d(
    pts: NDArray[np.float64],
    seg_a: NDArray[np.float64],
    seg_b: NDArray[np.float64],
    ub_sq: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact Euclidean distance from 2D query points to 2D wall line segments."""
    n_pts = pts.shape[0]
    n_seg = seg_a.shape[0]
    out = np.empty(n_pts, dtype=np.float64)

    # Precompute segment AABBs and edge vectors
    min_x = np.empty(n_seg, dtype=np.float64)
    max_x = np.empty(n_seg, dtype=np.float64)
    min_y = np.empty(n_seg, dtype=np.float64)
    max_y = np.empty(n_seg, dtype=np.float64)
    ab_x = np.empty(n_seg, dtype=np.float64)
    ab_y = np.empty(n_seg, dtype=np.float64)
    ab_len2 = np.empty(n_seg, dtype=np.float64)
    for s in range(n_seg):
        ax = seg_a[s, 0]
        ay = seg_a[s, 1]
        bx = seg_b[s, 0]
        by = seg_b[s, 1]
        min_x[s] = ax if ax < bx else bx
        max_x[s] = ax if ax > bx else bx
        min_y[s] = ay if ay < by else by
        max_y[s] = ay if ay > by else by
        dx = bx - ax
        dy = by - ay
        ab_x[s] = dx
        ab_y[s] = dy
        ab_len2[s] = dx * dx + dy * dy

    for i in range(n_pts):
        px = pts[i, 0]
        py = pts[i, 1]
        best = ub_sq[i]
        for s in range(n_seg):
            # Cheap AABB lower bound
            dx_box = 0.0
            if px < min_x[s]:
                dx_box = min_x[s] - px
            elif px > max_x[s]:
                dx_box = px - max_x[s]
            dy_box = 0.0
            if py < min_y[s]:
                dy_box = min_y[s] - py
            elif py > max_y[s]:
                dy_box = py - max_y[s]
            if dx_box * dx_box + dy_box * dy_box >= best:
                continue

            apx = px - seg_a[s, 0]
            apy = py - seg_a[s, 1]
            l2 = ab_len2[s]
            if l2 > 0.0:
                t = (apx * ab_x[s] + apy * ab_y[s]) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.0
            rx = apx - t * ab_x[s]
            ry = apy - t * ab_y[s]
            d2 = rx * rx + ry * ry
            if d2 < best:
                best = d2
        out[i] = np.sqrt(best)
    return out


@njit(cache=True)
def _exact_dist_triangles_3d(
    pts: NDArray[np.float64],
    tri_a: NDArray[np.float64],
    tri_b: NDArray[np.float64],
    tri_c: NDArray[np.float64],
    ub_sq: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact Euclidean distance from 3D query points to 3D wall triangles (Ericson Voronoi regions)."""
    n_pts = pts.shape[0]
    n_tri = tri_a.shape[0]
    out = np.empty(n_pts, dtype=np.float64)

    min_x = np.empty(n_tri, dtype=np.float64)
    max_x = np.empty(n_tri, dtype=np.float64)
    min_y = np.empty(n_tri, dtype=np.float64)
    max_y = np.empty(n_tri, dtype=np.float64)
    min_z = np.empty(n_tri, dtype=np.float64)
    max_z = np.empty(n_tri, dtype=np.float64)
    for k in range(n_tri):
        ax, ay, az = tri_a[k, 0], tri_a[k, 1], tri_a[k, 2]
        bx, by, bz = tri_b[k, 0], tri_b[k, 1], tri_b[k, 2]
        cx, cy, cz = tri_c[k, 0], tri_c[k, 1], tri_c[k, 2]
        min_x[k] = min(ax, min(bx, cx))
        max_x[k] = max(ax, max(bx, cx))
        min_y[k] = min(ay, min(by, cy))
        max_y[k] = max(ay, max(by, cy))
        min_z[k] = min(az, min(bz, cz))
        max_z[k] = max(az, max(bz, cz))

    for i in range(n_pts):
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        best = ub_sq[i]
        for k in range(n_tri):
            dx_box = 0.0
            if px < min_x[k]:
                dx_box = min_x[k] - px
            elif px > max_x[k]:
                dx_box = px - max_x[k]
            dy_box = 0.0
            if py < min_y[k]:
                dy_box = min_y[k] - py
            elif py > max_y[k]:
                dy_box = py - max_y[k]
            dz_box = 0.0
            if pz < min_z[k]:
                dz_box = min_z[k] - pz
            elif pz > max_z[k]:
                dz_box = pz - max_z[k]
            if dx_box * dx_box + dy_box * dy_box + dz_box * dz_box >= best:
                continue

            ax, ay, az = tri_a[k, 0], tri_a[k, 1], tri_a[k, 2]
            bx, by, bz = tri_b[k, 0], tri_b[k, 1], tri_b[k, 2]
            cx, cy, cz = tri_c[k, 0], tri_c[k, 1], tri_c[k, 2]
            abx, aby, abz = bx - ax, by - ay, bz - az
            acx, acy, acz = cx - ax, cy - ay, cz - az
            apx, apy, apz = px - ax, py - ay, pz - az

            d1 = abx * apx + aby * apy + abz * apz
            d2 = acx * apx + acy * apy + acz * apz
            if d1 <= 0.0 and d2 <= 0.0:
                qx, qy, qz = ax, ay, az
            else:
                bpx, bpy, bpz = px - bx, py - by, pz - bz
                d3 = abx * bpx + aby * bpy + abz * bpz
                d4 = acx * bpx + acy * bpy + acz * bpz
                if d3 >= 0.0 and d4 <= d3:
                    qx, qy, qz = bx, by, bz
                else:
                    vc = d1 * d4 - d3 * d2
                    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                        v = d1 / (d1 - d3)
                        qx, qy, qz = ax + v * abx, ay + v * aby, az + v * abz
                    else:
                        cpx, cpy, cpz = px - cx, py - cy, pz - cz
                        d5 = abx * cpx + aby * cpy + abz * cpz
                        d6 = acx * cpx + acy * cpy + acz * cpz
                        if d6 >= 0.0 and d5 <= d6:
                            qx, qy, qz = cx, cy, cz
                        else:
                            vb = d5 * d2 - d1 * d6
                            if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                                w = d2 / (d2 - d6)
                                qx, qy, qz = ax + w * acx, ay + w * acy, az + w * acz
                            else:
                                va = d3 * d6 - d5 * d4
                                if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                                    w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                                    qx = bx + w * (cx - bx)
                                    qy = by + w * (cy - by)
                                    qz = bz + w * (cz - bz)
                                else:
                                    denom = 1.0 / (va + vb + vc)
                                    v = vb * denom
                                    w = vc * denom
                                    qx = ax + v * abx + w * acx
                                    qy = ay + v * aby + w * acy
                                    qz = az + v * abz + w * acz

            rx, ry, rz = px - qx, py - qy, pz - qz
            d2_val = rx * rx + ry * ry + rz * rz
            if d2_val < best:
                best = d2_val
        out[i] = np.sqrt(best)
    return out


def _extract_wall_primitives(
    geometry: Geometry, wall_boundaries: Sequence[TagIdentifier]
) -> Tuple[NDArray[np.float64], Optional[Tuple[NDArray[np.float64], ...]]]:
    """Extract wall vertices (for KD-tree upper bound) and exact facet primitives (segments/triangles)."""
    b_dim = max(geometry.spatial_dim - 1, 0)
    target_tags = {geometry.resolve_tag(t, dim=b_dim) for t in wall_boundaries}
    if not target_tags:
        raise ValueError("wall_boundaries must contain at least one boundary tag or name.")

    d = geometry.spatial_dim
    pts_chunks: list[NDArray[np.float64]] = []
    seg_a_chunks: list[NDArray[np.float64]] = []
    seg_b_chunks: list[NDArray[np.float64]] = []
    tri_a_chunks: list[NDArray[np.float64]] = []
    tri_b_chunks: list[NDArray[np.float64]] = []
    tri_c_chunks: list[NDArray[np.float64]] = []

    for blk in geometry.blocks:
        if blk.ref_dim != b_dim:
            continue
        mask = np.isin(blk.physical_tags, list(target_tags))
        if not np.any(mask):
            continue
        elems = blk.connectivity[mask]
        elem_coords = geometry.coords[elems]  # (E, N, d)
        pts_chunks.append(elem_coords.reshape(-1, d))

        if d == 2 and b_dim == 1:
            if blk.cell_type == "line3":
                # Split quadratic edge into two sub-segments through mid-node 2
                seg_a_chunks.append(elem_coords[:, 0, :])
                seg_b_chunks.append(elem_coords[:, 2, :])
                seg_a_chunks.append(elem_coords[:, 2, :])
                seg_b_chunks.append(elem_coords[:, 1, :])
            else:
                seg_a_chunks.append(elem_coords[:, 0, :])
                seg_b_chunks.append(elem_coords[:, 1, :])
        elif d == 3 and b_dim == 2:
            if blk.cell_type == "tri3":
                tri_a_chunks.append(elem_coords[:, 0, :])
                tri_b_chunks.append(elem_coords[:, 1, :])
                tri_c_chunks.append(elem_coords[:, 2, :])
            elif blk.cell_type == "tri6":
                for i0, i1, i2 in ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)):
                    tri_a_chunks.append(elem_coords[:, i0, :])
                    tri_b_chunks.append(elem_coords[:, i1, :])
                    tri_c_chunks.append(elem_coords[:, i2, :])
            elif blk.cell_type == "quad4":
                for i0, i1, i2 in ((0, 1, 2), (0, 2, 3)):
                    tri_a_chunks.append(elem_coords[:, i0, :])
                    tri_b_chunks.append(elem_coords[:, i1, :])
                    tri_c_chunks.append(elem_coords[:, i2, :])
            elif blk.cell_type == "quad9":
                for i0, i1, i2 in (
                    (0, 4, 8), (4, 1, 8), (1, 5, 8), (5, 2, 8),
                    (2, 6, 8), (6, 3, 8), (3, 7, 8), (7, 0, 8),
                ):
                    tri_a_chunks.append(elem_coords[:, i0, :])
                    tri_b_chunks.append(elem_coords[:, i1, :])
                    tri_c_chunks.append(elem_coords[:, i2, :])
            elif blk.cell_type == "quad8":
                for i0, i1, i2 in (
                    (0, 4, 7), (4, 1, 5), (5, 2, 6), (6, 3, 7), (4, 5, 6), (4, 6, 7),
                ):
                    tri_a_chunks.append(elem_coords[:, i0, :])
                    tri_b_chunks.append(elem_coords[:, i1, :])
                    tri_c_chunks.append(elem_coords[:, i2, :])

    if not pts_chunks:
        raise ValueError(f"No boundary elements found matching wall_boundaries={wall_boundaries!r}.")
    wall_pts = np.unique(np.vstack(pts_chunks), axis=0)
    if d == 2 and seg_a_chunks:
        return wall_pts, (
            np.ascontiguousarray(np.vstack(seg_a_chunks), dtype=np.float64),
            np.ascontiguousarray(np.vstack(seg_b_chunks), dtype=np.float64),
        )
    if d == 3 and tri_a_chunks:
        return wall_pts, (
            np.ascontiguousarray(np.vstack(tri_a_chunks), dtype=np.float64),
            np.ascontiguousarray(np.vstack(tri_b_chunks), dtype=np.float64),
            np.ascontiguousarray(np.vstack(tri_c_chunks), dtype=np.float64),
        )
    return wall_pts, None


def make_wall_distance_callable(
    geometry: Geometry,
    wall_boundaries: Sequence[TagIdentifier],
    min_dist: float = 1e-9,
    wall_offset: float = 0.0,
) -> Callable[[NDArray[np.float64], float], NDArray[np.float64]]:
    """Build a callable returning exact Euclidean distance to ``wall_boundaries`` facets.

    Args:
        geometry: Mesh geometry containing wall boundary elements.
        wall_boundaries: Boundary physical tag IDs or names representing solid walls.
        min_dist: Minimum positive distance floor (default ``1e-9``).
        wall_offset: Optional non-negative log-layer offset added to every queried
            distance (``d_w,eff = d_w + wall_offset``). Set ``wall_offset=y_wall``
            when pairing with :class:`TurbulentWallLawBCForm` so wall-function
            boundaries do not trigger a ``1 / d_w^2`` singularity.
    """
    offset = float(wall_offset)
    if offset < 0.0:
        raise ValueError(f"wall_offset must be >= 0.0, got {wall_offset}.")
    wall_pts, primitives = _extract_wall_primitives(geometry, wall_boundaries)
    tree = cKDTree(wall_pts)
    d = geometry.spatial_dim
    floor = float(min_dist)

    def _eval_wall_distance(coords: NDArray[np.float64], time: float = 0.0) -> NDArray[np.float64]:
        """Query exact nearest-wall Euclidean distance to wall segments (2D) or triangles (3D)."""
        _ = time
        arr = np.asarray(coords, dtype=np.float64)
        orig_shape = arr.shape[:-1]
        pts = np.ascontiguousarray(arr.reshape(-1, d), dtype=np.float64)
        ub_dists, _ = tree.query(pts)
        if primitives is None:
            return np.maximum(ub_dists + offset, floor).reshape(orig_shape)
        ub_sq = np.ascontiguousarray(ub_dists * ub_dists + 1e-30, dtype=np.float64)
        if d == 2:
            dists = _exact_dist_segments_2d(pts, primitives[0], primitives[1], ub_sq)
        else:
            dists = _exact_dist_triangles_3d(pts, primitives[0], primitives[1], primitives[2], ub_sq)
        return np.maximum(dists + offset, floor).reshape(orig_shape)

    return _eval_wall_distance


def compute_wall_distance(
    geometry: Geometry,
    wall_boundaries: Sequence[TagIdentifier],
    min_dist: float = 0.0,
    wall_offset: float = 0.0,
) -> NDArray[np.float64]:
    """Compute nodal Euclidean wall distance ``d_w + wall_offset`` from ``wall_boundaries``."""
    fn = make_wall_distance_callable(
        geometry, wall_boundaries, min_dist=min_dist, wall_offset=wall_offset
    )
    return fn(geometry.coords, 0.0)


def _eval_wall_distance_from_ctx(
    ctx: ElementEvalContext,
    wall_distance: Optional[WallDistanceSource],
    min_dist: float = 1e-8,
) -> NDArray[np.float64]:
    """Evaluate wall distance ``(E, Q)`` from ``wall_distance`` callable/scalar or ``MaterialDB``."""
    if wall_distance is not None:
        if callable(wall_distance):
            try:
                vals = wall_distance(ctx.coords, ctx.time)  # type: ignore[call-arg]
            except TypeError:
                vals = wall_distance(ctx.coords)  # type: ignore[call-arg]
            return np.maximum(np.asarray(vals, dtype=np.float64), min_dist)
        return np.full((ctx.n_elem, ctx.n_qp), max(float(wall_distance), min_dist), dtype=np.float64)

    for key in ("wall_distance", "d_w"):
        if ctx.material.has(key):
            return np.maximum(
                ctx.material.evaluate(
                    key,
                    n_elem=ctx.n_elem,
                    n_qp=ctx.n_qp,
                    fields=ctx.field_values,
                    coords=ctx.coords,
                    time=ctx.time,
                ),
                min_dist,
            )
    raise ValueError(
        "RANS turbulence weak form requires wall distance: pass `wall_distance=make_wall_distance_callable(...)` "
        "or assign `'wall_distance'` / `'d_w'` in MaterialDB."
    )


def _eval_molecular_rho_mu(
    ctx: ElementEvalContext,
    rho_override: Optional[float],
    mu_override: Optional[float],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate fluid density ``rho`` and molecular dynamic viscosity ``mu``."""
    if rho_override is not None:
        rho = np.full((ctx.n_elem, ctx.n_qp), rho_override, dtype=np.float64)
    else:
        rho = ctx.material.evaluate(
            "rho",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )
    if mu_override is not None:
        mu = np.full((ctx.n_elem, ctx.n_qp), mu_override, dtype=np.float64)
    else:
        mu = ctx.material.evaluate(
            "mu",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
        )
    return rho, mu



def _sa_eddy_viscosity(
    nu_tilde: NDArray[np.float64], rho: NDArray[np.float64], mu: NDArray[np.float64]
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute SA eddy viscosity ``mu_t`` and ``d(mu_t)/d(nu_tilde)`` smoothly across ``nu_tilde = 0``."""
    c_v1_cube = 7.1**3
    nu_mol = mu / np.maximum(rho, 1e-16)
    chi = nu_tilde / np.maximum(nu_mol, 1e-20)
    pos = chi > 0.0
    chi_pos = np.where(pos, chi, 0.0)
    chi3 = chi_pos**3
    denom = chi3 + c_v1_cube
    f_v1 = np.where(pos, chi3 / denom, 0.0)
    # df_v1 / dchi = 3 * chi^2 * c_v1^3 / (chi^3 + c_v1^3)^2
    df_v1 = np.where(pos, 3.0 * (chi_pos**2) * c_v1_cube / (denom * denom), 0.0)
    mu_t = np.where(pos, rho * nu_tilde * f_v1, 0.0)
    dmu_dnt = np.where(pos, rho * (f_v1 + chi_pos * df_v1), 0.0)
    return mu_t, dmu_dnt


def _decode_omega(w_raw: NDArray[np.float64], log_omega: bool) -> NDArray[np.float64]:
    """Decode physical specific dissipation rate ``omega`` from raw DOF (``omega`` or ``ln(omega)``)."""
    if not log_omega:
        return w_raw
    return np.exp(np.clip(w_raw, -15.0, 25.0))


def _sst_eddy_viscosity_and_blend(
    k_val: NDArray[np.float64],
    omega_val: NDArray[np.float64],
    grad_v: NDArray[np.float64],
    d_w: NDArray[np.float64],
    rho: NDArray[np.float64],
    mu: NDArray[np.float64],
    k_reg: float = 1e-10,
    omega_min: float = 1e-3,
    s_reg: float = 1e-8,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute Menter SST ``(mu_t, k_pos, w_pos, f2)`` using smooth realizable bounds."""
    nu_mol = mu / np.maximum(rho, 1e-16)
    k_pos = _smooth_pos(k_val, eps=k_reg)
    w_pos = _smooth_max(omega_val, omega_min, eps=0.05 * omega_min)
    eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
    s_mag = np.sqrt(2.0 * np.sum(eps * eps, axis=(-2, -1)) + s_reg * s_reg)

    arg2 = np.maximum(2.0 * np.sqrt(k_pos) / (0.09 * w_pos * d_w), 500.0 * nu_mol / (d_w * d_w * w_pos))
    arg2_cap = np.minimum(arg2, 20.0)
    f2 = np.tanh(arg2_cap * arg2_cap)

    a1 = 0.31
    denom = _smooth_max(a1 * w_pos, s_mag * f2, eps=1e-8)
    mu_t = rho * a1 * k_pos / denom
    return mu_t, k_pos, w_pos, f2


