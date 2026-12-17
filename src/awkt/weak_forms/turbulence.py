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

"""Turbulence modeling: algebraic LES (Smagorinsky, WALE, Vreman), wall helpers, SA & k-omega SST."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple, Union
from numba import njit
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from awkt.mesh.geometry import Geometry, TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm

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


# ==============================================================================
# Phase A: Algebraic LES (Smagorinsky, WALE, Vreman)
# ==============================================================================


class LESNavierStokesForm(IncompressibleNavierStokesForm):
    """Incompressible Navier-Stokes with algebraic subgrid-scale LES eddy viscosity.

    Supports three standard subgrid models:
        - ``"smagorinsky"``: ``mu_t = rho * (C_s * Delta)^2 * |S|`` with exact analytical
          ``dmu_t / d(grad v)`` Newton tangent.
        - ``"wale"`` (Nicoud & Ducros 1999): traceless velocity-gradient squared operator
          recovering near-wall ``y^3`` scaling automatically.
        - ``"vreman"`` (Vreman 2004): invariant-based eddy viscosity that vanishes cleanly
          in zero-vorticity and pure laminar planar shear flows.

    Note:
        WALE and Vreman intentionally use a Picard-frozen ``mu_t`` in the momentum
        Jacobian (omitting ``dmu_t / d(grad v)``), which is standard practice for
        transient LES because their asymmetric velocity-gradient derivatives can
        make the tangent indefinite and hurt iterative linear solvers while leaving
        the residual exact.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        model: str = "smagorinsky",
        cs: float = 0.17,
        cw: float = 0.325,
        cv: float = 0.07,
        mu: Optional[float] = None,
        gdot_reg: float = 1e-8,
        name: str = "les_navier_stokes",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        variable_viscosity_stabilization: bool = True,
    ) -> None:
        """Initialize LES incompressible Navier-Stokes weak form."""
        model_norm = model.lower()
        if model_norm not in ("smagorinsky", "wale", "vreman"):
            raise ValueError(f"Unknown LES model {model!r}; expected 'smagorinsky', 'wale', or 'vreman'.")
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            mu=mu,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.model = model_norm
        self.cs = float(cs)
        self.cw = float(cw)
        self.cv = float(cv)
        self.gdot_reg = float(gdot_reg)

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Return ``(mu_mol + mu_t, dmu_dgdot / gdot, eps)`` for the chosen LES model."""
        d = ctx.spatial_dim
        mu_mol = self._eval_mu(ctx)
        rho = ctx.material.evaluate(
            "rho",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )
        vol = np.sum(ctx.jxw, axis=1)
        delta = np.power(np.maximum(vol, 1e-30), 1.0 / d)[:, None]
        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))

        if self.model == "smagorinsky":
            gdot = np.sqrt(2.0 * np.sum(eps * eps, axis=(-2, -1)) + self.gdot_reg * self.gdot_reg)
            coeff = rho * (self.cs * delta) ** 2
            mu_t = coeff * gdot
            return mu_mol + mu_t, coeff / gdot, eps

        if self.model == "wale":
            # Embed 2D velocity gradient into 3D so the 1/3 deviatoric trace does not
            # annihilate S^d for divergence-free 2D flows (where G^2 = -det(G) * I_2).
            g_sq = np.einsum("eqik,eqkj->eqij", grad_v, grad_v)
            tr_gsq = np.einsum("eqii->eq", g_sq)
            eye_d = np.eye(d, dtype=np.float64)[None, None, :, :]
            s_d = 0.5 * (g_sq + np.swapaxes(g_sq, -1, -2)) - (tr_gsq / 3.0)[..., None, None] * eye_d
            sd2 = np.sum(s_d * s_d, axis=(-2, -1))
            if d == 2:
                # Out-of-plane (z,z) deviatoric component: -tr(G^2) / 3
                sd2 = sd2 + (tr_gsq / 3.0) ** 2
            sd2 = np.maximum(sd2, 0.0)
            s2 = np.maximum(np.sum(eps * eps, axis=(-2, -1)), 0.0)
            num = np.power(sd2, 1.5)
            den = np.power(s2, 2.5) + np.power(sd2, 1.25) + 1e-24
            mu_t = rho * (self.cw * delta) ** 2 * (num / den)
            return mu_mol + mu_t, None, None

        # Vreman (2004): beta = Delta^2 * alpha^T alpha; B_beta = 0.5 * (tr(beta)^2 - tr(beta^2))
        beta = (delta * delta)[..., None, None] * np.einsum("eqki,eqkj->eqij", grad_v, grad_v)
        tr_b = np.einsum("eqii->eq", beta)
        tr_b2 = np.sum(beta * beta, axis=(-2, -1))
        b_beta = np.maximum(0.5 * (tr_b * tr_b - tr_b2), 0.0)
        alpha_sq = np.sum(grad_v * grad_v, axis=(-2, -1))
        ratio = np.where(alpha_sq > 1e-24, b_beta / np.maximum(alpha_sq, 1e-24), 0.0)
        mu_t = rho * self.cv * np.sqrt(ratio)
        return mu_mol + mu_t, None, None


# ==============================================================================
# Phase B: Wall-Law Boundary Form (Reichardt Smooth Law of the Wall)
# ==============================================================================


def _solve_reichardt_friction_vel(
    u_tang: NDArray[np.float64],
    y_wall: float,
    nu: NDArray[np.float64],
    kappa: float = 0.41,
) -> NDArray[np.float64]:
    """Solve ``u_tang = u_tau * u+(u_tau * y_wall / nu)`` via Reichardt's smooth wall law."""
    # Start from laminar viscous sublayer estimate or log-law estimate
    u_tau = np.sqrt(np.maximum(nu * u_tang / max(y_wall, 1e-9), 1e-20))
    for _ in range(6):
        y_p = np.maximum(u_tau * y_wall / np.maximum(nu, 1e-16), 1e-12)
        e1 = np.exp(-y_p / 11.0)
        e2 = np.exp(-y_p / 3.0)
        u_plus = (1.0 / kappa) * np.log1p(kappa * y_p) + 7.8 * (1.0 - e1 - (y_p / 11.0) * e2)
        du_dy = 1.0 / (1.0 + kappa * y_p) + 7.8 * (e1 / 11.0 - (1.0 / 11.0) * e2 * (1.0 - y_p / 3.0))
        f = u_tau * u_plus - u_tang
        df = u_plus + y_p * du_dy
        u_tau = np.maximum(u_tau - f / np.maximum(df, 1e-12), 1e-12)
    return u_tau


class TurbulentWallLawBCForm(WeakForm):
    """Tangential wall-shear traction boundary form using Reichardt's smooth law of the wall.

    Adds boundary resistance ``int_Gamma rho * u_tau^2 * (v_t / |v_t|) . w dGamma``
    on wall patches for coarse boundary-layer meshes that do not resolve ``y+ ~ 1``.
    Optional ``normal_penalty`` weakly enforces impermeability ``v . n = 0``.
    """

    def __init__(
        self,
        vel_field: str = "v",
        domains: Sequence[TagIdentifier] = (),
        y_wall: float = 1e-3,
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        kappa: float = 0.41,
        normal_penalty: float = 0.0,
        u_reg: float = 1e-8,
        wall_velocity: Optional[Union[Sequence[float], Callable[..., NDArray[np.float64]]]] = None,
        name: str = "turbulent_wall_law_bc",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize smooth wall-function traction boundary weak form.

        Args:
            wall_velocity: Optional moving/rotating wall velocity vector ``(d,)`` or
                callable ``fn(coords[, time]) -> (..., d)``. When provided, wall shear
                and impermeability act on the relative velocity ``v - v_wall``.
        """
        super().__init__(
            name=name,
            fields=(vel_field,),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.y_wall = float(y_wall)
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.kappa = float(kappa)
        self.normal_penalty = float(normal_penalty)
        self.u_reg = float(u_reg)
        self.wall_velocity = wall_velocity

    def _eval_wall_velocity(self, ctx: ElementEvalContext) -> Optional[NDArray[np.float64]]:
        """Evaluate optional wall velocity ``(E, Q, d)`` at boundary quadrature points."""
        if self.wall_velocity is None:
            return None
        if callable(self.wall_velocity):
            try:
                vw = self.wall_velocity(ctx.coords, ctx.time)
            except TypeError:
                vw = self.wall_velocity(ctx.coords)
            vw_arr = np.asarray(vw, dtype=np.float64)
            return np.broadcast_to(vw_arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim))
        vw_arr = np.asarray(self.wall_velocity, dtype=np.float64)
        return np.broadcast_to(vw_arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim))

    def _assemble_bc(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble wall shear residual and finite-difference-consistent tangent."""
        if ctx.normals is None:
            raise ValueError("TurbulentWallLawBCForm requires boundary element normals.")
        v = ctx.field_values[self.vel_field]  # (E, Q, d)
        n = ctx.normals
        d = ctx.spatial_dim
        rho, mu = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        nu = mu / np.maximum(rho, 1e-16)
        v_wall = self._eval_wall_velocity(ctx)

        def _traction(v_loc: NDArray[np.float64]) -> NDArray[np.float64]:
            """Evaluate opposing tangential wall shear + optional normal impermeability penalty."""
            v_rel = v_loc - v_wall if v_wall is not None else v_loc
            vn = np.einsum("eqi,eqi->eq", v_rel, n)
            v_tang = v_rel - vn[..., None] * n
            u_tang_sq = np.sum(v_tang * v_tang, axis=-1) + self.u_reg * self.u_reg
            u_tang = np.sqrt(u_tang_sq)
            u_tau = _solve_reichardt_friction_vel(u_tang, self.y_wall, nu, kappa=self.kappa)
            # Wall shear vector opposing tangential relative flow: rho * u_tau^2 * (v_tang / u_tang)
            tau_vec = (rho * (u_tau * u_tau) / u_tang)[..., None] * v_tang
            if self.normal_penalty != 0.0:
                tau_vec = tau_vec + (self.normal_penalty * vn)[..., None] * n
            return tau_vec

        E, _Q, N = ctx.n_elem, ctx.n_qp, ctx.n_nodes
        trac = _traction(v)
        Re = np.einsum("qa,eqi,eq->eai", ctx.N, trac, ctx.jxw).reshape(E, N * d)
        Ke = None
        if compute_jacobian:
            dtrac_dv = np.zeros((E, _Q, d, d), dtype=np.float64)
            eps_fd = 1e-7 * max(float(np.max(np.abs(v))), 1.0)
            for j in range(d):
                dv = np.zeros_like(v)
                dv[..., j] = eps_fd
                dtrac_dv[..., j] = (_traction(v + dv) - _traction(v - dv)) / (2.0 * eps_fd)
            Ke = np.einsum("qa,eqij,qb,eq->eaibj", ctx.N, dtrac_dv, ctx.N, ctx.jxw).reshape(E, N * d, N * d)
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for turbulent wall-law traction BC."""
        Ke, Re = self._assemble_bc(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return boundary residual for turbulent wall-law traction BC."""
        _, Re = self._assemble_bc(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return boundary Jacobian for turbulent wall-law traction BC."""
        Ke, _ = self._assemble_bc(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


# ==============================================================================
# Phase C: RANS Momentum Coupling, Spalart-Allmaras, and Menter k-omega SST
# ==============================================================================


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


class RANSNavierStokesForm(IncompressibleNavierStokesForm):
    """Coupled RANS momentum + continuity weak form reading SA ``nu_tilde`` or SST ``(k, omega)``.

    Pairs additively on the same ``DOFManager`` with either :class:`SpalartAllmarasForm`
    (``turb_model='spalart_allmaras'``) or :class:`KOmegaSSTForm` (``turb_model='k_omega_sst'``).
    Assembles momentum-pressure blocks plus exact ``K_{v, turb}`` eddy-viscosity tangents.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        turb_model: str = "spalart_allmaras",
        nu_tilde_field: str = "nu_tilde",
        k_field: str = "k",
        omega_field: str = "omega",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        name: str = "rans_navier_stokes",
        variable_viscosity_stabilization: bool = True,
        log_omega: bool = False,
    ) -> None:
        """Initialize coupled RANS incompressible Navier-Stokes weak form."""
        tm = turb_model.lower()
        if tm not in ("spalart_allmaras", "k_omega_sst"):
            raise ValueError(
                f"Unknown turb_model {turb_model!r}; expected 'spalart_allmaras' or 'k_omega_sst'."
            )
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            mu=mu,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.turb_model = tm
        self.nu_tilde_field = nu_tilde_field
        self.k_field = k_field
        self.omega_field = omega_field
        self.wall_distance = wall_distance
        self.log_omega = bool(log_omega)
        self.rho = float(rho) if rho is not None else None
        self.requires_material = self.rho is None or self.mu is None
        self.turb_fields: Tuple[str, ...] = (
            (nu_tilde_field,) if tm == "spalart_allmaras" else (k_field, omega_field)
        )
        self.fields = (vel_field, pres_field, *self.turb_fields)
        self.row_fields = (vel_field, pres_field)

    def _eval_rho_and_force(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate fluid density (supporting inline ``rho`` override) and body force."""
        rho_mat, bf = super()._eval_rho_and_force(ctx)
        if self.rho is not None:
            rho_mat = np.full((ctx.n_elem, ctx.n_qp), self.rho, dtype=np.float64)
        return rho_mat, bf

    def _eval_mu(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return effective dynamic viscosity ``mu + mu_t`` from active turbulence field(s)."""
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        if self.turb_model == "spalart_allmaras":
            mu_t, _ = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
        else:
            d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
            w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(
                ctx.field_values[self.k_field],
                w_phys,
                ctx.field_gradients[self.vel_field],
                d_w,
                rho,
                mu_mol,
            )
        return mu_mol + mu_t

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Return ``(mu_eff, dmu_dS / S, eps)`` including exact SST Bradshaw-limiter strain tangent."""
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        if self.turb_model == "spalart_allmaras":
            mu_t, _ = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
            return mu_mol + mu_t, None, None

        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        k_val = ctx.field_values[self.k_field]
        w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
        mu_t, _k_pos, w_pos, f2 = _sst_eddy_viscosity_and_blend(
            k_val, w_phys, grad_v, d_w, rho, mu_mol
        )
        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        s_reg = 1e-8
        s_mag = np.sqrt(2.0 * np.sum(eps * eps, axis=(-2, -1)) + s_reg * s_reg)
        a1 = 0.31
        a_arg = a1 * w_pos
        b_arg = s_mag * f2
        diff = a_arg - b_arg
        sm_eps = 1e-8
        rad = np.sqrt(diff * diff + sm_eps * sm_eps)
        denom = b_arg + 0.5 * (diff + rad)
        ddenom_db = 0.5 * (1.0 - diff / rad)
        dmu_ds = -(mu_t / denom) * ddenom_db * f2
        return mu_mol + mu_t, dmu_ds / s_mag, eps

    def _assemble_rans(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble `(v, p)` blocks + turbulence couplings into ``(v, p, *turb_fields)`` arrays."""
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        n_p = N_p.shape[1]
        if not compute_jacobian:
            Re_vp = super().compute_element_residual(ctx)
            E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
            n_vp = N * d + n_p
            n_t = len(self.turb_fields) * N
            Re = np.zeros((E, n_vp + n_t), dtype=np.float64)
            Re[:, :n_vp] = Re_vp
            return None, Re

        Ke_vp, Re_vp = super().compute_element_system(ctx)
        E, _Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_vp = n_v + n_p
        n_t = len(self.turb_fields) * N
        Re = np.zeros((E, n_vp + n_t), dtype=np.float64)
        Ke = np.zeros((E, n_vp + n_t, n_vp + n_t), dtype=np.float64)
        Re[:, :n_vp] = Re_vp
        Ke[:, :n_vp, :n_vp] = Ke_vp

        # Exact quadrature-point chain-rule tangents d(Re_v, Re_p)/d(turb) contracted through ctx.N
        assert ctx.grad_N is not None
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        grad_p = ctx.field_gradients[self.pres_field]
        rho, bf = self._eval_rho_and_force(ctx)
        _, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)

        if self.turb_model == "spalart_allmaras":
            mu_t, dmu_dnt = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
            dmu_list = [dmu_dnt]
        else:
            d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
            k_val = ctx.field_values[self.k_field]
            w_raw = ctx.field_values[self.omega_field]
            w_phys = _decode_omega(w_raw, self.log_omega)
            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(k_val, w_phys, grad_v, d_w, rho, mu_mol)
            eps_k = 1e-7 * max(float(np.max(np.abs(k_val))), 1e-4)
            eps_w = 1e-7 * max(float(np.max(np.abs(w_raw))), 1.0)
            mu_kp = _sst_eddy_viscosity_and_blend(k_val + eps_k, w_phys, grad_v, d_w, rho, mu_mol)[0]
            mu_km = _sst_eddy_viscosity_and_blend(k_val - eps_k, w_phys, grad_v, d_w, rho, mu_mol)[0]
            mu_wp = _sst_eddy_viscosity_and_blend(
                k_val, _decode_omega(w_raw + eps_w, self.log_omega), grad_v, d_w, rho, mu_mol
            )[0]
            mu_wm = _sst_eddy_viscosity_and_blend(
                k_val, _decode_omega(w_raw - eps_w, self.log_omega), grad_v, d_w, rho, mu_mol
            )[0]
            dmu_list = [(mu_kp - mu_km) / (2.0 * eps_k), (mu_wp - mu_wm) / (2.0 * eps_w)]

        two_eps = grad_v + np.swapaxes(grad_v, -1, -2)

        dtau_dmu: Optional[NDArray[np.float64]] = None
        tau_supg_r: Optional[NDArray[np.float64]] = None
        tau_pspg_r: Optional[NDArray[np.float64]] = None
        v_dot_gN: Optional[NDArray[np.float64]] = None
        r_m: Optional[NDArray[np.float64]] = None
        gN_dot_rm: Optional[NDArray[np.float64]] = None
        lap_plus_gdv = self._last_lap_plus_gdv
        gN_dot_lpg: Optional[NDArray[np.float64]] = None
        U_supg_r: Optional[NDArray[np.float64]] = None
        U_pspg_r: Optional[NDArray[np.float64]] = None
        inv_rho = 1.0 / rho
        if self.stabilization:
            mu_eff = mu_mol + mu_t
            vol = np.sum(ctx.jxw, axis=1)
            p_ord = float(max(ctx.polynomial_order, 1))
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / d)[:, None] / p_ord
            tau_base = 1.0 / np.sqrt(self._last_denom_sq)
            tau_supg_r = self.supg_scale * tau_base
            tau_pspg_r = self.pspg_scale * tau_base
            c_visc = 32.0 * mu_eff / ((rho * h_e * h_e) ** 2)
            dtau_dmu = -0.5 * tau_base * c_visc / self._last_denom_sq
            r_m = self._last_r_m
            if self.supg_scale != 0.0:
                v_dot_gN = np.einsum("eqk,eqak->eqa", v, ctx.grad_N)
                if self._last_mu_proj_op is not None:
                    two_eps_gN = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                    W_supg_r = np.einsum("eq,eqa,eqic,eq->eaic", tau_supg_r, v_dot_gN, two_eps_gN, ctx.jxw)
                    U_supg_r = np.einsum("eaic,ecr->eair", W_supg_r, self._last_mu_proj_op)
            if self.pspg_scale != 0.0:
                grad_N_p = ctx.field_grad_N.get(self.pres_field, ctx.grad_N)
                assert grad_N_p is not None
                gN_dot_rm = np.einsum("eqai,eqi->eqa", grad_N_p, r_m)
                if lap_plus_gdv is not None:
                    gN_dot_lpg = np.einsum("eqai,eqi->eqa", grad_N_p, lap_plus_gdv)
                if self._last_mu_proj_op is not None:
                    two_eps_gN_p = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                    gN_two_eps_gN = np.einsum("eqai,eqic->eqac", grad_N_p, two_eps_gN_p)
                    W_pspg_r = np.einsum("eq,eq,eqac,eq->eac", tau_pspg_r, inv_rho, gN_two_eps_gN, ctx.jxw)
                    U_pspg_r = np.einsum("eac,ecr->ear", W_pspg_r, self._last_mu_proj_op)

        for t_idx, dmu_dphi in enumerate(dmu_list):
            col_offset = n_vp + t_idx * N
            K_v_phi = np.einsum("eq,eqij,eqaj,qb,eq->eaib", dmu_dphi, two_eps, ctx.grad_N, ctx.N, ctx.jxw)
            if dtau_dmu is not None and r_m is not None:
                dtau_dphi = dtau_dmu * dmu_dphi
                if self.supg_scale != 0.0 and v_dot_gN is not None and tau_supg_r is not None:
                    K_v_phi = K_v_phi + np.einsum(
                        "eq,eqa,eqi,qb,eq->eaib", self.supg_scale * dtau_dphi, v_dot_gN, r_m, ctx.N, ctx.jxw
                    )
                    if lap_plus_gdv is not None:
                        K_v_phi = K_v_phi - np.einsum(
                            "eq,eq,eqa,eqi,qb,eq->eaib",
                            tau_supg_r,
                            dmu_dphi,
                            v_dot_gN,
                            lap_plus_gdv,
                            ctx.N,
                            ctx.jxw,
                        )
                    if U_supg_r is not None:
                        K_v_phi = K_v_phi - np.einsum("eair,er,rb->eaib", U_supg_r, dmu_dphi, ctx.N)
                if self.pspg_scale != 0.0 and gN_dot_rm is not None and tau_pspg_r is not None:
                    K_p_phi = np.einsum(
                        "eq,eq,eqa,qb,eq->eab",
                        self.pspg_scale * dtau_dphi,
                        inv_rho,
                        gN_dot_rm,
                        ctx.N,
                        ctx.jxw,
                    )
                    if gN_dot_lpg is not None:
                        K_p_phi = K_p_phi - np.einsum(
                            "eq,eq,eq,eqa,qb,eq->eab",
                            tau_pspg_r,
                            inv_rho,
                            dmu_dphi,
                            gN_dot_lpg,
                            ctx.N,
                            ctx.jxw,
                        )
                    if U_pspg_r is not None:
                        K_p_phi = K_p_phi - np.einsum("ear,er,rb->eab", U_pspg_r, dmu_dphi, ctx.N)
                    Ke[:, n_v:n_vp, col_offset : col_offset + N] = K_p_phi
            Ke[:, :n_v, col_offset : col_offset + N] = K_v_phi.reshape(E, n_v, N)

        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute fluid inertial mass matrix padded to ``(v, p, *turb_fields)`` DOF width."""
        M_vp = super().compute_element_mass(ctx)
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        n_vp = N * d + N_p.shape[1]
        n_t = len(self.turb_fields) * N
        Me = np.zeros((E, n_vp + n_t, n_vp + n_t), dtype=np.float64)
        Me[:, :n_vp, :n_vp] = M_vp
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return coupled element ``(Ke, Re)`` on ``(v, p, *turb_fields)``."""
        Ke, Re = self._assemble_rans(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element residual on ``(v, p, *turb_fields)``."""
        _, Re = self._assemble_rans(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element Jacobian on ``(v, p, *turb_fields)``."""
        Ke, _ = self._assemble_rans(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


class SpalartAllmarasForm(WeakForm):
    """One-equation Spalart-Allmaras (SA-negative smooth formulation) turbulence transport form.

    Assembles the stabilized ``nu_tilde`` equation on ``(vel_field, nu_tilde_field)``,
    designed to compose additively with :class:`RANSNavierStokesForm`.
    Supports ``TransientSolver`` / pseudo-time stepping via :meth:`compute_element_mass`.
    """

    def __init__(
        self,
        vel_field: str = "v",
        nu_tilde_field: str = "nu_tilde",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        supg: bool = True,
        supg_scale: float = 1.0,
        quadrature_order: Optional[int] = None,
        name: str = "spalart_allmaras",
    ) -> None:
        """Initialize Spalart-Allmaras transport weak form."""
        super().__init__(
            name=name,
            fields=(vel_field, nu_tilde_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.nu_tilde_field = nu_tilde_field
        self.row_fields = (nu_tilde_field,)
        self.wall_distance = wall_distance
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)

    def _sa_residual_blocks(
        self,
        ctx: ElementEvalContext,
        v: NDArray[np.float64],
        grad_v: NDArray[np.float64],
        nt: NDArray[np.float64],
        grad_nt: NDArray[np.float64],
        d_w: NDArray[np.float64],
        nu_mol: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate SA-negative transport residual ``Re_nt`` of shape ``(E, N)``."""
        sigma = 2.0 / 3.0
        cb1, cb2, kappa = 0.1355, 0.622, 0.41
        cw1 = cb1 / (kappa * kappa) + (1.0 + cb2) / sigma
        cw2, cw3, cv1, cn1 = 0.3, 2.0, 7.1, 16.0
        cv1_3 = cv1**3
        cw3_6 = cw3**6

        # Vorticity magnitude Omega = sqrt(2 * W : W)
        W = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
        omega_mag = np.sqrt(2.0 * np.sum(W * W, axis=(-2, -1)) + 1e-16)

        chi = nt / np.maximum(nu_mol, 1e-20)
        pos = chi >= 0.0
        chi_p = np.where(pos, chi, 0.0)
        chi_p3 = chi_p**3
        fv1 = chi_p3 / (chi_p3 + cv1_3)
        fv2 = 1.0 - chi_p / (1.0 + chi_p * fv1)
        S_bar = nt / (kappa * kappa * d_w * d_w) * fv2
        S_tilde = np.where(
            S_bar >= -0.7 * omega_mag,
            omega_mag + S_bar,
            omega_mag + omega_mag * (0.49 * omega_mag + 0.9 * S_bar) / ((0.9 - 2.0 * 0.7) * omega_mag - S_bar),
        )
        S_tilde = np.maximum(S_tilde, 1e-10)
        r = np.minimum(nt / (S_tilde * kappa * kappa * d_w * d_w), 10.0)
        g = r + cw2 * (np.power(r, 6) - r)
        fw = g * np.power((1.0 + cw3_6) / (np.power(g, 6) + cw3_6), 1.0 / 6.0)

        # Negative branch (Allmaras 2012) guarantees smooth C^1 transition across nt=0
        chi3 = chi**3
        fn = (cn1 + chi3) / np.where(np.abs(cn1 - chi3) > 1e-12, cn1 - chi3, 1e-12)
        diff_pos = (nu_mol + nt) / sigma
        diff_neg = (nu_mol + nt * fn) / sigma
        diff_coeff = np.where(pos, diff_pos, diff_neg)

        prod_pos = cb1 * S_tilde * nt
        dest_pos = cw1 * fw * (nt / d_w) ** 2
        prod_neg = cb1 * omega_mag * nt
        dest_neg = -cw1 * (nt / d_w) ** 2
        src = np.where(pos, prod_pos - dest_pos, prod_neg - dest_neg)

        adv = np.einsum("eqd,eqd->eq", v, grad_nt)
        grad_nt_sq = np.sum(grad_nt * grad_nt, axis=-1)
        cross_diff = (cb2 / sigma) * grad_nt_sq
        r_spatial = adv - cross_diff - src

        # Galerkin residual excludes M*(u - u_prev)/dt because TransientSolver adds it via assemble_mass()
        Re_nt = np.einsum("qa,eq,eq->ea", ctx.N, r_spatial, ctx.jxw)
        Re_nt += np.einsum("eq,eqad,eqd,eq->ea", diff_coeff, ctx.grad_N, grad_nt, ctx.jxw)

        if self.supg:
            r_strong = r_spatial
            inv_dt = (
                1.0 / ctx.dt
                if (ctx.dt is not None and ctx.dt > 0.0 and self.nu_tilde_field in ctx.field_values_prev)
                else 0.0
            )
            if inv_dt > 0.0:
                r_strong = r_strong + inv_dt * (nt - ctx.field_values_prev[self.nu_tilde_field])
            vol = np.sum(ctx.jxw, axis=1)
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None]
            v_sq = np.sum(v * v, axis=-1)
            d_time = (2.0 * inv_dt) ** 2 if inv_dt > 0.0 else 0.0
            denom = np.sqrt((2.0 / h_e) ** 2 * v_sq + (4.0 * diff_coeff / (h_e * h_e)) ** 2 + d_time + 1e-24)
            tau = self.supg_scale / denom
            v_dot_gN = np.einsum("eqd,eqad->eqa", v, ctx.grad_N)
            Re_nt += np.einsum("eq,eqa,eq,eq->ea", tau, v_dot_gN, r_strong, ctx.jxw)
        return Re_nt

    def _assemble_sa(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble SA residual and element-local central-FD Jacobian."""
        if ctx.grad_N is None:
            raise ValueError("SpalartAllmarasForm requires volume gradients grad_N.")

        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + N
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        nt = ctx.field_values[self.nu_tilde_field]
        grad_nt = ctx.field_gradients[self.nu_tilde_field]
        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        nu_mol = mu_mol / np.maximum(rho, 1e-16)

        Re = np.zeros((E, n_edof), dtype=np.float64)
        Re[:, n_v:] = self._sa_residual_blocks(ctx, v, grad_v, nt, grad_nt, d_w, nu_mol)
        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        active = set(ctx.active_fields) if ctx.active_fields is not None else None
        if active is None or self.vel_field in active:
            eps_v = 1e-7 * np.maximum(np.max(np.abs(v), axis=(1, 2)), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                na = ctx.N[:, a][None, :]  # (1, Q)
                gna = ctx.grad_N[:, :, a, :]  # (E, Q, d)
                for comp in range(d):
                    dv = np.zeros_like(v)
                    dv[..., comp] = na * eps_v
                    dgv = np.zeros_like(grad_v)
                    dgv[:, :, comp, :] = gna * eps_v[..., None]
                    rp = self._sa_residual_blocks(ctx, v + dv, grad_v + dgv, nt, grad_nt, d_w, nu_mol)
                    rm = self._sa_residual_blocks(ctx, v - dv, grad_v - dgv, nt, grad_nt, d_w, nu_mol)
                    Ke[:, n_v:, a * d + comp] = (rp - rm) / (2.0 * eps_v)

        if active is None or self.nu_tilde_field in active:
            eps_nt = 1e-7 * np.maximum(
                np.maximum(np.max(np.abs(nt), axis=1), np.max(nu_mol, axis=1)), 1e-4
            )[:, None]  # (E, 1)
            for a in range(N):
                dnt = ctx.N[:, a][None, :] * eps_nt
                dgnt = ctx.grad_N[:, :, a, :] * eps_nt[..., None]
                rp = self._sa_residual_blocks(ctx, v, grad_v, nt + dnt, grad_nt + dgnt, d_w, nu_mol)
                rm = self._sa_residual_blocks(ctx, v, grad_v, nt - dnt, grad_nt - dgnt, d_w, nu_mol)
                Ke[:, n_v:, n_v + a] = (rp - rm) / (2.0 * eps_nt)
        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Consistent mass matrix on ``nu_tilde`` only (zero on coupled ``v`` rows)."""
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + N
        Me = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        Me[:, n_v:, n_v:] = np.einsum("qa,qb,eq->eab", ctx.N, ctx.N, ctx.jxw)
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for Spalart-Allmaras transport."""
        Ke, Re = self._assemble_sa(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return residual for Spalart-Allmaras transport."""
        _, Re = self._assemble_sa(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Jacobian for Spalart-Allmaras transport."""
        Ke, _ = self._assemble_sa(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


def _project_strain_material_derivative(
    ctx: ElementEvalContext,
    v: NDArray[np.float64],
    eps: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute steady ``DS_ij/Dt = (v . grad) S_ij`` via lumped L2 nodal projection.

    Projects Gauss-point strain-rate tensors ``eps`` of shape ``(E, Q, d, d)`` onto
    mesh nodes with strictly positive lumped weights (standard row-sum on linear
    elements, normalized ``N^2`` weights on higher-order elements so constant strain
    tensors are reproduced exactly on every element type), then differentiates via
    ``grad_N`` and contracts with ``v``.
    """
    if ctx.grad_N is None or ctx.connectivity is None or ctx.n_mesh_nodes <= 0:
        return np.zeros_like(eps)
    d = ctx.spatial_dim
    # Positive partition-of-unity projection weights (exact for constant tensors)
    if float(np.min(ctx.N)) >= -1e-12:
        w_q = ctx.N  # (Q, N)
    else:
        n_sq = ctx.N * ctx.N
        w_q = n_sq / np.sum(n_sq, axis=1, keepdims=True)

    m_e = np.einsum("qa,eq->ea", w_q, ctx.jxw)  # (E, N)
    rhs_e = np.einsum("qa,eqij,eq->eaij", w_q, eps, ctx.jxw)  # (E, N, d, d)

    m_lumped = np.zeros(ctx.n_mesh_nodes, dtype=np.float64)
    s_nodal = np.zeros((ctx.n_mesh_nodes, d, d), dtype=np.float64)
    np.add.at(m_lumped, ctx.connectivity, m_e)
    np.add.at(s_nodal, ctx.connectivity, rhs_e)
    s_nodal /= np.maximum(m_lumped[:, None, None], 1e-30)

    s_elem = s_nodal[ctx.connectivity]  # (E, N, d, d)
    v_dot_gN = np.einsum("eqk,eqak->eqa", v, ctx.grad_N)  # (E, Q, N)
    return np.einsum("eqa,eaij->eqij", v_dot_gN, s_elem)  # (E, Q, d, d)


def _smirnov_menter_curvature_factor(
    grad_v: NDArray[np.float64],
    eps: NDArray[np.float64],
    ds_dt: NDArray[np.float64],
    w_pos: NDArray[np.float64],
    frame_omega: Optional[NDArray[np.float64]] = None,
    c_r1: float = 1.0,
    c_r2: float = 2.0,
    c_r3: float = 1.0,
    max_factor: float = 1.25,
) -> NDArray[np.float64]:
    """Compute Smirnov & Menter (2009) SST-CC rotation/curvature multiplier ``f_r1``.

    Returns ``f_r1 = max(0, min(f_rotation, max_factor))`` of shape ``(E, Q)``:
        - ``f_r1 = 1`` in pure shear / straight-streamline flow (``DS/Dt = 0``, ``S = Omega``).
        - ``f_r1 > 1`` (up to ``max_factor = 1.25``) in centrifugally unstable curvature/rotation.
        - ``f_r1 < 1`` (down to ``0.0``) in stabilizing convex curvature / solid-body rotation.
    """
    d = grad_v.shape[-1]
    omega_t = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
    if frame_omega is not None:
        # Absolute vorticity tensor: Omega_abs_ij = Omega_rel_ij - eps_ijk * frame_omega_k
        rot_t = np.zeros((d, d), dtype=np.float64)
        if d == 2:
            wz = float(frame_omega[-1])
            rot_t[0, 1] = -wz
            rot_t[1, 0] = wz
        elif d == 3:
            wx, wy, wz = float(frame_omega[0]), float(frame_omega[1]), float(frame_omega[2])
            rot_t[0, 1], rot_t[1, 0] = -wz, wz
            rot_t[0, 2], rot_t[2, 0] = wy, -wy
            rot_t[1, 2], rot_t[2, 1] = -wx, wx
        omega_t = omega_t + rot_t[None, None, :, :]

    s_sq = 2.0 * np.sum(eps * eps, axis=(-2, -1))
    om_sq = 2.0 * np.sum(omega_t * omega_t, axis=(-2, -1))
    s_mag = np.sqrt(np.maximum(s_sq, 0.0))
    om_mag = np.sqrt(np.maximum(om_sq, 0.0))

    d_sq = np.maximum(s_sq, 0.09 * w_pos * w_pos)
    d_mag = np.sqrt(np.maximum(d_sq, 1e-30))

    # r* = S / Omega, r_tilde = 2 * Omega_ik * S_jk * (DS_ij/Dt) / (Omega * D^3)
    om_safe = np.maximum(om_mag, 1e-12)
    r_star = s_mag / om_safe
    num = 2.0 * np.einsum("eqik,eqjk,eqij->eq", omega_t, eps, ds_dt)
    denom = om_safe * np.maximum(d_mag * d_sq, 1e-30)
    r_tilde = num / denom

    f_rot = (1.0 + c_r1) * (2.0 * r_star / (1.0 + r_star)) * (1.0 - c_r3 * np.arctan(c_r2 * r_tilde)) - c_r1
    f_r1 = np.clip(f_rot, 0.0, max_factor)
    # In quiescent regions (both S and Omega ~ 0), recover neutral f_r1 = 1.0
    quiescent = (s_mag < 1e-10) & (om_mag < 1e-10)
    return np.where(quiescent, 1.0, f_r1)


class KOmegaSSTForm(WeakForm):
    """Menter (2003) two-equation SST k-omega turbulence transport form.

    Assembles stabilized ``(k, omega)`` transport equations on ``(vel_field, k_field, omega_field)``
    with smooth positivity bounds, ``F1`` inner/outer blending, bounded shear production,
    and ``compute_element_mass`` for transient/pseudo-time stepping. Composes additively with
    :class:`RANSNavierStokesForm`.
    """

    def __init__(
        self,
        vel_field: str = "v",
        k_field: str = "k",
        omega_field: str = "omega",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        k_reg: float = 1e-10,
        omega_min: float = 1e-3,
        supg: bool = True,
        supg_scale: float = 1.0,
        quadrature_order: Optional[int] = None,
        name: str = "k_omega_sst",
        log_omega: bool = False,
        curvature_correction: bool = False,
        frame_omega: Optional[Sequence[float]] = None,
        cc_max_factor: float = 1.25,
    ) -> None:
        """Initialize Menter SST k-omega transport weak form.

        Args:
            log_omega: When ``True``, ``omega_field`` stores ``tilde_omega = ln(omega)``
                so ``omega = exp(tilde_omega) > 0`` identically without positivity clipping,
                and the transformed log-omega transport equation is assembled.
            curvature_correction: When ``True``, enables the Smirnov & Menter (2009)
                ``SST-CC`` rotation/curvature correction (multiplying ``P_k`` and
                ``P_omega`` by ``f_r1`` computed via lumped L2 nodal projection of the
                strain-rate material derivative ``DS_ij/Dt``).
            frame_omega: Optional system rotation angular velocity vector ``(rad/s)``
                for rotating-frame / MRF simulations when ``curvature_correction=True``.
            cc_max_factor: Upper cap on ``f_r1`` (default ``1.25`` per Smirnov & Menter 2009).
        """
        super().__init__(
            name=name,
            fields=(vel_field, k_field, omega_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.k_field = k_field
        self.omega_field = omega_field
        self.row_fields = (k_field, omega_field)
        self.wall_distance = wall_distance
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.k_reg = float(k_reg)
        self.omega_min = float(omega_min)
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)
        self.log_omega = bool(log_omega)
        self.curvature_correction = bool(curvature_correction)
        self.frame_omega = (
            np.asarray(frame_omega, dtype=np.float64) if frame_omega is not None else None
        )
        self.cc_max_factor = float(cc_max_factor)

    def _sst_residual_blocks(
        self,
        ctx: ElementEvalContext,
        v: NDArray[np.float64],
        grad_v: NDArray[np.float64],
        k_val: NDArray[np.float64],
        grad_k: NDArray[np.float64],
        w_val: NDArray[np.float64],
        grad_w: NDArray[np.float64],
        d_w: NDArray[np.float64],
        rho: NDArray[np.float64],
        mu_mol: NDArray[np.float64],
        ds_dt: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(Re_k, Re_w)`` of shapes ``(E, N)`` for Menter SST 2003 (raw or log-omega)."""
        nu_mol = mu_mol / np.maximum(rho, 1e-16)
        w_phys = _decode_omega(w_val, self.log_omega)
        mu_t, k_pos, w_pos, _f2 = _sst_eddy_viscosity_and_blend(
            k_val, w_phys, grad_v, d_w, rho, mu_mol, k_reg=self.k_reg, omega_min=self.omega_min
        )
        beta_star = 0.09
        sig_w2 = 0.856

        gk_gw_dof = np.sum(grad_k * grad_w, axis=-1)
        # In log_omega mode: grad(omega) / omega = grad(ln omega), so w cancels cleanly
        gk_gw_over_w = gk_gw_dof if self.log_omega else (gk_gw_dof / w_pos)
        cd_kw = np.maximum(2.0 * rho * sig_w2 * gk_gw_over_w, 1e-10)
        arg1 = np.minimum(
            np.maximum(np.sqrt(k_pos) / (beta_star * w_pos * d_w), 500.0 * nu_mol / (d_w * d_w * w_pos)),
            4.0 * rho * sig_w2 * k_pos / (cd_kw * d_w * d_w),
        )
        f1 = np.tanh(np.power(np.minimum(arg1, 20.0), 4))

        sig_k = 0.85 * f1 + 1.0 * (1.0 - f1)
        sig_w = 0.50 * f1 + 0.856 * (1.0 - f1)
        beta = 0.075 * f1 + 0.0828 * (1.0 - f1)
        gamma = (5.0 / 9.0) * f1 + 0.44 * (1.0 - f1)

        diff_k = mu_mol + sig_k * mu_t
        diff_w = mu_mol + sig_w * mu_t

        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        s_sq = 2.0 * np.sum(eps * eps, axis=(-2, -1))
        pk_raw = mu_t * s_sq
        pk_cap = 10.0 * beta_star * rho * k_pos * w_pos
        p_k = np.minimum(pk_raw, pk_cap)
        # Algebraically cancel mu_t in omega production to avoid 0/0 spikes near k=0 walls
        nu_t = np.maximum(mu_t / np.maximum(rho, 1e-16), 1e-16)
        prod_w = gamma * rho * np.minimum(s_sq, pk_cap / (rho * nu_t))

        if self.curvature_correction:
            ds_dt_eff = (
                ds_dt
                if ds_dt is not None
                else _project_strain_material_derivative(ctx, v, eps)
            )
            f_r1 = _smirnov_menter_curvature_factor(
                grad_v,
                eps,
                ds_dt_eff,
                w_pos,
                frame_omega=self.frame_omega,
                max_factor=self.cc_max_factor,
            )
            p_k = f_r1 * p_k
            prod_w = f_r1 * prod_w

        adv_k = rho * np.einsum("eqd,eqd->eq", v, grad_k)
        adv_w = rho * np.einsum("eqd,eqd->eq", v, grad_w)
        r_k_spatial = adv_k - p_k + beta_star * rho * w_pos * k_pos
        if self.log_omega:
            # Transformed equation for tilde_w = ln(omega) (divided by omega = exp(tilde_w))
            grad_w_sq = np.sum(grad_w * grad_w, axis=-1)
            cross_w_log = 2.0 * (1.0 - f1) * rho * sig_w2 * gk_gw_dof / w_pos
            r_w_spatial = adv_w - diff_w * grad_w_sq - (prod_w / w_pos) + beta * rho * w_pos - cross_w_log
        else:
            cross_w = 2.0 * (1.0 - f1) * rho * sig_w2 * gk_gw_over_w
            r_w_spatial = adv_w - prod_w + beta * rho * w_pos * w_pos - cross_w

        # Galerkin residuals exclude M*(u - u_prev)/dt because TransientSolver adds it via assemble_mass()
        Re_k = np.einsum("qa,eq,eq->ea", ctx.N, r_k_spatial, ctx.jxw) + np.einsum(
            "eq,eqad,eqd,eq->ea", diff_k, ctx.grad_N, grad_k, ctx.jxw
        )
        Re_w = np.einsum("qa,eq,eq->ea", ctx.N, r_w_spatial, ctx.jxw) + np.einsum(
            "eq,eqad,eqd,eq->ea", diff_w, ctx.grad_N, grad_w, ctx.jxw
        )

        if self.supg:
            r_k_strong = r_k_spatial
            r_w_strong = r_w_spatial
            inv_dt = 1.0 / ctx.dt if (ctx.dt is not None and ctx.dt > 0.0) else 0.0
            if inv_dt > 0.0:
                if self.k_field in ctx.field_values_prev:
                    r_k_strong = r_k_strong + rho * inv_dt * (k_val - ctx.field_values_prev[self.k_field])
                if self.omega_field in ctx.field_values_prev:
                    r_w_strong = r_w_strong + rho * inv_dt * (w_val - ctx.field_values_prev[self.omega_field])
            vol = np.sum(ctx.jxw, axis=1)
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None]
            v_sq = np.sum(v * v, axis=-1)
            v_dot_gN = np.einsum("eqd,eqad->eqa", v, ctx.grad_N)
            d_time_k = (2.0 * inv_dt) ** 2 if (inv_dt > 0.0 and self.k_field in ctx.field_values_prev) else 0.0
            d_time_w = (2.0 * inv_dt) ** 2 if (inv_dt > 0.0 and self.omega_field in ctx.field_values_prev) else 0.0
            tau_k = self.supg_scale / np.sqrt(
                (2.0 / h_e) ** 2 * v_sq + (4.0 * (diff_k / rho) / (h_e * h_e)) ** 2 + d_time_k + 1e-24
            )
            tau_w = self.supg_scale / np.sqrt(
                (2.0 / h_e) ** 2 * v_sq + (4.0 * (diff_w / rho) / (h_e * h_e)) ** 2 + d_time_w + 1e-24
            )
            Re_k += np.einsum("eq,eqa,eq,eq->ea", tau_k, v_dot_gN, r_k_strong, ctx.jxw)
            Re_w += np.einsum("eq,eqa,eq,eq->ea", tau_w, v_dot_gN, r_w_strong, ctx.jxw)

        return Re_k, Re_w

    def _assemble_sst(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble SST k-omega residuals and element-local central-FD Jacobians."""
        if ctx.grad_N is None:
            raise ValueError("KOmegaSSTForm requires volume gradients grad_N.")

        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + 2 * N
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        k_val = ctx.field_values[self.k_field]
        grad_k = ctx.field_gradients[self.k_field]
        w_val = ctx.field_values[self.omega_field]
        grad_w = ctx.field_gradients[self.omega_field]
        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)

        ds_dt = None
        if self.curvature_correction:
            eps_base = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
            ds_dt = _project_strain_material_derivative(ctx, v, eps_base)

        Re = np.zeros((E, n_edof), dtype=np.float64)
        Re_k, Re_w = self._sst_residual_blocks(
            ctx, v, grad_v, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
        )
        Re[:, n_v : n_v + N] = Re_k
        Re[:, n_v + N :] = Re_w
        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)

        def _write_col(col_idx: int, rk_p, rw_p, rk_m, rw_m, eps_step: NDArray[np.float64]) -> None:
            inv_2e = 0.5 / eps_step
            Ke[:, n_v : n_v + N, col_idx] = (rk_p - rk_m) * inv_2e
            Ke[:, n_v + N :, col_idx] = (rw_p - rw_m) * inv_2e

        active = set(ctx.active_fields) if ctx.active_fields is not None else None
        if active is None or self.vel_field in active:
            eps_v = 1e-7 * np.maximum(np.max(np.abs(v), axis=(1, 2)), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                na = ctx.N[:, a][None, :]
                gna = ctx.grad_N[:, :, a, :]
                for comp in range(d):
                    dv = np.zeros_like(v)
                    dv[..., comp] = na * eps_v
                    dgv = np.zeros_like(grad_v)
                    dgv[:, :, comp, :] = gna * eps_v[..., None]
                    rkp, rwp = self._sst_residual_blocks(
                        ctx, v + dv, grad_v + dgv, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                    )
                    rkm, rwm = self._sst_residual_blocks(
                        ctx, v - dv, grad_v - dgv, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                    )
                    _write_col(a * d + comp, rkp, rwp, rkm, rwm, eps_v)

        if active is None or self.k_field in active:
            eps_k = 1e-7 * np.maximum(np.max(np.abs(k_val), axis=1), 1e-4)[:, None]  # (E, 1)
            for a in range(N):
                dk = ctx.N[:, a][None, :] * eps_k
                dgk = ctx.grad_N[:, :, a, :] * eps_k[..., None]
                rkp, rwp = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val + dk, grad_k + dgk, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                rkm, rwm = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val - dk, grad_k - dgk, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                _write_col(n_v + a, rkp, rwp, rkm, rwm, eps_k)

        if active is None or self.omega_field in active:
            eps_w = 1e-7 * np.maximum(np.max(np.abs(w_val), axis=1), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                dw = ctx.N[:, a][None, :] * eps_w
                dgw = ctx.grad_N[:, :, a, :] * eps_w[..., None]
                rkp, rwp = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val, grad_k, w_val + dw, grad_w + dgw, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                rkm, rwm = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val, grad_k, w_val - dw, grad_w - dgw, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                _write_col(n_v + N + a, rkp, rwp, rkm, rwm, eps_w)

        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Consistent ``rho * N_a N_b`` mass matrix on ``(k, omega)`` (zero on ``v`` rows)."""
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + 2 * N
        rho, _ = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        m_blk = np.einsum("eq,qa,qb,eq->eab", rho, ctx.N, ctx.N, ctx.jxw)
        Me = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        Me[:, n_v : n_v + N, n_v : n_v + N] = m_blk
        Me[:, n_v + N :, n_v + N :] = m_blk
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for SST k-omega transport."""
        Ke, Re = self._assemble_sst(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return residual for SST k-omega transport."""
        _, Re = self._assemble_sst(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Jacobian for SST k-omega transport."""
        Ke, _ = self._assemble_sst(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


def evaluate_turbulence_eddy_viscosity(
    model: str,
    geometry: Geometry,
    dof_manager,
    solution: NDArray[np.float64],
    rho: float = 1.0,
    mu: float = 1e-4,
    wall_distance: Optional[Union[NDArray[np.float64], WallDistanceSource]] = None,
    vel_field: str = "v",
    nu_tilde_field: str = "nu_tilde",
    k_field: str = "k",
    omega_field: str = "omega",
    log_omega: bool = False,
) -> Dict[str, NDArray[np.float64]]:
    """Evaluate nodal turbulent eddy viscosity ``mu_t`` and ``mu_t / mu`` ratio for ParaView export."""
    rho_arr = np.full((1, geometry.n_nodes), float(rho), dtype=np.float64)
    mu_arr = np.full((1, geometry.n_nodes), float(mu), dtype=np.float64)
    tm = model.lower()
    if tm == "spalart_allmaras":
        nt = dof_manager.extract_field(solution, nu_tilde_field)[None, :]
        mu_t, _ = _sa_eddy_viscosity(nt, rho_arr, mu_arr)
        mu_t_n = mu_t[0]
        return {"eddy_viscosity": mu_t_n, "viscosity_ratio": mu_t_n / max(float(mu), 1e-16)}

    if tm == "k_omega_sst":
        k_val = _smooth_pos(dof_manager.extract_field(solution, k_field), eps=1e-12)
        w_raw = dof_manager.extract_field(solution, omega_field)
        w_val = _decode_omega(w_raw, log_omega) if log_omega else _smooth_max(w_raw, 1e-3, eps=1e-4)
        if wall_distance is not None and vel_field in dof_manager.fields:
            from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
            from awkt.mesh.quadrature import get_quadrature
            from awkt.mesh.reference_elements import get_reference_element

            if callable(wall_distance):
                try:
                    d_w_nodal = np.asarray(wall_distance(geometry.coords, 0.0), dtype=np.float64)
                except TypeError:
                    d_w_nodal = np.asarray(wall_distance(geometry.coords), dtype=np.float64)
            else:
                d_w_nodal = np.broadcast_to(np.asarray(wall_distance, dtype=np.float64), (geometry.n_nodes,)).copy()
            d_w_nodal = np.maximum(d_w_nodal, 1e-8)

            v_nodal = dof_manager.extract_field(solution, vel_field)
            d = geometry.spatial_dim
            lump = np.zeros(geometry.n_nodes, dtype=np.float64)
            grad_acc = np.zeros((geometry.n_nodes, d, d), dtype=np.float64)
            for _blk_idx, blk in geometry.get_blocks_by_dim(geometry.topological_dim):
                ref = get_reference_element(blk.cell_type)
                quad = get_quadrature(blk.cell_type, ref.default_quadrature_order)
                N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
                dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
                w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)
                grad_N, jxw, _qp = compute_volume_kinematics_numba(
                    geometry.coords, blk.connectivity, N_ref, dN_ref, w_ref
                )
                v_elem = v_nodal[blk.connectivity]  # (E, N, d)
                gv_qp = np.einsum("eqad,eac->eqcd", grad_N, v_elem)  # (E, Q, d, d)
                np.add.at(lump, blk.connectivity, np.einsum("qa,eq->ea", N_ref, jxw))
                np.add.at(grad_acc, blk.connectivity, np.einsum("qa,eqcd,eq->eacd", N_ref, gv_qp, jxw))
            active = lump > 0.0
            grad_nodal = np.zeros_like(grad_acc)
            grad_nodal[active] = grad_acc[active] / lump[active, None, None]
            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(
                k_val[None, :],
                w_val[None, :],
                grad_nodal[None, :, :, :],
                d_w_nodal[None, :],
                rho_arr,
                mu_arr,
            )
            mu_t_n = mu_t[0]
        else:
            mu_t_n = float(rho) * k_val / w_val
        return {"eddy_viscosity": mu_t_n, "viscosity_ratio": mu_t_n / max(float(mu), 1e-16)}

    raise ValueError(f"Unsupported RANS model {model!r}; expected 'spalart_allmaras' or 'k_omega_sst'.")
