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

"""Parametric 3D multi-block all-hex O-grid mesh generator for an idealized airplane.

Constructs a smooth, conformal all-``hex8`` half-airplane (``y >= 0`` symmetry plane)
fluid mesh designed for steady 3D Spalart-Allmaras RANS aerodynamics:
- Hemispherical nose with smooth spherical O-grid cap
- Cylindrical fuselage smoothly transitioning into a tapered conical aft funnel
- Straight constant-chord NACA-0012-style main wing with cosine clustering at both
  leading and trailing edges, refined wing-fuselage transition, and dense wingtip
  resolution for trailing wingtip vorticity
- Taper-fitted horizontal stabilizer and vertical stabilizer (empennage)
- Smoothly inclined farfield blocks and 4-layer conformal O-grid boundary-layer shell

Run directly to generate ParaView preview files in ``examples/results/airplane_rans_3d/``:
    python examples/airplane_mesh.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt import ElementBlock, Geometry
from awkt.io.vtk_writer import write_vtu


def _graded_1d(x0: float, x1: float, n: int, ratio: float = 1.0) -> NDArray[np.float64]:
    """Return ``n + 1`` points from ``x0`` to ``x1`` with geometric end-to-start cell ratio."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if abs(ratio - 1.0) < 1e-12 or n == 1:
        return np.linspace(x0, x1, n + 1)
    r = float(ratio) ** (1.0 / (n - 1))
    widths = r ** np.arange(n, dtype=np.float64)
    s = np.concatenate(([0.0], np.cumsum(widths) / np.sum(widths)))
    return x0 + (x1 - x0) * s


def _cosine_1d(x0: float, x1: float, n: int, blend: float = 0.72) -> NDArray[np.float64]:
    """Return ``n + 1`` points clustered symmetrically toward BOTH endpoints ``x0`` and ``x1``."""
    u = np.linspace(0.0, 1.0, n + 1)
    cos_u = 0.5 * (1.0 - np.cos(np.pi * u))
    s = (1.0 - blend) * u + blend * cos_u
    return x0 + (x1 - x0) * s


def _stretch_1d(
    x0: float,
    x1: float,
    dx_start: float,
    n: int,
    reverse: bool = False,
) -> NDArray[np.float64]:
    """Return ``n + 1`` points from ``x0`` to ``x1`` whose first (or last) cell matches ``dx_start``."""
    L = x1 - x0
    if n == 1:
        return np.array([x0, x1], dtype=np.float64)
    # Solve dx_start * (r^n - 1) / (r - 1) = L for geometric growth factor r via bisection
    avg = L / n
    if abs(dx_start - avg) / avg < 1e-6:
        s = np.linspace(0.0, 1.0, n + 1)
    else:
        lo, hi = 0.05, 5.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if abs(mid - 1.0) < 1e-9:
                val = dx_start * n
            else:
                val = dx_start * (mid**n - 1.0) / (mid - 1.0)
            if val < L:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        widths = r ** np.arange(n, dtype=np.float64)
        s = np.concatenate(([0.0], np.cumsum(widths) / np.sum(widths)))
    if reverse:
        s = 1.0 - s[::-1]
    return x0 + L * s


def _double_matched_1d(
    x0: float,
    x1: float,
    dx_left: float,
    dx_right: float,
    n: int,
) -> NDArray[np.float64]:
    """Return ``n + 1`` points from ``x0`` to ``x1`` matching cell sizes at BOTH ends."""
    n_l = max(n // 2, 1)
    n_r = max(n - n_l, 1)
    xm = 0.5 * (x0 + x1)
    left = _stretch_1d(x0, xm, dx_left, n_l, reverse=False)
    right = _stretch_1d(xm, x1, dx_right, n_r, reverse=True)
    return np.concatenate([left, right[1:]])


def _concat_segments(segments: List[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Concatenate contiguous 1D coordinate arrays without duplicating shared endpoints."""
    parts = [segments[0]]
    for seg in segments[1:]:
        parts.append(seg[1:])
    return np.concatenate(parts)


def _naca_half_thickness(xi: NDArray[np.float64], t_max: float) -> NDArray[np.float64]:
    """Smooth NACA-00xx-style half-thickness profile with rounded LE and finite TE cushion."""
    xi_c = np.clip(xi, 0.0, 1.0)
    # Standard NACA 4-digit half-thickness (normalized so peak = t_max)
    yt = (t_max / 0.10) * (
        0.2969 * np.sqrt(np.maximum(xi_c, 1e-5))
        - 0.1260 * xi_c
        - 0.3516 * xi_c**2
        + 0.2843 * xi_c**3
        - 0.0950 * xi_c**4
    )
    # Smooth minimum thickness cushion at exact LE/TE nodes so hex cells stay well-shaped
    return np.maximum(yt, 0.14 * t_max)


def _fuselage_radius(
    x: NDArray[np.float64],
    r0: float = 0.65,
    x_taper: float = 6.2,
    x_end: float = 10.0,
    r_tail: float = 0.20,
) -> NDArray[np.float64]:
    """Smooth fuselage radius profile: hemisphere -> cylinder -> conical funnel taper."""
    r = np.full_like(x, r0, dtype=np.float64)
    nose = x < r0
    dx_n = np.clip(r0 - x[nose], 0.0, r0)
    r[nose] = np.sqrt(np.maximum(r0 * r0 - dx_n * dx_n, (0.15 * r0) ** 2))

    aft = x > x_taper
    s = np.clip((x[aft] - x_taper) / (x_end - x_taper), 0.0, 1.0)
    # C1-smooth cubic Hermite transition into linear funnel
    smooth_s = 3.0 * s * s - 2.0 * s * s * s
    r[aft] = r0 + (r_tail - r0) * (0.45 * s + 0.55 * smooth_s)
    return r


def _compute_hex_scaled_jacobian(coords: NDArray[np.float64], hex_conn: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute minimum corner scaled Jacobian in [-1, 1] for each ``hex8`` element (1.0 = ideal cube)."""
    # 8 corners and their 3 outward edge directions (i1, i2, i3) forming a right-handed triad
    triads = (
        (0, 1, 3, 4),
        (1, 2, 0, 5),
        (2, 3, 1, 6),
        (3, 0, 2, 7),
        (4, 7, 5, 0),
        (5, 4, 6, 1),
        (6, 5, 7, 2),
        (7, 6, 4, 3),
    )
    p = coords[hex_conn]  # (E, 8, 3)
    min_sj = np.full(hex_conn.shape[0], np.inf, dtype=np.float64)
    for c, a, b, d in triads:
        e1 = p[:, a] - p[:, c]
        e2 = p[:, b] - p[:, c]
        e3 = p[:, d] - p[:, c]
        det = np.einsum("ei,ei->e", np.cross(e1, e2), e3)
        denom = (
            np.linalg.norm(e1, axis=1)
            * np.linalg.norm(e2, axis=1)
            * np.linalg.norm(e3, axis=1)
        )
        sj = det / np.maximum(denom, 1e-30)
        min_sj = np.minimum(min_sj, sj)
    return min_sj


def build_airplane_ogrid_mesh(
    resolution: str = "fine",
    n_ogrid: int | None = None,
    smooth_iters: int = 60,
) -> Tuple[Geometry, Dict[str, float]]:
    """Build a smooth conformal 3D all-hex O-grid mesh for the idealized half-airplane (y >= 0).

    Args:
        resolution: ``"coarse"`` (~22k hex8, fast 3D RANS solve) or ``"fine"``
            (~116k hex8, high-resolution showcase with 20 wing / 16 empennage chord cells).
        n_ogrid: Number of conformal O-grid boundary-layer shells (defaults to 3 for
            ``"coarse"`` and 4 for ``"fine"``).
        smooth_iters: Number of harmonic displacement Laplacian smoothing iterations.

    Physical groups:
        - ``fluid`` (3D, tag 1): all fluid ``hex8`` volume elements
        - ``inlet`` (2D, tag 10): upstream plane ``x = x_min``
        - ``outlet`` (2D, tag 11): downstream wake plane ``x = x_max``
        - ``farfield`` (2D, tag 12): outer ``y = y_max``, ``z = z_min``, ``z = z_max`` planes
        - ``symmetry`` (2D, tag 13): symmetry plane ``y = 0``
        - ``aircraft_wall`` (2D, tag 14): full airplane wetted surface
    """
    res = resolution.lower()
    if res not in ("coarse", "fine"):
        raise ValueError(f"Unknown resolution {resolution!r}; expected 'coarse' or 'fine'.")
    if n_ogrid is None:
        n_ogrid = 2 if res == "coarse" else 3

    r0 = 0.65
    x_wing_le, x_wing_te = 3.0, 4.6
    x_taper = 6.2
    x_tail_le, x_tail_te = 8.1, 9.35
    x_end = 10.0
    r_tail = 0.20
    y_fin = 0.09
    y_htail = 2.75
    y_wing = 7.2
    z_wing = 0.135
    z_vtail = 2.35

    # 1. Graded 3D background coordinates with:
    #    - Cosine clustering along main wing and empennage chords (dense at LE & TE)
    #    - Exact cell-size matching into upstream and downstream hull/wake segments
    #    - Cosine clustering along wing span (root + h-tail tip + wingtip) and vertical fin height
    if res == "coarse":
        n_wing_c, n_tail_c, n_nose = 10, 8, 3
        n_up, n_fwd, n_mid, n_fun, n_aft, n_wake = 5, 5, 4, 4, 3, 8
        n_fin_y, n_hull_y, n_yin, n_yout, n_yfar = 2, 3, 5, 8, 6
        n_zlow, n_zhull, n_zslab, n_vfin, n_zup = 5, 2, 2, 6, 5
        dx_wake = 0.35
    else:
        n_wing_c, n_tail_c, n_nose = 20, 16, 5
        n_up, n_fwd, n_mid, n_fun, n_aft, n_wake = 8, 8, 7, 7, 5, 13
        n_fin_y, n_hull_y, n_yin, n_yout, n_yfar = 2, 4, 9, 13, 9
        n_zlow, n_zhull, n_zslab, n_vfin, n_zup = 8, 3, 2, 10, 7
        dx_wake = 0.22

    x_wing = _cosine_1d(x_wing_le, x_wing_te, n_wing_c, blend=0.68)
    dx_wing_end = float(x_wing[1] - x_wing[0])

    x_tail = _cosine_1d(x_tail_le, x_tail_te, n_tail_c, blend=0.65)
    dx_tail_end = float(x_tail[1] - x_tail[0])

    x_nose = _graded_1d(0.0, r0, n_nose, ratio=1.15)
    dx_nose_le = float(x_nose[1] - x_nose[0])
    dx_nose_aft = float(x_nose[-1] - x_nose[-2])

    xs = _concat_segments([
        _stretch_1d(-6.5, 0.0, dx_nose_le, n_up, reverse=True),                  # upstream matched to nose
        x_nose,                                                                   # hemispherical nose
        _double_matched_1d(r0, x_wing_le, dx_nose_aft, dx_wing_end, n_fwd),      # fwd hull matched both ends
        x_wing,                                                                   # main wing (cosine cells)
        _stretch_1d(x_wing_te, x_taper, dx_wing_end, n_mid, reverse=False),      # mid hull matched to wing TE
        _stretch_1d(x_taper, x_tail_le, dx_tail_end, n_fun, reverse=True),       # fwd funnel matched to tail LE
        x_tail,                                                                   # empennage (cosine cells)
        _stretch_1d(x_tail_te, x_end, dx_tail_end, n_aft, reverse=False),        # aft cone matched to tail TE
        _stretch_1d(x_end, 22.0, dx_wake, n_wake, reverse=False),                # wake region
    ])

    y_inner = _cosine_1d(r0, y_htail, n_yin, blend=0.55)
    y_outer = _cosine_1d(y_htail, y_wing, n_yout, blend=0.62)
    dy_tip = float(y_outer[-1] - y_outer[-2])
    y_hull = (
        _graded_1d(y_fin, r0, n_hull_y, ratio=1.0)
        if res == "coarse"
        else _stretch_1d(y_fin, r0, float(y_inner[1] - y_inner[0]), n_hull_y, reverse=True)
    )
    ys = _concat_segments([
        _graded_1d(0.0, y_fin, n_fin_y, ratio=1.0),                                    # vertical fin half-thickness
        y_hull,                                                                         # hull core
        y_inner,                                                                        # inner wing / h-tail (cosine)
        y_outer,                                                                        # outer wing (cosine toward tip)
        _stretch_1d(y_wing, 13.0, dy_tip, n_yfar, reverse=False),                      # spanwise farfield matched to tip
    ])

    z_vfin = _cosine_1d(r0, z_vtail, n_vfin, blend=0.58)
    dz_vfin_root = float(z_vfin[1] - z_vfin[0])
    dz_vfin_tip = float(z_vfin[-1] - z_vfin[-2])
    zs = _concat_segments([
        _stretch_1d(-6.5, -r0, dz_vfin_root, n_zlow, reverse=True),              # lower farfield
        _graded_1d(-r0, -z_wing, n_zhull, ratio=0.8),                            # lower fuselage
        _graded_1d(-z_wing, z_wing, n_zslab, ratio=1.0),                         # wing / h-tail slab
        _graded_1d(z_wing, r0, n_zhull, ratio=1.25),                             # upper fuselage
        z_vfin,                                                                   # vertical fin (cosine cells)
        _stretch_1d(z_vtail, 6.5, dz_vfin_tip, n_zup, reverse=False),            # upper farfield matched to fin tip
    ])

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    zc = 0.5 * (zs[:-1] + zs[1:])

    # 2. Carve topological solid cavity on the structured background grid
    XC, YC, ZC = np.meshgrid(xc, yc, zc, indexing="ij")
    solid_fus = (XC >= 0.0) & (XC <= x_end) & (YC <= r0) & (np.abs(ZC) <= r0)
    solid_wing = (XC >= x_wing_le) & (XC <= x_wing_te) & (YC >= r0) & (YC <= y_wing) & (np.abs(ZC) <= z_wing)
    solid_htail = (XC >= x_tail_le) & (XC <= x_tail_te) & (YC >= r0) & (YC <= y_htail) & (np.abs(ZC) <= z_wing)
    solid_vtail = (XC >= x_tail_le) & (XC <= x_tail_te) & (YC <= y_fin) & (ZC >= r0) & (ZC <= z_vtail)
    solid = solid_fus | solid_wing | solid_htail | solid_vtail
    fluid = ~solid

    ny1, nz1 = ny + 1, nz + 1

    def nid(i: NDArray[np.int64], j: NDArray[np.int64], k: NDArray[np.int64]) -> NDArray[np.int64]:
        return (i * ny1 + j) * nz1 + k

    # 3. Body-fitted smooth coordinate warping of the background grid BEFORE O-grid pillowing!
    #    3a. Funnel-following warp in the aft taper region so horizontal & vertical stabilizers
    #        attach organically to the tapered fuselage without stretched cells.
    #    3b. Gentle farfield block inclination fanning outward away from the nose, tail, and wingtip
    #        so blocks near the wingtip and nose/tail are naturally inclined and low-skew.
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    X_w = X.copy()
    Y_w = Y.copy()
    Z_w = Z.copy()

    # 3a. Aft funnel coordinate contraction (ONLY for x > x_taper, smoothly decaying in the wake)
    r_prof = np.where(
        X > x_taper,
        _fuselage_radius(X, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail),
        r0,
    )
    # Decay funnel contraction downstream of x_end smoothly over the wake
    wake_decay = np.where(
        X <= x_end,
        1.0,
        np.exp(-((X - x_end) / 3.5) ** 2),
    )
    taper_ratio = 1.0 - (1.0 - r_prof / r0) * wake_decay  # in [r_tail/r0, 1.0]
    # Apply contraction to the fuselage core (y <= r0, |z| <= r0) and blend smoothly to outer box
    y_max_dom = ys[-1]
    z_max_dom = zs[-1]
    # Smooth radial mapping for Y: [0, r0] -> [0, r_loc], [r0, y_max] -> [r_loc, y_max]
    r_loc_grid = r0 * taper_ratio
    # Keep y_fin intact for vertical fin thickness, contract [y_fin, r0] smoothly
    in_y_core = Y <= r0
    # Smoothly map y in [0, r0] -> y * taper_ratio, and [r0, y_max] linearly to keep y_max fixed
    # (except keep vertical fin thickness >= 0.72 * y_fin on symmetry)
    y_core_new = np.where(
        Y <= y_fin,
        Y * (0.72 + 0.28 * taper_ratio),
        y_fin * (0.72 + 0.28 * taper_ratio)
        + (Y - y_fin) / max(r0 - y_fin, 1e-9) * (r_loc_grid - y_fin * (0.72 + 0.28 * taper_ratio)),
    )
    # Outside r0, blend Y smoothly from r_loc_grid at y=r0 to y_max at y=y_max_dom
    # while keeping the wingtip y_wing and h-tail tip y_htail anchored in their x-bands
    y_out_shift = (r_loc_grid - r0) * np.maximum(0.0, 1.0 - (Y - r0) / max(y_htail - r0, 1e-9))
    # Only shift y outside r0 in the aft taper region (x > x_taper)
    Y_w = np.where(in_y_core, y_core_new, Y + y_out_shift)

    # Smoothly map Z in [-r0, r0] -> Z * taper_ratio (keeping wing/htail thickness z_wing intact!),
    # and blend smoothly to z_min / z_max!
    abs_z = np.abs(Z)
    sgn_z = np.sign(Z)
    z_wing_loc = z_wing * (0.72 + 0.28 * taper_ratio)
    in_z_wing = abs_z <= z_wing
    in_z_core = (abs_z > z_wing) & (abs_z <= r0)
    z_core_new = np.where(
        in_z_wing,
        Z * (0.72 + 0.28 * taper_ratio),
        sgn_z * (z_wing_loc + (abs_z - z_wing) / max(r0 - z_wing, 1e-9) * (r_loc_grid - z_wing_loc)),
    )
    # Outside |z| > r0, blend smoothly to z_vtail and farfield so vertical fin sits flush on r_loc_grid!
    z_span_blend = np.where(
        Z > r0,
        np.maximum(0.0, 1.0 - (Z - r0) / max(z_vtail - r0, 1e-9)),
        np.maximum(0.0, 1.0 - (abs_z - r0) / max(z_max_dom - r0, 1e-9)),
    )
    z_out_new = Z + sgn_z * (r_loc_grid - r0) * z_span_blend
    Z_w = np.where(abs_z <= r0, z_core_new, z_out_new)

    # 3b. Gentle outward inclination of upstream/downstream/spanwise blocks away from the aircraft
    #     Slide outer x-planes slightly back near the tail and slightly forward near the nose
    #     as a smooth function of distance from the body, keeping inlet/outlet planes flat!
    x_min_dom, x_max_dom = xs[0], xs[-1]
    rad_yz = np.sqrt(Y_w**2 + Z_w**2)
    far_weight = np.clip((rad_yz - r0) / 5.0, 0.0, 1.0)
    far_weight = 3.0 * far_weight**2 - 2.0 * far_weight**3  # smoothstep
    # Envelope vanishing at x_min_dom, wing chord, and x_max_dom
    nose_slide = -0.55 * far_weight * np.exp(-((X - 0.3) / 2.2) ** 2) * (1.0 - np.exp(-((X - x_min_dom) / 1.5) ** 2))
    tail_slide = +0.70 * far_weight * np.exp(-((X - 9.6) / 2.5) ** 2) * (1.0 - np.exp(-((X - x_max_dom) / 2.0) ** 2))
    # Suppress x-slide across the wing and empennage chord bands so wings/tails stay flush with grid
    wing_keep = 1.0 - np.exp(-((X - 3.8) / 1.4) ** 4)
    tail_keep = 1.0 - np.exp(-((X - 8.75) / 1.35) ** 4)
    X_w = X + (nose_slide + tail_slide) * wing_keep * tail_keep
    # Keep inlet and outlet planes strictly flat
    X_w[0, :, :] = x_min_dom
    X_w[-1, :, :] = x_max_dom

    bg_coords = np.column_stack((X_w.ravel(), Y_w.ravel(), Z_w.ravel()))

    # Build fluid hex8 connectivity (VTK hex8 ordering)
    fi, fj, fk = np.nonzero(fluid)
    bg_hex = np.column_stack([
        nid(fi, fj, fk),
        nid(fi + 1, fj, fk),
        nid(fi + 1, fj + 1, fk),
        nid(fi, fj + 1, fk),
        nid(fi, fj, fk + 1),
        nid(fi + 1, fj, fk + 1),
        nid(fi + 1, fj + 1, fk + 1),
        nid(fi, fj + 1, fk + 1),
    ]).astype(np.int64)

    # 4. Extract watertight aircraft surface quads (oriented with normal INTO the fluid)
    surf_quads_list: List[NDArray[np.int64]] = []

    def _add_interface_faces(mask: NDArray[np.bool_], quad_fn) -> None:
        ii, jj, kk = np.nonzero(mask)
        if ii.size > 0:
            surf_quads_list.append(quad_fn(ii, jj, kk))

    m = np.zeros((nx, ny, nz), dtype=bool)
    m[1:, :, :] = solid[1:, :, :] & fluid[:-1, :, :]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i, j, k), nid(i, j, k + 1), nid(i, j + 1, k + 1), nid(i, j + 1, k)]))

    m[:] = False
    m[:-1, :, :] = solid[:-1, :, :] & fluid[1:, :, :]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i + 1, j + 1, k + 1), nid(i + 1, j, k + 1)]))

    m[:] = False
    m[:, 1:, :] = solid[:, 1:, :] & fluid[:, :-1, :]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j, k + 1), nid(i, j, k + 1)]))

    m[:] = False
    m[:, :-1, :] = solid[:, :-1, :] & fluid[:, 1:, :]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i, j + 1, k), nid(i, j + 1, k + 1), nid(i + 1, j + 1, k + 1), nid(i + 1, j + 1, k)]))

    m[:] = False
    m[:, :, 1:] = solid[:, :, 1:] & fluid[:, :, :-1]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i, j, k), nid(i, j + 1, k), nid(i + 1, j + 1, k), nid(i + 1, j, k)]))

    m[:] = False
    m[:, :, :-1] = solid[:, :, :-1] & fluid[:, :, 1:]
    _add_interface_faces(m, lambda i, j, k: np.column_stack([nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]))

    surf_quads = np.vstack(surf_quads_list).astype(np.int64)
    surf_nodes = np.unique(surf_quads)
    n_surf = surf_nodes.size

    # Use ORIGINAL unwarped box coords to cleanly classify geometric regions
    orig_coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    box_orig = orig_coords[surf_nodes]
    bx, by, bz = box_orig[:, 0], box_orig[:, 1], box_orig[:, 2]
    on_sym = by < 1e-12

    in_wing = (by > r0 + 1e-9) & (bx >= x_wing_le - 1e-9) & (bx <= x_wing_te + 1e-9) & (np.abs(bz) <= z_wing + 1e-9)
    in_htail = (by > r0 + 1e-9) & (bx >= x_tail_le - 1e-9) & (bx <= x_tail_te + 1e-9) & (np.abs(bz) <= z_wing + 1e-9)
    in_vtail = (bz > r0 + 1e-9) & (bx >= x_tail_le - 1e-9) & (bx <= x_tail_te + 1e-9) & (by <= y_fin + 1e-9)
    in_fus = ~(in_wing | in_htail | in_vtail)

    # 5. Project surface vertices onto the exact smooth analytic airplane surface!
    air_pts = bg_coords[surf_nodes].copy()

    # 5a. Fuselage: smooth spherical nose + round cylinder + funnel taper + rounded tail dome
    fx, fy, fz = bx[in_fus], by[in_fus], bz[in_fus]
    new_fx = air_pts[in_fus, 0].copy()
    new_fy = air_pts[in_fus, 1].copy()
    new_fz = air_pts[in_fus, 2].copy()

    nose_mask = fx < r0 - 1e-9
    if np.any(nose_mask):
        # Smooth equal-angle cube-to-hemisphere projection (avoids corner bunching!)
        u = np.clip((fx[nose_mask] - r0) / r0, -1.0, 0.0)
        v = np.clip(fy[nose_mask] / r0, 0.0, 1.0)
        w = np.clip(fz[nose_mask] / r0, -1.0, 1.0)
        # Spherified cube formula (elliptical mapping: maps cube uniformly onto sphere!)
        u2, v2, w2 = u * u, v * v, w * w
        sx = u * np.sqrt(np.maximum(1.0 - 0.5 * (v2 + w2) + (v2 * w2) / 3.0, 0.0))
        sy = v * np.sqrt(np.maximum(1.0 - 0.5 * (w2 + u2) + (w2 * u2) / 3.0, 0.0))
        sz = w * np.sqrt(np.maximum(1.0 - 0.5 * (u2 + v2) + (u2 * v2) / 3.0, 0.0))
        # Normalize to exact radius r0
        snorm = np.sqrt(sx * sx + sy * sy + sz * sz)
        sx, sy, sz = sx / np.maximum(snorm, 1e-12), sy / np.maximum(snorm, 1e-12), sz / np.maximum(snorm, 1e-12)
        new_fx[nose_mask] = r0 + r0 * sx
        new_fy[nose_mask] = r0 * sy
        new_fz[nose_mask] = r0 * sz

    body_mask = ~nose_mask
    if np.any(body_mask):
        fx_b = fx[body_mask]
        r_target = _fuselage_radius(fx_b, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail)
        at_tail_cap = fx_b > x_end - 1e-9
        # Spherified square-to-circle in (y, z) using normalized box coords (v, w) in [0,1] x [-1,1]
        v_b = np.clip(fy[body_mask] / r0, 0.0, 1.0)
        w_b = np.clip(fz[body_mask] / r0, -1.0, 1.0)
        cy = v_b * np.sqrt(np.maximum(1.0 - 0.5 * w_b * w_b, 0.0))
        cz = w_b * np.sqrt(np.maximum(1.0 - 0.5 * v_b * v_b, 0.0))
        # Side wall: exact circle of radius r_target
        side = ~at_tail_cap
        c_rad = np.sqrt(cy * cy + cz * cz)
        cy_s = np.where(side & (c_rad > 1e-9), cy / np.maximum(c_rad, 1e-9), cy)
        cz_s = np.where(side & (c_rad > 1e-9), cz / np.maximum(c_rad, 1e-9), cz)
        new_fy[body_mask] = r_target * cy_s
        new_fz[body_mask] = r_target * cz_s
        new_fx[body_mask] = fx_b
        if np.any(at_tail_cap):
            idx_tc = np.nonzero(body_mask)[0][at_tail_cap]
            rho_cap = np.sqrt(new_fy[idx_tc] ** 2 + new_fz[idx_tc] ** 2)
            dome = np.sqrt(np.maximum(r_tail * r_tail - rho_cap * rho_cap, 0.0))
            new_fx[idx_tc] = x_end + 0.85 * dome

    air_pts[in_fus, 0] = new_fx
    air_pts[in_fus, 1] = new_fy
    air_pts[in_fus, 2] = new_fz

    # 5b. Main wing: smooth NACA-0012 thickness + exact cylindrical root intersection + rounded tip
    wing_root = (np.abs(by - r0) < 1e-9) & (bx >= x_wing_le - 1e-9) & (bx <= x_wing_te + 1e-9) & (np.abs(bz) <= z_wing + 1e-9)
    if np.any(wing_root):
        rx, rz = bx[wing_root], bz[wing_root]
        xi_r = (rx - x_wing_le) / (x_wing_te - x_wing_le)
        yt_r = _naca_half_thickness(xi_r, t_max=z_wing)
        z_new = (rz / z_wing) * yt_r
        air_pts[wing_root, 0] = rx
        air_pts[wing_root, 2] = z_new
        air_pts[wing_root, 1] = np.sqrt(np.maximum(r0 * r0 - z_new * z_new, 1e-6))

    if np.any(in_wing):
        wx, wy, wz = bx[in_wing], by[in_wing], bz[in_wing]
        xi_w = (wx - x_wing_le) / (x_wing_te - x_wing_le)
        yt_w = _naca_half_thickness(xi_w, t_max=z_wing)
        z_new = (wz / z_wing) * yt_w
        y_root_w = np.sqrt(np.maximum(r0 * r0 - z_new * z_new, 1e-6))
        s_span = np.clip((wy - r0) / (y_wing - r0), 0.0, 1.0)
        air_pts[in_wing, 0] = wx
        air_pts[in_wing, 1] = y_root_w + s_span * (y_wing - y_root_w)
        air_pts[in_wing, 2] = z_new
        # Smooth rounded wingtip bevel on tip face
        at_tip = wy > y_wing - 1e-9
        if np.any(at_tip):
            idx_w = np.nonzero(in_wing)[0][at_tip]
            z_frac = np.abs(bz[idx_w]) / z_wing
            air_pts[idx_w, 1] = y_wing + 0.06 * (1.0 - z_frac * z_frac)
            air_pts[idx_w, 2] *= 0.78

    # 5c. Horizontal stabilizer: NACA-0012 thickness + exact funnel root intersection
    htail_root = (np.abs(by - r0) < 1e-9) & (bx >= x_tail_le - 1e-9) & (bx <= x_tail_te + 1e-9) & (np.abs(bz) <= z_wing + 1e-9)
    if np.any(htail_root):
        rx, rz = bx[htail_root], bz[htail_root]
        r_loc = _fuselage_radius(rx, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail)
        xi_r = (rx - x_tail_le) / (x_tail_te - x_tail_le)
        yt_r = np.minimum(_naca_half_thickness(xi_r, t_max=0.68 * z_wing), 0.45 * r_loc)
        z_new = (rz / z_wing) * yt_r
        air_pts[htail_root, 0] = rx
        air_pts[htail_root, 2] = z_new
        air_pts[htail_root, 1] = np.sqrt(np.maximum(r_loc * r_loc - z_new * z_new, 1e-6))

    if np.any(in_htail):
        hx, hy, hz = bx[in_htail], by[in_htail], bz[in_htail]
        r_loc = _fuselage_radius(hx, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail)
        xi_h = (hx - x_tail_le) / (x_tail_te - x_tail_le)
        yt_h = np.minimum(_naca_half_thickness(xi_h, t_max=0.68 * z_wing), 0.45 * r_loc)
        z_new = (hz / z_wing) * yt_h
        y_root_h = np.sqrt(np.maximum(r_loc * r_loc - z_new * z_new, 1e-6))
        s_span = np.clip((hy - r0) / (y_htail - r0), 0.0, 1.0)
        air_pts[in_htail, 0] = hx
        air_pts[in_htail, 1] = y_root_h + s_span * (y_htail - y_root_h)
        air_pts[in_htail, 2] = z_new
        at_htip = hy > y_htail - 1e-9
        if np.any(at_htip):
            idx_h = np.nonzero(in_htail)[0][at_htip]
            air_pts[idx_h, 2] *= 0.78

    # 5d. Vertical stabilizer: smooth NACA-0012 half-thickness + exact funnel root intersection
    vtail_root = (np.abs(bz - r0) < 1e-9) & (bx >= x_tail_le - 1e-9) & (bx <= x_tail_te + 1e-9) & (by <= y_fin + 1e-9)
    if np.any(vtail_root):
        rx, ry = bx[vtail_root], by[vtail_root]
        r_loc = _fuselage_radius(rx, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail)
        xi_r = (rx - x_tail_le) / (x_tail_te - x_tail_le)
        yt_r = np.minimum(_naca_half_thickness(xi_r, t_max=0.82 * y_fin), 0.40 * r_loc)
        y_new = (ry / y_fin) * yt_r
        air_pts[vtail_root, 0] = rx
        air_pts[vtail_root, 1] = y_new
        air_pts[vtail_root, 2] = np.sqrt(np.maximum(r_loc * r_loc - y_new * y_new, 1e-6))

    if np.any(in_vtail):
        vx, vy, vz = bx[in_vtail], by[in_vtail], bz[in_vtail]
        r_loc = _fuselage_radius(vx, r0=r0, x_taper=x_taper, x_end=x_end, r_tail=r_tail)
        xi_v = (vx - x_tail_le) / (x_tail_te - x_tail_le)
        yt_v = np.minimum(_naca_half_thickness(xi_v, t_max=0.82 * y_fin), 0.40 * r_loc)
        y_new = (vy / y_fin) * yt_v
        z_root_v = np.sqrt(np.maximum(r_loc * r_loc - y_new * y_new, 1e-6))
        s_h = np.clip((vz - r0) / (z_vtail - r0), 0.0, 1.0)
        air_pts[in_vtail, 0] = vx
        air_pts[in_vtail, 1] = y_new
        air_pts[in_vtail, 2] = z_root_v + s_h * (z_vtail - z_root_v)
        at_vtip = vz > z_vtail - 1e-9
        if np.any(at_vtip):
            idx_v = np.nonzero(in_vtail)[0][at_vtip]
            air_pts[idx_v, 1] *= 0.78

    air_pts[on_sym, 1] = 0.0

    # 6. Compute SMOOTH outward vertex normals directly on the curved airplane surface!
    #    This makes the O-grid shell wrap organically around the spherical nose, cylinder,
    #    wing-body junction, wingtip, tapered funnel, and vertical/horizontal stabilizers.
    n_bg = bg_coords.shape[0]
    surf_local = np.full(n_bg, -1, dtype=np.int64)
    surf_local[surf_nodes] = np.arange(n_surf, dtype=np.int64)
    sq_loc = surf_local[surf_quads]  # (n_q, 4)

    p0 = air_pts[sq_loc[:, 0]]
    p1 = air_pts[sq_loc[:, 1]]
    p2 = air_pts[sq_loc[:, 2]]
    p3 = air_pts[sq_loc[:, 3]]
    fnorm = 0.5 * (np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0))
    fnorm_len = np.linalg.norm(fnorm, axis=1, keepdims=True)
    fnorm_unit = fnorm / np.maximum(fnorm_len, 1e-15)
    # Weight by sqrt(area) so small LE/TE/fin quads and larger hull quads blend smoothly
    fweight = np.sqrt(np.maximum(fnorm_len, 1e-15))
    vnorm_s = np.zeros((n_surf, 3), dtype=np.float64)
    for c in range(4):
        np.add.at(vnorm_s, sq_loc[:, c], fnorm_unit * fweight)
    vnorm_s[on_sym, 1] = 0.0
    vnorm_s /= np.maximum(np.linalg.norm(vnorm_s, axis=1, keepdims=True), 1e-15)

    # One gentle surface-graph normal smoothing pass to round concave wing-hull & tail-hull fillets
    s_edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    se0 = sq_loc[:, s_edges[:, 0]].ravel()
    se1 = sq_loc[:, s_edges[:, 1]].ravel()
    s_src = np.concatenate([se0, se1])
    s_dst = np.concatenate([se1, se0])
    s_deg = np.bincount(s_src, minlength=n_surf).astype(np.float64)
    for _ in range(5):
        n_acc = np.zeros_like(vnorm_s)
        np.add.at(n_acc, s_src, vnorm_s[s_dst])
        vnorm_s = 0.65 * vnorm_s + 0.35 * (n_acc / np.maximum(s_deg[:, None], 1.0))
        vnorm_s[on_sym, 1] = 0.0
        vnorm_s /= np.maximum(np.linalg.norm(vnorm_s, axis=1, keepdims=True), 1e-15)

    # Smoothly graded O-grid outer shell thickness capped by local surface edge length
    # so adjacent normal rays never overtake neighboring nodes even on the tapered tail
    edge_vecs = air_pts[s_dst] - air_pts[s_src]
    edge_lens = np.linalg.norm(edge_vecs, axis=1)
    min_edge = np.full(n_surf, np.inf, dtype=np.float64)
    np.minimum.at(min_edge, s_src, edge_lens)
    ogrid_thick = np.full(n_surf, 0.085, dtype=np.float64)
    ogrid_thick[in_wing] = 0.065
    ogrid_thick[in_htail] = 0.045
    ogrid_thick[in_vtail] = 0.040
    ogrid_thick = np.minimum(ogrid_thick, 0.50 * min_edge)
    for _ in range(6):
        t_acc = np.zeros(n_surf, dtype=np.float64)
        np.add.at(t_acc, s_src, ogrid_thick[s_dst])
        ogrid_thick = 0.5 * ogrid_thick + 0.5 * (t_acc / np.maximum(s_deg, 1.0))
    ogrid_thick = np.minimum(ogrid_thick, 0.48 * min_edge)

    # Gentle miter factor at corners (clamped to [1.0, 1.25] so rays never overtake neighbor nodes)
    min_cos = np.ones(n_surf, dtype=np.float64)
    for c in range(4):
        v_ids = sq_loc[:, c]
        cos_vf = np.einsum("qi,qi->q", vnorm_s[v_ids], fnorm_unit)
        np.minimum.at(min_cos, v_ids, cos_vf)
    miter = 1.0 / np.clip(min_cos, 1.0 / 1.25, 1.0)

    outer_pts = air_pts + (ogrid_thick * miter)[:, None] * vnorm_s
    outer_pts[on_sym, 1] = 0.0

    # 7. Harmonic displacement Laplacian smoothing (solves lap(dx) = 0) so cosine clustering
    #    and matched cell sizes are preserved while smoothly accommodating the curved O-grid shell
    disp = np.zeros_like(bg_coords)
    disp[surf_nodes] = outer_pts - bg_coords[surf_nodes]

    on_xmin = orig_coords[:, 0] <= xs[0] + 1e-12
    on_xmax = orig_coords[:, 0] >= xs[-1] - 1e-12
    on_ymin = orig_coords[:, 1] <= ys[0] + 1e-12
    on_ymax = orig_coords[:, 1] >= ys[-1] - 1e-12
    on_zmin = orig_coords[:, 2] <= zs[0] + 1e-12
    on_zmax = orig_coords[:, 2] >= zs[-1] - 1e-12

    fixed_node = on_xmin | on_xmax | on_ymax | on_zmin | on_zmax
    fixed_node[surf_nodes] = True

    hex_edges = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ], dtype=np.int64)
    e0 = bg_hex[:, hex_edges[:, 0]].ravel()
    e1 = bg_hex[:, hex_edges[:, 1]].ravel()
    src = np.concatenate([e0, e1])
    dst = np.concatenate([e1, e0])
    edge_keys = src * n_bg + dst
    _, uniq_idx = np.unique(edge_keys, return_index=True)
    src = src[uniq_idx]
    dst = dst[uniq_idx]
    deg = np.bincount(src, minlength=n_bg).astype(np.float64)
    free_mask = (~fixed_node) & (deg > 0)

    for _ in range(smooth_iters):
        acc = np.zeros_like(disp)
        np.add.at(acc, src, disp[dst])
        avg = acc / np.maximum(deg[:, None], 1.0)
        disp[free_mask] = 0.35 * disp[free_mask] + 0.65 * avg[free_mask]
        disp[on_ymin & free_mask, 1] = 0.0

    bg_coords_smooth = bg_coords + disp
    bg_coords_smooth[on_ymin, 1] = 0.0

    # 8. Pillow / insert `n_ogrid` smoothly-graded conformal O-grid hex8 layers
    alphas = _graded_1d(0.0, 1.0, n_ogrid, ratio=1.35)
    layer_node_ids = np.empty((n_ogrid + 1, n_surf), dtype=np.int64)
    extra_coords_list: List[NDArray[np.float64]] = []
    next_id = n_bg
    for lyr in range(n_ogrid):
        a = alphas[lyr]
        pts_l = (1.0 - a) * air_pts + a * outer_pts
        pts_l[on_sym, 1] = 0.0
        extra_coords_list.append(pts_l)
        layer_node_ids[lyr] = np.arange(next_id, next_id + n_surf, dtype=np.int64)
        next_id += n_surf
    layer_node_ids[n_ogrid] = surf_nodes

    all_coords_raw = np.vstack([bg_coords_smooth] + extra_coords_list)

    ogrid_hex_list: List[NDArray[np.int64]] = []
    for lyr in range(n_ogrid):
        bot = layer_node_ids[lyr, sq_loc]
        top = layer_node_ids[lyr + 1, sq_loc]
        ogrid_hex_list.append(np.hstack([bot, top]))
    ogrid_hex = np.vstack(ogrid_hex_list).astype(np.int64)

    all_hex_raw = np.vstack([bg_hex, ogrid_hex])

    # 9. Extract all 2D boundary quad patches
    wall_quads = layer_node_ids[0, sq_loc]

    def _extract_box_bnd(i_sl, j_sl, k_sl, quad_fn) -> NDArray[np.int64]:
        sub = fluid[i_sl, j_sl, k_sl]
        ii, jj, kk = np.nonzero(sub)
        return quad_fn(ii, jj, kk).astype(np.int64)

    inlet_quads = _extract_box_bnd(
        slice(0, 1), slice(None), slice(None),
        lambda i, j, k: np.column_stack([nid(i, j, k), nid(i, j, k + 1), nid(i, j + 1, k + 1), nid(i, j + 1, k)]),
    )
    outlet_quads = _extract_box_bnd(
        slice(nx - 1, nx), slice(None), slice(None),
        lambda i, j, k: np.column_stack([nid(i + nx, j, k), nid(i + nx, j + 1, k), nid(i + nx, j + 1, k + 1), nid(i + nx, j, k + 1)]),
    )
    far_ymax = _extract_box_bnd(
        slice(None), slice(ny - 1, ny), slice(None),
        lambda i, j, k: np.column_stack([nid(i, j + ny, k), nid(i, j + ny, k + 1), nid(i + 1, j + ny, k + 1), nid(i + 1, j + ny, k)]),
    )
    far_zmin = _extract_box_bnd(
        slice(None), slice(None), slice(0, 1),
        lambda i, j, k: np.column_stack([nid(i, j, k), nid(i, j + 1, k), nid(i + 1, j + 1, k), nid(i + 1, j, k)]),
    )
    far_zmax = _extract_box_bnd(
        slice(None), slice(None), slice(nz - 1, nz),
        lambda i, j, k: np.column_stack([nid(i, j, k + nz), nid(i + 1, j, k + nz), nid(i + 1, j + 1, k + nz), nid(i, j + 1, k + nz)]),
    )
    farfield_quads = np.vstack([far_ymax, far_zmin, far_zmax])

    sym_bg = _extract_box_bnd(
        slice(None), slice(0, 1), slice(None),
        lambda i, j, k: np.column_stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j, k + 1), nid(i, j, k + 1)]),
    )
    sym_ogrid_list: List[NDArray[np.int64]] = []
    for e_a, e_b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        qa_loc = sq_loc[:, e_a]
        qb_loc = sq_loc[:, e_b]
        both_sym = on_sym[qa_loc] & on_sym[qb_loc]
        if np.any(both_sym):
            qa_s = qa_loc[both_sym]
            qb_s = qb_loc[both_sym]
            for lyr in range(n_ogrid):
                sym_ogrid_list.append(np.column_stack([
                    layer_node_ids[lyr, qa_s],
                    layer_node_ids[lyr, qb_s],
                    layer_node_ids[lyr + 1, qb_s],
                    layer_node_ids[lyr + 1, qa_s],
                ]))
    sym_quads = np.vstack([sym_bg] + sym_ogrid_list) if sym_ogrid_list else sym_bg

    # 10. Compact node numbering
    used_nodes = np.unique(all_hex_raw)
    remap = np.full(all_coords_raw.shape[0], -1, dtype=np.int64)
    remap[used_nodes] = np.arange(used_nodes.size, dtype=np.int64)

    coords = np.ascontiguousarray(all_coords_raw[used_nodes], dtype=np.float64)
    hex_conn = np.ascontiguousarray(remap[all_hex_raw], dtype=np.int64)

    bnd_quads = np.vstack([
        remap[inlet_quads],
        remap[outlet_quads],
        remap[farfield_quads],
        remap[sym_quads],
        remap[wall_quads],
    ]).astype(np.int64)
    bnd_tags = np.concatenate([
        np.full(inlet_quads.shape[0], 10, dtype=np.int64),
        np.full(outlet_quads.shape[0], 11, dtype=np.int64),
        np.full(farfield_quads.shape[0], 12, dtype=np.int64),
        np.full(sym_quads.shape[0], 13, dtype=np.int64),
        np.full(wall_quads.shape[0], 14, dtype=np.int64),
    ])

    blocks = [
        ElementBlock("hex8", hex_conn, np.ones(hex_conn.shape[0], dtype=np.int64)),
        ElementBlock("quad4", bnd_quads, bnd_tags),
    ]
    phys_names = {
        "fluid": (1, 3),
        "inlet": (10, 2),
        "outlet": (11, 2),
        "farfield": (12, 2),
        "symmetry": (13, 2),
        "aircraft_wall": (14, 2),
    }
    geom = Geometry(coords=coords, blocks=blocks, physical_names=phys_names)
    scaled_j = _compute_hex_scaled_jacobian(coords, hex_conn)
    stats = {
        "n_nodes": float(coords.shape[0]),
        "n_hex": float(hex_conn.shape[0]),
        "n_ogrid_hex": float(ogrid_hex.shape[0]),
        "n_wall_quads": float(wall_quads.shape[0]),
        "n_sym_quads": float(sym_quads.shape[0]),
        "min_scaled_j": float(np.min(scaled_j)),
        "p05_scaled_j": float(np.percentile(scaled_j, 5)),
        "median_scaled_j": float(np.median(scaled_j)),
    }
    return geom, stats


def export_airplane_mesh_preview(
    resolution: str = "fine",
    out_dir: Path | str = "examples/results/airplane_rans_3d",
) -> Tuple[Path, Path]:
    """Generate the airplane O-grid mesh, check quality, and export volume + surface VTU previews."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    geom, stats = build_airplane_ogrid_mesh(resolution=resolution)
    quality = geom.check_quality()
    scaled_j = _compute_hex_scaled_jacobian(geom.coords, geom.blocks[0].connectivity)

    print(f"Airplane 3D All-Hex O-Grid Mesh Summary (resolution={resolution!r}):")
    print(f"  Nodes:            {int(stats['n_nodes']):,}")
    print(f"  Total hex8:       {int(stats['n_hex']):,}  (O-grid BL shell: {int(stats['n_ogrid_hex']):,})")
    print(f"  Wall quad4:       {int(stats['n_wall_quads']):,}")
    print(f"  Symmetry quad4:   {int(stats['n_sym_quads']):,}")
    print(
        f"  Quality check:    is_valid={quality.is_valid}, inverted={len(quality.inverted_elements)}, "
        f"min_det_j={quality.min_det_j:.4e}"
    )
    print(
        f"  Scaled Jacobian:  min={stats['min_scaled_j']:.3f}, p05={stats['p05_scaled_j']:.3f}, "
        f"median={stats['median_scaled_j']:.3f}  (1.0 = ideal cube)"
    )
    if not quality.is_valid:
        raise RuntimeError(f"Generated airplane mesh has {len(quality.inverted_elements)} inverted elements!")

    vol_vtu = write_vtu(
        out_path / f"airplane_mesh_volume_{resolution}.vtu",
        geom,
        cell_data={"scaled_jacobian": [scaled_j]},
        min_dim=3,
    )

    bnd_block = geom.blocks[1]
    mask_view = np.isin(bnd_block.physical_tags, [13, 14])
    surf_geom = Geometry(
        coords=geom.coords,
        blocks=[ElementBlock("quad4", bnd_block.connectivity[mask_view], bnd_block.physical_tags[mask_view])],
        physical_names={"symmetry": (13, 2), "aircraft_wall": (14, 2)},
    )
    surf_vtu = write_vtu(out_path / f"airplane_mesh_surface_{resolution}.vtu", surf_geom, min_dim=2)
    print(f"  Exported volume preview:  {vol_vtu}")
    print(f"  Exported surface preview: {surf_vtu}")
    return vol_vtu, surf_vtu


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate 3D all-hex O-grid airplane mesh preview.")
    parser.add_argument("--resolution", choices=("coarse", "fine"), default="fine")
    args = parser.parse_args()
    export_airplane_mesh_preview(resolution=args.resolution)
