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

"""General mesh-to-mesh field interpolation and unified initial-value construction.

Supports initializing any :class:`~awkt.dof.dof_manager.DOFManager` field from:
  1. A constant scalar or vector value,
  2. An analytic callable ``fn(coords)`` or ``fn(coords, time)``, or
  3. A saved VTU/VTK solution file (or in-memory ``(coords, fields)`` source)
     interpolated onto a refined or re-meshed target geometry after validating
     geometric correlation between source and target meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import meshio
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from awkt.dof.dof_manager import DOFManager

FieldInitSpec = Union[
    float,
    int,
    Sequence[float],
    NDArray[np.float64],
    Callable[..., NDArray[np.float64]],
    str,
    Path,
]


@dataclass(frozen=True)
class MeshCorrelationReport:
    """Geometric correlation diagnostics between a source and target mesh."""

    is_compatible: bool
    spatial_dim: int
    domain_diagonal: float
    max_bbox_rel_diff: float
    forward_p99_rel_dist: float
    reverse_p99_rel_dist: float
    outside_fraction: float
    reason: str = ""


def _align_coord_dims(
    src_coords: NDArray[np.float64], dst_coords: NDArray[np.float64]
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Align 2D/3D coordinate arrays when a 2D VTU carries a flat ``z = 0`` column."""
    src = np.asarray(src_coords, dtype=np.float64)
    dst = np.asarray(dst_coords, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2:
        raise ValueError(f"Expected 2D coordinate arrays (N, d), got src={src.shape}, dst={dst.shape}.")
    if src.shape[0] == 0 or dst.shape[0] == 0:
        raise ValueError("Cannot interpolate with an empty source or target mesh.")

    ds, dd = src.shape[1], dst.shape[1]
    if ds == dd:
        return src, dst
    # VTK/VTU files always store 3D points; trim flat z==0 column(s) when target is 1D/2D
    if ds > dd and np.allclose(src[:, dd:], 0.0, atol=1e-12):
        return src[:, :dd], dst
    if dd > ds and np.allclose(dst[:, ds:], 0.0, atol=1e-12):
        return src, dst[:, :ds]
    raise ValueError(
        f"Incompatible spatial dimensions between source mesh ({ds}D) and target mesh ({dd}D)."
    )


def validate_mesh_correlation(
    src_coords: NDArray[np.float64],
    dst_coords: NDArray[np.float64],
    *,
    max_bbox_rel_diff: float = 0.05,
    max_hausdorff_rel: float = 0.10,
    max_outside_frac: float = 0.05,
    raise_on_mismatch: bool = True,
) -> MeshCorrelationReport:
    """Verify that source and target meshes represent the same physical geometry.

    Checks three invariants relative to the target domain bounding-box diagonal ``L_diag``:
      1. **Bounding-box agreement** along every coordinate axis (``<= max_bbox_rel_diff``).
      2. **Bidirectional 99th-percentile nearest-neighbor distance** (symmetric coverage
         ``dst -> src`` and ``src -> dst``, ``<= max_hausdorff_rel``), which catches
         shifted, rotated, scaled, or topologically distinct domains sharing a bbox
         (e.g., a solid cylinder vs. a hollow annulus).
      3. **Outside-bbox node fraction** of target nodes lying outside the padded source
         bounding box (``<= max_outside_frac``).

    Raises:
        ValueError: If ``raise_on_mismatch=True`` and any check fails.
    """
    src, dst = _align_coord_dims(src_coords, dst_coords)
    dim = dst.shape[1]

    if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise ValueError("Source or target mesh contains non-finite coordinates.")

    src_min, src_max = np.min(src, axis=0), np.max(src, axis=0)
    dst_min, dst_max = np.min(dst, axis=0), np.max(dst, axis=0)
    diag = float(np.linalg.norm(dst_max - dst_min))
    src_diag = float(np.linalg.norm(src_max - src_min))
    ref_len = max(diag, src_diag, 1e-15)

    bbox_diff = float(
        max(np.max(np.abs(src_min - dst_min)), np.max(np.abs(src_max - dst_max))) / ref_len
    )

    pad = 1e-6 * ref_len + 1e-12
    outside_mask = np.any((dst < src_min - pad) | (dst > src_max + pad), axis=1)
    outside_frac = float(np.mean(outside_mask))

    tree_src = cKDTree(src)
    d_fwd, _ = tree_src.query(dst, k=1)
    fwd_p99 = float(np.percentile(d_fwd, 99.0) / ref_len)

    tree_dst = cKDTree(dst)
    d_rev, _ = tree_dst.query(src, k=1)
    rev_p99 = float(np.percentile(d_rev, 99.0) / ref_len)

    # Account for intrinsic coarse element spacing (cell center to vertex <= sqrt(d)/2 * h)
    # so very coarse-to-fine meshes of the same domain are accepted while true geometric
    # mismatches (shifts, scaling, missing voids/holes) are still strictly rejected.
    h_src_rel = (
        float(np.percentile(tree_src.query(src, k=2)[0][:, 1], 95.0) / ref_len)
        if src.shape[0] > 1
        else 0.0
    )
    h_dst_rel = (
        float(np.percentile(tree_dst.query(dst, k=2)[0][:, 1], 95.0) / ref_len)
        if dst.shape[0] > 1
        else 0.0
    )
    eff_hausdorff_tol = max(max_hausdorff_rel, 0.95 * max(h_src_rel, h_dst_rel))

    reasons = []
    if bbox_diff > max_bbox_rel_diff:
        reasons.append(
            f"bounding-box mismatch {bbox_diff:.3%} > {max_bbox_rel_diff:.3%} "
            f"(src=[{src_min}, {src_max}], dst=[{dst_min}, {dst_max}])"
        )
    if max(fwd_p99, rev_p99) > eff_hausdorff_tol:
        reasons.append(
            f"bidirectional surface/volume distance mismatch "
            f"(fwd_p99={fwd_p99:.3%}, rev_p99={rev_p99:.3%} > tol={eff_hausdorff_tol:.3%})"
        )
    if outside_frac > max_outside_frac:
        reasons.append(
            f"{outside_frac:.2%} of target nodes lie outside source bounding box (> {max_outside_frac:.2%})"
        )

    ok = len(reasons) == 0
    reason_str = "; ".join(reasons)
    report = MeshCorrelationReport(
        is_compatible=ok,
        spatial_dim=dim,
        domain_diagonal=diag,
        max_bbox_rel_diff=bbox_diff,
        forward_p99_rel_dist=fwd_p99,
        reverse_p99_rel_dist=rev_p99,
        outside_fraction=outside_frac,
        reason=reason_str,
    )
    if not ok and raise_on_mismatch:
        raise ValueError(
            "Source and target meshes are not geometrically correlated — refusing to interpolate: "
            + reason_str
        )
    return report


def read_vtu_fields(path: Union[str, Path]) -> Tuple[NDArray[np.float64], Dict[str, NDArray[np.float64]]]:
    """Read vertex coordinates and all point-data arrays from a ``.vtu`` / ``.vtk`` file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Solution file not found: {p}")
    mesh = meshio.read(str(p))
    coords = np.asarray(mesh.points, dtype=np.float64)
    fields: Dict[str, NDArray[np.float64]] = {
        name: np.asarray(arr, dtype=np.float64) for name, arr in mesh.point_data.items()
    }
    return coords, fields


def interpolate_field_between_meshes(
    src_coords: NDArray[np.float64],
    src_values: NDArray[np.float64],
    dst_coords: NDArray[np.float64],
    *,
    k_neighbors: int = 4,
    power: float = 2.0,
    validate: bool = True,
    max_bbox_rel_diff: float = 0.05,
    max_hausdorff_rel: float = 0.10,
    max_outside_frac: float = 0.05,
) -> NDArray[np.float64]:
    """Interpolate a nodal scalar or vector field from ``src_coords`` onto ``dst_coords``.

    Uses inverse-distance-weighted (IDW) ``k_neighbors`` nearest-neighbor interpolation
    with exact nodal coincidence recovery (``dist < 1e-12``). Validates geometric
    correlation between source and target meshes by default.
    """
    src, dst = _align_coord_dims(src_coords, dst_coords)
    vals = np.asarray(src_values, dtype=np.float64)
    if vals.shape[0] != src.shape[0]:
        raise ValueError(
            f"src_values leading dimension ({vals.shape[0]}) must match src_coords ({src.shape[0]})."
        )

    if validate:
        validate_mesh_correlation(
            src,
            dst,
            max_bbox_rel_diff=max_bbox_rel_diff,
            max_hausdorff_rel=max_hausdorff_rel,
            max_outside_frac=max_outside_frac,
            raise_on_mismatch=True,
        )

    k = max(1, min(int(k_neighbors), src.shape[0]))
    tree = cKDTree(src)
    dists, idx = tree.query(dst, k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    # Exact coincidence mask avoids 1/0 while preserving exact values at shared nodes
    coinc = dists[:, 0] < 1e-12
    w = 1.0 / np.maximum(dists, 1e-12) ** power
    w /= np.sum(w, axis=1, keepdims=True)

    if vals.ndim == 1:
        out = np.sum(w * vals[idx], axis=1)
        out[coinc] = vals[idx[coinc, 0]]
        return out

    # Vector or multi-component field (N, C, ...)
    orig_tail = vals.shape[1:]
    flat_vals = vals.reshape(vals.shape[0], -1)
    out = np.einsum("pk,pkc->pc", w, flat_vals[idx])
    out[coinc] = flat_vals[idx[coinc, 0]]
    return out.reshape((dst.shape[0],) + orig_tail)


def _eval_field_init(
    spec: Any,
    coords: NDArray[np.float64],
    n_comp: int,
    time: float,
) -> NDArray[np.float64]:
    """Evaluate a constant or callable initial value on ``coords`` -> ``(N,)`` or ``(N, n_comp)``."""
    n_pts = coords.shape[0]
    if callable(spec):
        try:
            raw = spec(coords, time)
        except TypeError:
            raw = spec(coords)
        arr = np.asarray(raw, dtype=np.float64)
    else:
        arr = np.asarray(spec, dtype=np.float64)

    if n_comp == 1:
        if arr.ndim == 0:
            return np.full(n_pts, float(arr), dtype=np.float64)
        if arr.shape == (n_pts,):
            return arr.astype(np.float64, copy=True)
        if arr.shape == (n_pts, 1):
            return arr[:, 0].astype(np.float64, copy=True)
        raise ValueError(f"Scalar initial value has incompatible shape {arr.shape} for {n_pts} nodes.")

    if arr.ndim == 0:
        return np.full((n_pts, n_comp), float(arr), dtype=np.float64)
    if arr.shape == (n_comp,):
        return np.broadcast_to(arr, (n_pts, n_comp)).copy()
    if arr.shape == (n_pts, n_comp):
        return arr.astype(np.float64, copy=True)
    # Handle 3D VTU vector arrays trimmed to 2D target fields
    if arr.ndim == 2 and arr.shape[0] == n_pts and arr.shape[1] > n_comp:
        if np.allclose(arr[:, n_comp:], 0.0, atol=1e-12):
            return arr[:, :n_comp].astype(np.float64, copy=True)
    raise ValueError(
        f"Vector initial value has incompatible shape {arr.shape} for ({n_pts}, {n_comp})."
    )


def build_initial_solution(
    dof_manager: "DOFManager",
    initial_values: Optional[Mapping[str, FieldInitSpec]] = None,
    *,
    source_file: Optional[Union[str, Path]] = None,
    field_map: Optional[Mapping[str, str]] = None,
    transforms: Optional[Mapping[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]]] = None,
    bcs: Optional[Sequence[Any]] = None,
    bc_blend_radius: float = 0.0,
    time: float = 0.0,
    k_neighbors: int = 4,
    validate_meshes: bool = True,
    max_bbox_rel_diff: float = 0.05,
    max_hausdorff_rel: float = 0.10,
    max_outside_frac: float = 0.05,
) -> NDArray[np.float64]:
    """Build a global initial DOF vector ``u0`` from constants, callables, and/or a solution file.

    Any field registered in ``dof_manager`` can be initialized from:
      - ``source_file`` (a ``.vtu`` / ``.vtk`` file interpolated onto the target mesh),
      - an entry in ``initial_values`` (a constant scalar/vector, a callable ``fn(coords[, time])``,
        or a per-field ``Path``/``str`` pointing to a ``.vtu`` file; entries in ``initial_values``
        override ``source_file`` for that field).

    Args:
        dof_manager: Target :class:`~awkt.dof.dof_manager.DOFManager`.
        initial_values: Optional mapping ``field_name -> constant | callable | vtu_path``.
        source_file: Optional default ``.vtu`` / ``.vtk`` file to warm-start matching fields.
        field_map: Optional mapping ``target_field_name -> source_vtu_point_data_name``
            (e.g. ``{"v": "velocity", "p": "pressure"}``). When omitted, exact field names
            and common aliases (``v -> velocity``, ``p -> pressure``, ``T -> temperature``)
            are checked automatically.
        transforms: Optional per-field post-interpolation transform ``fn(arr) -> arr``
            (e.g. ``{"omega": lambda w: np.log(np.maximum(w, 1e-3))}`` when switching to
            ``log_omega=True``).
        time: Time argument passed to callables ``fn(coords, time)``.
        k_neighbors: Number of nearest neighbors for IDW mesh interpolation.
        validate_meshes: Validate geometric correlation between source and target meshes
            before interpolating (raises ``ValueError`` on mismatched geometries).
    """
    geom = dof_manager.geometry
    dst_coords = geom.coords
    u0 = np.zeros(dof_manager.n_dofs, dtype=np.float64)

    default_aliases: Dict[str, Tuple[str, ...]] = {
        "v": ("v", "velocity"),
        "u": ("u", "displacement", "velocity"),
        "p": ("p", "pressure"),
        "T": ("T", "temperature"),
        "c": ("c", "concentration"),
        "h": ("h", "enthalpy"),
        "k": ("k",),
        "omega": ("omega",),
        "nu_tilde": ("nu_tilde",),
    }

    file_cache: Dict[Path, Tuple[NDArray[np.float64], Dict[str, NDArray[np.float64]]]] = {}

    def _load_file(path_like: Union[str, Path]) -> Tuple[NDArray[np.float64], Dict[str, NDArray[np.float64]]]:
        p = Path(path_like).resolve()
        if p not in file_cache:
            sc, sf = read_vtu_fields(p)
            if validate_meshes:
                validate_mesh_correlation(
                    sc,
                    dst_coords,
                    max_bbox_rel_diff=max_bbox_rel_diff,
                    max_hausdorff_rel=max_hausdorff_rel,
                    max_outside_frac=max_outside_frac,
                    raise_on_mismatch=True,
                )
            file_cache[p] = (sc, sf)
        return file_cache[p]

    def _resolve_vtu_key(fname: str, src_fields: Mapping[str, NDArray[np.float64]]) -> Optional[str]:
        if field_map and fname in field_map:
            key = field_map[fname]
            if key not in src_fields:
                raise KeyError(
                    f"Mapped source field {key!r} for {fname!r} not found in VTU point_data "
                    f"(available: {sorted(src_fields)})."
                )
            return key
        for cand in default_aliases.get(fname, (fname,)):
            if cand in src_fields:
                return cand
        return None

    inits = dict(initial_values) if initial_values is not None else {}
    unknown = [k for k in inits if k not in dof_manager.fields]
    if unknown:
        raise ValueError(f"Unknown field(s) in initial_values: {unknown}; valid: {list(dof_manager.fields)}.")

    # Pre-validate default source_file up front so mismatches fail immediately even if no field matched
    default_src = _load_file(source_file) if source_file is not None else None

    for fname, fld in dof_manager.fields.items():
        if fld.location != "nodal":
            # Only nodal fields support coordinate-based initialization here
            continue
        vals: Optional[NDArray[np.float64]] = None

        if fname in inits:
            spec = inits[fname]
            if isinstance(spec, (str, Path)):
                sc, sf = _load_file(spec)
                src_key = _resolve_vtu_key(fname, sf)
                if src_key is None:
                    raise KeyError(
                        f"Field {fname!r} not found in {spec} (available: {sorted(sf)}). "
                        "Pass `field_map={fname: src_name}`."
                    )
                interp = interpolate_field_between_meshes(
                    sc, sf[src_key], dst_coords, k_neighbors=k_neighbors, validate=False
                )
                vals = _eval_field_init(interp, dst_coords, fld.n_components, time)
            else:
                vals = _eval_field_init(spec, dst_coords, fld.n_components, time)
        elif default_src is not None:
            sc, sf = default_src
            src_key = _resolve_vtu_key(fname, sf)
            if src_key is not None:
                interp = interpolate_field_between_meshes(
                    sc, sf[src_key], dst_coords, k_neighbors=k_neighbors, validate=False
                )
                vals = _eval_field_init(interp, dst_coords, fld.n_components, time)

        if vals is not None:
            if transforms and fname in transforms:
                vals = np.asarray(transforms[fname](vals), dtype=np.float64)
            dof_manager.insert_field(u0, fname, vals)

    # Optional automatic Dirichlet enforcement & smooth boundary-layer blending
    # (prevents sharp step-shocks when warm-starting across different BC types, e.g. wall-law -> no-slip)
    if bcs:
        if bc_blend_radius < 0.0:
            raise ValueError(f"bc_blend_radius must be >= 0.0, got {bc_blend_radius}.")
        d_dofs, d_vals, _ = dof_manager.collect_dirichlet(bcs, time=time)
        if d_dofs.size > 0:
            if bc_blend_radius > 0.0:
                dof_to_val = {int(d): float(v) for d, v in zip(d_dofs, d_vals)}
                for fname, fld in dof_manager.fields.items():
                    if fld.location != "nodal":
                        continue
                    table = dof_manager.node_dofs[fname]
                    for comp in range(fld.n_components):
                        col = table[:, comp]
                        bc_node_ids = [
                            nid for nid, gd in enumerate(col) if gd >= 0 and int(gd) in dof_to_val
                        ]
                        if not bc_node_ids:
                            continue
                        bc_nodes = np.asarray(bc_node_ids, dtype=np.int64)
                        bc_vals = np.array([dof_to_val[int(col[nid])] for nid in bc_nodes], dtype=np.float64)
                        tree_bc = cKDTree(dst_coords[bc_nodes])
                        dists, nearest = tree_bc.query(dst_coords, k=1)
                        blend = 1.0 - np.exp(-dists / bc_blend_radius)
                        valid_mask = col >= 0
                        gd_valid = col[valid_mask]
                        u0[gd_valid] = (
                            blend[valid_mask] * u0[gd_valid]
                            + (1.0 - blend[valid_mask]) * bc_vals[nearest[valid_mask]]
                        )
            # Enforce exact Dirichlet values on boundary DOFs
            u0[d_dofs] = d_vals

    return u0
