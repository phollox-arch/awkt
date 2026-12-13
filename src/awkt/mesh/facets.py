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

"""Mesh facet (edge/face) extraction and kinematics for interior and boundary flux assembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import Geometry, TagIdentifier
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element


# Local facet node indices (matching reference_elements.py ordering, corners first) per cell type
_CELL_FACETS: Dict[str, Tuple[str, Tuple[Tuple[int, ...], ...]]] = {
    "line2": ("point", ((0,), (1,))),
    "line3": ("point", ((0,), (1,))),
    "tri3": ("line2", ((0, 1), (1, 2), (2, 0))),
    "tri6": ("line3", ((0, 1, 3), (1, 2, 4), (2, 0, 5))),
    "quad4": ("line2", ((0, 1), (1, 2), (2, 3), (3, 0))),
    "quad8": ("line3", ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))),
    "quad9": ("line3", ((0, 1, 4), (1, 2, 5), (2, 3, 6), (3, 0, 7))),
    "tet4": ("tri3", ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))),
    "tet10": (
        "tri6",
        (
            (0, 2, 1, 6, 5, 4),
            (0, 1, 3, 4, 8, 7),
            (1, 2, 3, 5, 9, 8),
            (2, 0, 3, 6, 7, 9),
        ),
    ),
    "hex8": (
        "quad4",
        (
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ),
    ),
    "hex20": (
        "quad8",
        (
            (0, 3, 2, 1, 11, 10, 9, 8),
            (4, 5, 6, 7, 12, 13, 14, 15),
            (0, 1, 5, 4, 8, 17, 12, 16),
            (1, 2, 6, 5, 9, 18, 13, 17),
            (2, 3, 7, 6, 10, 19, 14, 18),
            (3, 0, 4, 7, 11, 16, 15, 19),
        ),
    ),
    "hex27": (
        "quad9",
        (
            (0, 3, 2, 1, 11, 10, 9, 8, 24),
            (4, 5, 6, 7, 12, 13, 14, 15, 25),
            (0, 1, 5, 4, 8, 17, 12, 16, 22),
            (1, 2, 6, 5, 9, 18, 13, 17, 21),
            (2, 3, 7, 6, 10, 19, 14, 18, 23),
            (3, 0, 4, 7, 11, 16, 15, 19, 20),
        ),
    ),
}

_BOUNDARY_CORNER_COUNT: Dict[str, int] = {
    "point": 1,
    "line2": 2,
    "line3": 2,
    "tri3": 3,
    "tri6": 3,
    "quad4": 4,
    "quad8": 4,
    "quad9": 4,
}


@dataclass
class FacetBatchData:
    """Extracted facet connectivity, traces, quadrature weights, and normals."""

    is_interior: bool
    blk_L: int
    elem_ids_L: NDArray[np.int64]
    tag_L: int
    blk_R: Optional[int]
    elem_ids_R: Optional[NDArray[np.int64]]
    tag_R: Optional[int]
    N_L: NDArray[np.float64]
    N_R: Optional[NDArray[np.float64]]
    jxw: NDArray[np.float64]
    qp_coords: NDArray[np.float64]
    normals: NDArray[np.float64]


def get_cell_facets(cell_type: str) -> Tuple[str, Tuple[Tuple[int, ...], ...]]:
    """Return ``(facet_cell_type, local_corner_tuples)`` for a volume cell type."""
    key = cell_type.lower()
    if key not in _CELL_FACETS:
        raise ValueError(f"Facet extraction not supported for cell_type '{cell_type}'.")
    return _CELL_FACETS[key]


def _compute_facet_geometry(
    coords: NDArray[np.float64],
    facet_nodes: NDArray[np.int64],
    elem_centroids: NDArray[np.float64],
    facet_cell_type: str,
    quad_order: int,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute facet ``(N_f, jxw, qp_coords, normals)`` oriented outward from ``elem_centroids``."""
    n_facets = facet_nodes.shape[0]
    dim = coords.shape[1]

    if facet_cell_type == "point":
        N_f = np.ones((1, 1), dtype=np.float64)
        qp_coords = coords[facet_nodes[:, 0]][:, None, :]  # (F, 1, 1)
        jxw = np.ones((n_facets, 1), dtype=np.float64)
        diff = qp_coords[:, 0, 0] - elem_centroids[:, 0]
        normals = np.where(diff >= 0.0, 1.0, -1.0)[:, None, None]
        return N_f, jxw, qp_coords, normals

    ref_f = get_reference_element(facet_cell_type)
    quad = get_quadrature(facet_cell_type, min_order=max(quad_order, ref_f.default_quadrature_order))
    N_f = np.ascontiguousarray(ref_f.shape_functions(quad.points), dtype=np.float64)  # (Q, Nf)
    dN_f = np.ascontiguousarray(ref_f.shape_gradients(quad.points), dtype=np.float64)  # (Q, Nf, ref_dim_f)
    w_f = quad.weights

    X_f = coords[facet_nodes]  # (F, Nf, dim)
    qp_coords = np.einsum("qa,fad->fqd", N_f, X_f)
    J = np.einsum("qak,fad->fqdk", dN_f, X_f)  # (F, Q, dim, ref_dim_f)

    if ref_f.ref_dim == 1 and dim == 2:
        t = J[:, :, :, 0]
        norm = np.linalg.norm(t, axis=-1)
        jxw = norm * w_f[None, :]
        normals = np.zeros((n_facets, len(w_f), 2), dtype=np.float64)
        safe = norm > 0.0
        normals[safe, 0] = t[safe, 1] / norm[safe]
        normals[safe, 1] = -t[safe, 0] / norm[safe]
    elif ref_f.ref_dim == 2 and dim == 3:
        t0 = J[:, :, :, 0]
        t1 = J[:, :, :, 1]
        cross = np.cross(t0, t1)
        norm = np.linalg.norm(cross, axis=-1)
        jxw = norm * w_f[None, :]
        normals = np.zeros((n_facets, len(w_f), 3), dtype=np.float64)
        safe = norm > 0.0
        normals[safe] = cross[safe] / norm[safe][..., None]
    else:
        raise ValueError(
            f"Unsupported facet geometry: facet_ref_dim={ref_f.ref_dim}, spatial_dim={dim}."
        )

    # Orient normals strictly outward from L element centroids
    face_centers = X_f.mean(axis=1)  # (F, dim)
    outward_vec = face_centers - elem_centroids  # (F, dim)
    dots = np.einsum("fqd,fd->fq", normals, outward_vec)
    flip = dots < 0.0
    normals[flip] *= -1.0

    return N_f, jxw, qp_coords, normals


def extract_interior_facets(
    geometry: Geometry,
    domains: Sequence[TagIdentifier],
    quadrature_order: Optional[int] = None,
) -> List[FacetBatchData]:
    """Extract interior facets shared by two volume elements within ``domains``."""
    topo_dim = geometry.topological_dim
    matches = geometry.get_element_indices(domains, ref_dim=topo_dim)
    if not matches:
        raise ValueError(f"No volume elements found for domains {domains} (ref_dim={topo_dim}).")

    # Map sorted corner vertex tuple -> list of (blk_idx, elem_id, local_facet_idx, tag_id, corner_nodes)
    facet_map: Dict[Tuple[int, ...], List[Tuple[int, int, int, int, Tuple[int, ...]]]] = {}
    for blk_idx, elem_ids in matches:
        blk = geometry.blocks[blk_idx]
        ftype, local_facets = get_cell_facets(blk.cell_type)
        n_corners = _BOUNDARY_CORNER_COUNT[ftype]
        for e in elem_ids:
            e_int = int(e)
            tag_id = int(blk.physical_tags[e_int])
            conn_e = blk.connectivity[e_int]
            for lf_idx, lc in enumerate(local_facets):
                cnodes = tuple(int(conn_e[c]) for c in lc)
                key = tuple(sorted(cnodes[:n_corners]))
                facet_map.setdefault(key, []).append((blk_idx, e_int, lf_idx, tag_id, cnodes))

    # Group interior pairs by (blk_L, tag_L, blk_R, tag_R)
    grouped: Dict[Tuple[int, int, int, int], List[Tuple[int, int, Tuple[int, ...], int, int, Tuple[int, ...]]]] = {}
    for entries in facet_map.values():
        if len(entries) < 2:
            continue
        if len(entries) > 2:
            raise ValueError("Non-manifold mesh: more than two volume elements share a facet.")
        bL, eL, lfL, tL, cL = entries[0]
        bR, eR, lfR, tR, cR = entries[1]
        grouped.setdefault((bL, tL, bR, tR), []).append((eL, lfL, cL, eR, lfR, cR))

    batches: List[FacetBatchData] = []
    for (bL, tL, bR, tR), records in grouped.items():
        blk_L = geometry.blocks[bL]
        blk_R = geometry.blocks[bR]
        ref_L = get_reference_element(blk_L.cell_type)
        ref_R = get_reference_element(blk_R.cell_type)
        ref_nodes_L = ref_L.reference_nodes()
        ref_nodes_R = ref_R.reference_nodes()
        facet_cell_type, local_facets_L = get_cell_facets(blk_L.cell_type)
        _ftype_R, local_facets_R = get_cell_facets(blk_R.cell_type)

        q_order = (
            quadrature_order
            if quadrature_order is not None
            else max(ref_L.default_quadrature_order, ref_R.default_quadrature_order)
        )

        eL_arr = np.array([r[0] for r in records], dtype=np.int64)
        eR_arr = np.array([r[3] for r in records], dtype=np.int64)
        facet_nodes = np.array([r[2] for r in records], dtype=np.int64)
        centroids_L = geometry.coords[blk_L.connectivity[eL_arr]].mean(axis=1)

        N_f, jxw, qp_coords, normals = _compute_facet_geometry(
            geometry.coords, facet_nodes, centroids_L, facet_cell_type, q_order
        )
        n_qp = N_f.shape[0]
        n_facets = len(records)

        N_L = np.empty((n_facets, n_qp, ref_L.n_nodes), dtype=np.float64)
        N_R = np.empty((n_facets, n_qp, ref_R.n_nodes), dtype=np.float64)

        # Cache (lf_L,) -> N_L and (lf_R, perm) -> N_R to avoid redundant basis evaluations
        cache_L: Dict[int, NDArray[np.float64]] = {}
        cache_R: Dict[Tuple[int, Tuple[int, ...]], NDArray[np.float64]] = {}

        for idx, (_eL, lfL, cL, _eR, lfR, cR) in enumerate(records):
            if lfL not in cache_L:
                lc_L = local_facets_L[lfL]
                xi_L = N_f @ ref_nodes_L[list(lc_L), :]
                cache_L[lfL] = ref_L.shape_functions(xi_L)
            N_L[idx] = cache_L[lfL]

            perm = tuple(cR.index(nid) for nid in cL)
            key_R = (lfR, perm)
            if key_R not in cache_R:
                lc_R = local_facets_R[lfR]
                reordered_R = [lc_R[p] for p in perm]
                xi_R = N_f @ ref_nodes_R[reordered_R, :]
                cache_R[key_R] = ref_R.shape_functions(xi_R)
            N_R[idx] = cache_R[key_R]

        batches.append(
            FacetBatchData(
                is_interior=True,
                blk_L=bL,
                elem_ids_L=eL_arr,
                tag_L=tL,
                blk_R=bR,
                elem_ids_R=eR_arr,
                tag_R=tR,
                N_L=np.ascontiguousarray(N_L, dtype=np.float64),
                N_R=np.ascontiguousarray(N_R, dtype=np.float64),
                jxw=np.ascontiguousarray(jxw, dtype=np.float64),
                qp_coords=np.ascontiguousarray(qp_coords, dtype=np.float64),
                normals=np.ascontiguousarray(normals, dtype=np.float64),
            )
        )

    return batches


_VolumeFacetLookup = Dict[Tuple[int, ...], List[Tuple[int, int, int, int, Tuple[int, ...]]]]


def _build_volume_facet_lookup(
    geometry: Geometry,
    volume_domains: Optional[Sequence[TagIdentifier]] = None,
) -> _VolumeFacetLookup:
    """Build sorted-corner lookup mapping volume facets to ``(blk_idx, elem_id, lf_idx, tag_id, cnodes)``."""
    topo_dim = geometry.topological_dim
    if volume_domains is None:
        vol_matches = [
            (blk_idx, np.arange(blk.n_elements, dtype=np.int64))
            for blk_idx, blk in geometry.get_blocks_by_dim(topo_dim)
        ]
    else:
        vol_matches = geometry.get_element_indices(volume_domains, ref_dim=topo_dim)
    lookup: _VolumeFacetLookup = {}
    for blk_idx, elem_ids in vol_matches:
        blk = geometry.blocks[blk_idx]
        ftype, local_facets = get_cell_facets(blk.cell_type)
        n_corners = _BOUNDARY_CORNER_COUNT[ftype]
        for e in elem_ids:
            e_int = int(e)
            tag_id = int(blk.physical_tags[e_int])
            conn_e = blk.connectivity[e_int]
            for lf_idx, lc in enumerate(local_facets):
                cnodes = tuple(int(conn_e[c]) for c in lc)
                key = tuple(sorted(cnodes[:n_corners]))
                lookup.setdefault(key, []).append((blk_idx, e_int, lf_idx, tag_id, cnodes))
    return lookup


def orient_boundary_normals_outward(
    geometry: Geometry,
    cell_type: str,
    conn: NDArray[np.int64],
    normals: NDArray[np.float64],
    vol_facet_lookup: Optional[_VolumeFacetLookup] = None,
) -> NDArray[np.float64]:
    """Orient boundary quadrature unit normals outward from their adjacent volume elements.

    Handles 1D endpoint ``'point'`` boundaries (setting ``+1``/``-1`` along x), 2D curve
    boundaries (``'line2'``, ``'line3'``), and 3D surface boundaries (``'tri3'``, ``'tri6'``,
    ``'quad4'``, ``'quad8'``, ``'quad9'``). Elements without a unique adjacent volume cell
    (for example, internal baffles or standalone surface meshes) are left unchanged.
    """
    n_corners = _BOUNDARY_CORNER_COUNT.get(cell_type.lower())
    if n_corners is None or conn.shape[0] == 0:
        return normals

    lookup = vol_facet_lookup if vol_facet_lookup is not None else _build_volume_facet_lookup(geometry)
    if not lookup:
        return normals

    out = normals.copy()
    matched_b: List[int] = []
    elem_centroids: List[NDArray[np.float64]] = []
    for e in range(conn.shape[0]):
        key = tuple(sorted(int(n) for n in conn[e, :n_corners]))
        candidates = lookup.get(key)
        if candidates is not None and len(candidates) == 1:
            v_blk_idx, v_e, _lf, _tag, _cn = candidates[0]
            matched_b.append(e)
            elem_centroids.append(geometry.coords[geometry.blocks[v_blk_idx].connectivity[v_e]].mean(axis=0))

    if not matched_b:
        return out

    b_idx = np.asarray(matched_b, dtype=np.int64)
    cent_arr = np.asarray(elem_centroids, dtype=np.float64)
    face_centers = geometry.coords[conn[b_idx, :n_corners]].mean(axis=1)
    outward_vec = face_centers - cent_arr  # (M, spatial_dim)

    if cell_type.lower() == "point" and geometry.spatial_dim == 1:
        signs = np.where(outward_vec[:, 0] >= 0.0, 1.0, -1.0)
        out[b_idx, :, 0] = signs[:, None]
        return out

    dots = np.einsum("eqd,ed->eq", out[b_idx], outward_vec)
    flip = dots < 0.0
    if np.any(flip):
        sub = out[b_idx]
        sub[flip] *= -1.0
        out[b_idx] = sub
    return out


def extract_boundary_facets(
    geometry: Geometry,
    boundary_domains: Sequence[TagIdentifier],
    volume_domains: Optional[Sequence[TagIdentifier]] = None,
    quadrature_order: Optional[int] = None,
) -> List[FacetBatchData]:
    """Extract exterior boundary facets paired with their adjacent volume element ``L``."""
    topo_dim = geometry.topological_dim
    bdim = max(0, topo_dim - 1)

    vol_facet_lookup = _build_volume_facet_lookup(geometry, volume_domains=volume_domains)
    if not vol_facet_lookup:
        raise ValueError(f"No volume elements found for boundary facet extraction (volume_domains={volume_domains}).")

    bnd_matches = geometry.get_element_indices(boundary_domains, ref_dim=bdim)
    if not bnd_matches:
        raise ValueError(
            f"Boundary facet WeakForm found no boundary elements for domains {boundary_domains} "
            f"(expected ref_dim={bdim})."
        )

    # Group boundary facets by (blk_L, tag_L)
    grouped: Dict[Tuple[int, int], List[Tuple[int, int, Tuple[int, ...]]]] = {}
    for b_blk_idx, b_elem_ids in bnd_matches:
        b_blk = geometry.blocks[b_blk_idx]
        n_corners = _BOUNDARY_CORNER_COUNT.get(b_blk.cell_type.lower())
        if n_corners is None:
            raise ValueError(f"Unsupported boundary cell_type '{b_blk.cell_type}' for facet matching.")
        for be in b_elem_ids:
            b_corners = tuple(int(n) for n in b_blk.connectivity[int(be), :n_corners])
            key = tuple(sorted(b_corners))
            candidates = vol_facet_lookup.get(key)
            if not candidates:
                continue
            if len(candidates) != 1:
                raise ValueError(
                    f"Boundary facet {b_corners} matched {len(candidates)} volume elements (expected 1)."
                )
            v_blk_idx, v_e, lf_idx, v_tag, v_cnodes = candidates[0]
            grouped.setdefault((v_blk_idx, v_tag), []).append((v_e, lf_idx, v_cnodes))

    batches: List[FacetBatchData] = []
    for (bL, tL), records in grouped.items():
        blk_L = geometry.blocks[bL]
        ref_L = get_reference_element(blk_L.cell_type)
        ref_nodes_L = ref_L.reference_nodes()
        facet_cell_type, local_facets_L = get_cell_facets(blk_L.cell_type)
        q_order = quadrature_order if quadrature_order is not None else ref_L.default_quadrature_order

        eL_arr = np.array([r[0] for r in records], dtype=np.int64)
        facet_nodes = np.array([r[2] for r in records], dtype=np.int64)
        centroids_L = geometry.coords[blk_L.connectivity[eL_arr]].mean(axis=1)

        N_f, jxw, qp_coords, normals = _compute_facet_geometry(
            geometry.coords, facet_nodes, centroids_L, facet_cell_type, q_order
        )
        n_qp = N_f.shape[0]
        n_facets = len(records)

        N_L = np.empty((n_facets, n_qp, ref_L.n_nodes), dtype=np.float64)
        cache_L: Dict[int, NDArray[np.float64]] = {}
        for idx, (_eL, lfL, _cL) in enumerate(records):
            if lfL not in cache_L:
                lc_L = local_facets_L[lfL]
                xi_L = N_f @ ref_nodes_L[list(lc_L), :]
                cache_L[lfL] = ref_L.shape_functions(xi_L)
            N_L[idx] = cache_L[lfL]

        batches.append(
            FacetBatchData(
                is_interior=False,
                blk_L=bL,
                elem_ids_L=eL_arr,
                tag_L=tL,
                blk_R=None,
                elem_ids_R=None,
                tag_R=None,
                N_L=np.ascontiguousarray(N_L, dtype=np.float64),
                N_R=None,
                jxw=np.ascontiguousarray(jxw, dtype=np.float64),
                qp_coords=np.ascontiguousarray(qp_coords, dtype=np.float64),
                normals=np.ascontiguousarray(normals, dtype=np.float64),
            )
        )

    return batches
