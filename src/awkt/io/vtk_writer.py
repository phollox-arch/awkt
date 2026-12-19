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

"""VTK / VTU / PVD writer for ParaView visualization."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.io.gmsh_reader import AWKT_TO_MESHIO, MESHIO_TO_AWKT
from awkt.mesh.geometry import ElementBlock, Geometry


def write_vtu(
    filepath: Union[str, Path],
    geometry: Geometry,
    point_data: Optional[Dict[str, NDArray[np.float64]]] = None,
    cell_data: Optional[Dict[str, Sequence[NDArray[np.float64]]]] = None,
    include_physical_tags: bool = True,
    min_dim: Optional[int] = None,
) -> Path:
    """Write mesh and solution fields to a ``.vtu`` (or ``.vtk``) file via ``meshio``.

    Args:
        filepath: Output path ending in ``.vtu`` or ``.vtk``.
        geometry: Mesh ``Geometry`` instance.
        point_data: Dictionary mapping field name to nodal array of shape
            ``(n_nodes,)`` or ``(n_nodes, n_comp)``.
        cell_data: Optional dictionary mapping field name to per-block arrays.
        include_physical_tags: Whether to include ``physical_tag`` cell data.
        min_dim: Optional minimum element dimension to export (defaults to highest
            dimension in ``geometry`` when ``cell_data`` is omitted, or all blocks
            if mixed).

    Returns:
        Resolved ``Path`` of the written file.
    """
    try:
        import meshio
    except ImportError as exc:
        raise ImportError(
            "meshio is required to write VTK/VTU files. Install it with `pip install meshio`."
        ) from exc

    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    points = np.asarray(geometry.coords, dtype=np.float64)
    if points.shape[1] < 3:
        pad = np.zeros((points.shape[0], 3 - points.shape[1]), dtype=np.float64)
        points = np.hstack((points, pad))

    target_dim = min_dim if min_dim is not None else geometry.topological_dim
    selected_blocks = [b for b in geometry.blocks if b.ref_dim >= target_dim]
    if not selected_blocks:
        selected_blocks = list(geometry.blocks)

    cells = []
    phys_tags_per_block: List[NDArray[np.int64]] = []
    for blk in selected_blocks:
        mtype = AWKT_TO_MESHIO.get(blk.cell_type)
        if mtype is None:
            raise ValueError(f"Cannot export cell type '{blk.cell_type}' to VTK/meshio.")
        cells.append((mtype, blk.connectivity))
        phys_tags_per_block.append(blk.physical_tags)

    formatted_point_data: Dict[str, NDArray[np.float64]] = {}
    if point_data:
        for name, arr in point_data.items():
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim == 2 and a.shape[1] == 2:
                # Pad 2D vectors to 3D so ParaView Glyph/Warp filters work natively
                a = np.hstack((a, np.zeros((a.shape[0], 1), dtype=np.float64)))
            formatted_point_data[name] = a

    formatted_cell_data: Dict[str, List[NDArray[np.float64]]] = {}
    if include_physical_tags and selected_blocks:
        formatted_cell_data["physical_tag"] = phys_tags_per_block
    if cell_data:
        for name, vals in cell_data.items():
            if len(vals) != len(selected_blocks):
                raise ValueError(
                    f"cell_data['{name}'] has {len(vals)} block array(s), "
                    f"expected {len(selected_blocks)} matching exported element blocks."
                )
            formatted_cell_data[name] = [np.asarray(v) for v in vals]

    mesh = meshio.Mesh(
        points=points,
        cells=cells,
        point_data=formatted_point_data,
        cell_data=formatted_cell_data,
    )
    mesh.write(str(out_path))
    return out_path


def write_pvd(
    filepath: Union[str, Path],
    timesteps: Sequence[Tuple[float, Union[str, Path]]],
) -> Path:
    """Write a ParaView ``.pvd`` collection file referencing transient ``.vtu`` snapshots."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    pvd_dir = out_path.parent.resolve()
    for time_val, vtu_file in timesteps:
        rel = Path(os.path.relpath(Path(vtu_file).resolve(), pvd_dir)).as_posix()
        lines.append(f'    <DataSet timestep="{time_val:.12g}" group="" part="0" file="{rel}"/>')
    lines.extend(["  </Collection>", "</VTKFile>", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def read_pvd(filepath: Union[str, Path]) -> List[Tuple[float, Path]]:
    """Parse a ParaView ``.pvd`` collection file into ``[(time, vtu_path), ...]``."""
    pvd_path = Path(filepath)
    if not pvd_path.exists():
        raise FileNotFoundError(f"PVD file not found: {pvd_path}")
    tree = ET.parse(pvd_path)
    root = tree.getroot()
    base_dir = pvd_path.parent
    entries: List[Tuple[float, Path]] = []
    for ds in root.findall(".//DataSet"):
        t_str = ds.attrib.get("timestep")
        f_str = ds.attrib.get("file")
        if t_str is None or f_str is None:
            continue
        entries.append((float(t_str), (base_dir / f_str).resolve()))
    entries.sort(key=lambda item: item[0])
    return entries


def read_vtu_geometry(
    filepath: Union[str, Path],
    spatial_dim: Optional[int] = None,
) -> Tuple[Geometry, Dict[str, NDArray[np.float64]]]:
    """Read an existing ``.vtu``/``.vtk`` file into an AWKT ``Geometry`` and ``point_data`` dict."""
    try:
        import meshio
    except ImportError as exc:
        raise ImportError(
            "meshio is required to read VTK/VTU files. Install it with `pip install meshio`."
        ) from exc

    vtu_path = Path(filepath)
    if not vtu_path.exists():
        raise FileNotFoundError(f"VTU file not found: {vtu_path}")
    mesh = meshio.read(str(vtu_path))

    blocks: List[ElementBlock] = []
    phys_cell = mesh.cell_data.get("physical_tag")
    for blk_idx, cell_blk in enumerate(mesh.cells):
        awkt_type = MESHIO_TO_AWKT.get(cell_blk.type)
        if awkt_type is None:
            continue
        conn = np.asarray(cell_blk.data, dtype=np.int64)
        if phys_cell is not None and blk_idx < len(phys_cell):
            tags = np.asarray(phys_cell[blk_idx], dtype=np.int64).ravel()
        else:
            tags = np.ones(conn.shape[0], dtype=np.int64)
        blocks.append(ElementBlock(awkt_type, conn, tags))

    if not blocks:
        raise ValueError(f"No AWKT-supported element blocks found in '{vtu_path}'.")

    max_ref_dim = max(b.ref_dim for b in blocks)
    pts = np.asarray(mesh.points, dtype=np.float64)
    if spatial_dim is None:
        if max_ref_dim <= 2 and pts.shape[1] == 3 and np.allclose(pts[:, 2], 0.0, atol=1e-14):
            dim = max(max_ref_dim, 2)
        else:
            dim = pts.shape[1]
    else:
        dim = int(spatial_dim)

    coords = np.ascontiguousarray(pts[:, :dim], dtype=np.float64)
    geom = Geometry(coords=coords, blocks=blocks)
    pdata = {k: np.asarray(v, dtype=np.float64) for k, v in mesh.point_data.items()}
    return geom, pdata


def append_vtu_fields(
    vtu_path: Union[str, Path],
    point_data: Optional[Dict[str, NDArray[np.float64]]] = None,
    cell_data: Optional[Dict[str, Sequence[NDArray[np.float64]]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Append or overwrite fields on an existing ``.vtu``/``.vtk`` file without re-solving.

    Preserves all existing coordinates, cell blocks, and fields, merging in
    ``point_data`` and ``cell_data`` and writing back in-place (or to
    ``output_path`` when specified).
    """
    try:
        import meshio
    except ImportError as exc:
        raise ImportError(
            "meshio is required to update VTK/VTU files. Install it with `pip install meshio`."
        ) from exc

    src = Path(vtu_path)
    if not src.exists():
        raise FileNotFoundError(f"VTU file not found: {src}")
    mesh = meshio.read(str(src))
    n_pts = mesh.points.shape[0]

    merged_point_data: Dict[str, NDArray[np.float64]] = dict(mesh.point_data)
    if point_data:
        for name, arr in point_data.items():
            a = np.asarray(arr, dtype=np.float64)
            if a.shape[0] != n_pts:
                raise ValueError(
                    f"point_data['{name}'] has {a.shape[0]} rows, expected {n_pts} matching '{src}'."
                )
            if a.ndim == 2 and a.shape[1] == 2:
                a = np.hstack((a, np.zeros((a.shape[0], 1), dtype=np.float64)))
            merged_point_data[name] = a

    merged_cell_data: Dict[str, List[NDArray[np.float64]]] = {
        k: list(v) for k, v in mesh.cell_data.items()
    }
    if cell_data:
        for name, vals in cell_data.items():
            if len(vals) != len(mesh.cells):
                raise ValueError(
                    f"cell_data['{name}'] has {len(vals)} block(s), expected {len(mesh.cells)}."
                )
            merged_cell_data[name] = [np.asarray(v) for v in vals]

    dst = Path(output_path) if output_path is not None else src
    dst.parent.mkdir(parents=True, exist_ok=True)
    updated = meshio.Mesh(
        points=mesh.points,
        cells=mesh.cells,
        point_data=merged_point_data,
        cell_data=merged_cell_data,
    )
    updated.write(str(dst))
    return dst
