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
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.io.gmsh_reader import AWKT_TO_MESHIO
from awkt.mesh.geometry import Geometry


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
