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

"""Gmsh mesh reader using meshio, preserving physical domain and boundary tags."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from awkt.mesh.geometry import ElementBlock, Geometry

MESHIO_TO_AWKT: Dict[str, str] = {
    "vertex": "point",
    "line": "line2",
    "line3": "line3",
    "triangle": "tri3",
    "triangle6": "tri6",
    "quad": "quad4",
    "quad8": "quad8",
    "quad9": "quad9",
    "tetra": "tet4",
    "tetra10": "tet10",
    "hexahedron": "hex8",
    "hexahedron20": "hex20",
    "hexahedron27": "hex27",
}

AWKT_TO_MESHIO: Dict[str, str] = {v: k for k, v in MESHIO_TO_AWKT.items()}


def read_gmsh(
    filepath: Union[str, Path],
    spatial_dim: Optional[int] = None,
) -> Geometry:
    """Read a Gmsh ``.msh`` file into a ``Geometry`` object.

    Args:
        filepath: Path to the ``.msh`` file (v2 or v4 supported by ``meshio``).
        spatial_dim: Optional explicit spatial dimension (2 or 3). If ``None``,
            automatically drops a zero z-coordinate when all elements have dim <= 2.

    Returns:
        Populated ``Geometry`` with physical tags and group names.
    """
    try:
        import meshio
    except ImportError as exc:
        raise ImportError(
            "meshio is required to read Gmsh files. Install it with `pip install meshio`."
        ) from exc

    mesh = meshio.read(str(filepath))
    phys_data_list = mesh.cell_data.get("gmsh:physical", None)

    blocks: List[ElementBlock] = []
    for idx, cell_block in enumerate(mesh.cells):
        ctype_raw = cell_block.type
        if ctype_raw not in MESHIO_TO_AWKT:
            raise ValueError(f"Unsupported Gmsh/meshio cell type '{ctype_raw}'.")
        awkt_type = MESHIO_TO_AWKT[ctype_raw]
        conn = np.asarray(cell_block.data, dtype=np.int64)
        if phys_data_list is not None and idx < len(phys_data_list):
            tags = np.asarray(phys_data_list[idx], dtype=np.int64)
        else:
            tags = np.zeros(conn.shape[0], dtype=np.int64)
        # Skip untagged Gmsh geometry corner vertices (tag 0), but preserve physical 0D point groups
        if ctype_raw == "vertex" and not np.any(tags != 0):
            continue
        blocks.append(ElementBlock(cell_type=awkt_type, connectivity=conn, physical_tags=tags))

    physical_names: Dict[str, Tuple[int, int]] = {}
    if getattr(mesh, "field_data", None):
        for name, vals in mesh.field_data.items():
            if len(vals) >= 2:
                physical_names[str(name)] = (int(vals[0]), int(vals[1]))

    coords = np.asarray(mesh.points, dtype=np.float64)
    if spatial_dim is not None:
        coords = coords[:, :spatial_dim]
    else:
        max_topo = max((b.ref_dim for b in blocks), default=coords.shape[1])
        if max_topo <= 2 and coords.shape[1] == 3 and np.allclose(coords[:, 2], 0.0):
            coords = coords[:, :2]

    return Geometry(coords=coords, blocks=blocks, physical_names=physical_names)
