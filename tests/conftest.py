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

"""Programmatic mesh fixtures for AWKT tests."""

from __future__ import annotations

import numpy as np

from awkt.mesh.geometry import ElementBlock, Geometry


def make_unit_square_mesh(
    nx: int = 4,
    ny: int = 4,
    cell_type: str = "quad4",
    split_x: bool = False,
) -> Geometry:
    """Build a [0, 1]^2 mesh with boundary physical groups 'left', 'right', 'bottom', 'top'."""
    if cell_type in ("tri3", "quad4"):
        xs = np.linspace(0.0, 1.0, nx + 1)
        ys = np.linspace(0.0, 1.0, ny + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        coords = np.column_stack((gx.ravel(), gy.ravel()))

        def nid(i: int, j: int) -> int:
            """Return global node ID for structured grid node (i, j)."""
            return i * (ny + 1) + j

        elems = []
        tags = []
        for i in range(nx):
            for j in range(ny):
                tag = 1 if (not split_x or i < nx // 2) else 2
                n00, n10, n11, n01 = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
                if cell_type == "quad4":
                    elems.append([n00, n10, n11, n01])
                    tags.append(tag)
                else:
                    elems.append([n00, n10, n11])
                    tags.append(tag)
                    elems.append([n00, n11, n01])
                    tags.append(tag)

        lines = []
        btags = []
        for j in range(ny):
            lines.append([nid(0, j), nid(0, j + 1)])
            btags.append(10)
            lines.append([nid(nx, j), nid(nx, j + 1)])
            btags.append(11)
        for i in range(nx):
            lines.append([nid(i, 0), nid(i + 1, 0)])
            btags.append(12)
            lines.append([nid(i, ny), nid(i + 1, ny)])
            btags.append(13)
        b_type = "line2"

    elif cell_type in ("tri6", "quad9"):
        # Use 2*nx by 2*ny grid of nodes for quadratic elements
        mx, my = 2 * nx, 2 * ny
        xs = np.linspace(0.0, 1.0, mx + 1)
        ys = np.linspace(0.0, 1.0, my + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        coords = np.column_stack((gx.ravel(), gy.ravel()))

        def nid(i: int, j: int) -> int:
            """Return global node ID for quadratic structured grid node (i, j)."""
            return i * (my + 1) + j

        elems = []
        tags = []
        for ex in range(nx):
            for ey in range(ny):
                ix, iy = 2 * ex, 2 * ey
                tag = 1 if (not split_x or ex < nx // 2) else 2
                n00 = nid(ix, iy)
                n10 = nid(ix + 2, iy)
                n11 = nid(ix + 2, iy + 2)
                n01 = nid(ix, iy + 2)
                m_bot = nid(ix + 1, iy)
                m_right = nid(ix + 2, iy + 1)
                m_top = nid(ix + 1, iy + 2)
                m_left = nid(ix, iy + 1)
                m_mid = nid(ix + 1, iy + 1)
                if cell_type == "quad9":
                    elems.append([n00, n10, n11, n01, m_bot, m_right, m_top, m_left, m_mid])
                    tags.append(tag)
                else:
                    elems.append([n00, n10, n11, m_bot, m_right, m_mid])
                    tags.append(tag)
                    elems.append([n00, n11, n01, m_mid, m_top, m_left])
                    tags.append(tag)

        lines = []
        btags = []
        for ey in range(ny):
            iy = 2 * ey
            lines.append([nid(0, iy), nid(0, iy + 2), nid(0, iy + 1)])
            btags.append(10)
            lines.append([nid(mx, iy), nid(mx, iy + 2), nid(mx, iy + 1)])
            btags.append(11)
        for ex in range(nx):
            ix = 2 * ex
            lines.append([nid(ix, 0), nid(ix + 2, 0), nid(ix + 1, 0)])
            btags.append(12)
            lines.append([nid(ix, my), nid(ix + 2, my), nid(ix + 1, my)])
            btags.append(13)
        b_type = "line3"
    else:
        raise ValueError(f"Unsupported test square cell_type '{cell_type}'.")

    phys = {"left": (10, 1), "right": (11, 1), "bottom": (12, 1), "top": (13, 1)}
    if split_x:
        phys["left_dom"] = (1, 2)
        phys["right_dom"] = (2, 2)
    else:
        phys["domain"] = (1, 2)

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock(cell_type, np.array(elems, dtype=np.int64), np.array(tags, dtype=np.int64)),
            ElementBlock(b_type, np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names=phys,
    )


def make_unit_cube_mesh(nx: int = 2, ny: int = 2, nz: int = 2, cell_type: str = "hex8") -> Geometry:
    """Build a [0, 1]^3 mesh with face physical groups x0, x1, y0, y1, z0, z1."""
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    def nid(i: int, j: int, k: int) -> int:
        """Return global node ID for structured 3D grid node (i, j, k)."""
        return (i * (ny + 1) + j) * (nz + 1) + k

    elems = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]
                if cell_type == "hex8":
                    elems.append(v)
                elif cell_type == "tet4":
                    # Standard 6-tet Kuhn decomposition of a cube (positive volumes)
                    tets = [
                        [v[0], v[1], v[3], v[4]],
                        [v[1], v[2], v[3], v[6]],
                        [v[1], v[3], v[4], v[6]],
                        [v[1], v[4], v[5], v[6]],
                        [v[3], v[4], v[6], v[7]],
                    ]
                    # 5-tet decomposition has positive dets with alternating parity? Wait: check 6-tet:
                    # Standard 6-tet: (0,1,2,6), (0,2,3,6), (0,3,7,6), (0,7,4,6), (0,4,5,6), (0,5,1,6)
                    tets = [
                        [v[0], v[1], v[2], v[6]],
                        [v[0], v[2], v[3], v[6]],
                        [v[0], v[3], v[7], v[6]],
                        [v[0], v[7], v[4], v[6]],
                        [v[0], v[4], v[5], v[6]],
                        [v[0], v[5], v[1], v[6]],
                    ]
                    elems.extend(tets)
                else:
                    raise ValueError(f"Unsupported test cube cell_type '{cell_type}'.")

    faces = []
    ftags = []
    # x = 0 (10), x = 1 (11)
    for j in range(ny):
        for k in range(nz):
            faces.append([nid(0, j, k), nid(0, j + 1, k), nid(0, j + 1, k + 1), nid(0, j, k + 1)])
            ftags.append(10)
            faces.append([nid(nx, j, k), nid(nx, j + 1, k), nid(nx, j + 1, k + 1), nid(nx, j, k + 1)])
            ftags.append(11)
    # y = 0 (12), y = 1 (13)
    for i in range(nx):
        for k in range(nz):
            faces.append([nid(i, 0, k), nid(i + 1, 0, k), nid(i + 1, 0, k + 1), nid(i, 0, k + 1)])
            ftags.append(12)
            faces.append([nid(i, ny, k), nid(i + 1, ny, k), nid(i + 1, ny, k + 1), nid(i, ny, k + 1)])
            ftags.append(13)
    # z = 0 (14), z = 1 (15)
    for i in range(nx):
        for j in range(ny):
            faces.append([nid(i, j, 0), nid(i + 1, j, 0), nid(i + 1, j + 1, 0), nid(i, j + 1, 0)])
            ftags.append(14)
            faces.append([nid(i, j, nz), nid(i + 1, j, nz), nid(i + 1, j + 1, nz), nid(i, j + 1, nz)])
            ftags.append(15)

    if cell_type == "tet4":
        tri_faces = []
        tri_tags = []
        for f, t in zip(faces, ftags):
            tri_faces.append([f[0], f[1], f[2]])
            tri_tags.append(t)
            tri_faces.append([f[0], f[2], f[3]])
            tri_tags.append(t)
        b_block = ElementBlock("tri3", np.array(tri_faces, dtype=np.int64), np.array(tri_tags, dtype=np.int64))
    else:
        b_block = ElementBlock("quad4", np.array(faces, dtype=np.int64), np.array(ftags, dtype=np.int64))

    tags = np.ones(len(elems), dtype=np.int64)
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock(cell_type, np.array(elems, dtype=np.int64), tags),
            b_block,
        ],
        physical_names={
            "domain": (1, 3),
            "x0": (10, 2),
            "x1": (11, 2),
            "y0": (12, 2),
            "y1": (13, 2),
            "z0": (14, 2),
            "z1": (15, 2),
        },
    )
