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

"""Example: 2D steel cantilever plate stress analysis with Cauchy & von Mises stress recovery."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    LinearElasticityForm,
    LinearStaticSolver,
    MaterialDB,
    NeumannFluxForm,
    compute_stress_strain,
    write_vtu,
)


def _build_rect_quad9(length: float = 1.0, height: float = 0.2, nx: int = 20, ny: int = 4) -> Geometry:
    """Build a structured ``quad9`` rectangle ``[0, length] x [0, height]``."""
    mx, my = 2 * nx, 2 * ny
    xs = np.linspace(0.0, length, mx + 1)
    ys = np.linspace(0.0, height, my + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Return node index for quadratic grid ``(i, j)``."""
        return i * (my + 1) + j

    elems = []
    for ex in range(nx):
        for ey in range(ny):
            ix, iy = 2 * ex, 2 * ey
            elems.append([
                nid(ix, iy), nid(ix + 2, iy), nid(ix + 2, iy + 2), nid(ix, iy + 2),
                nid(ix + 1, iy), nid(ix + 2, iy + 1), nid(ix + 1, iy + 2), nid(ix, iy + 1),
                nid(ix + 1, iy + 1),
            ])
    lines, ltags = [], []
    for ey in range(ny):
        iy = 2 * ey
        lines.append([nid(0, iy), nid(0, iy + 2), nid(0, iy + 1)])
        ltags.append(10)
        lines.append([nid(mx, iy), nid(mx, iy + 2), nid(mx, iy + 1)])
        ltags.append(11)
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad9", np.array(elems, dtype=np.int64), np.ones(len(elems), dtype=np.int64)),
            ElementBlock("line3", np.array(lines, dtype=np.int64), np.array(ltags, dtype=np.int64)),
        ],
        physical_names={"steel_plate": (1, 2), "clamped": (10, 1), "tip": (11, 1)},
    )


def main() -> None:
    """Solve plane-stress bending of a steel plate and export displacement, strain, and von Mises stress."""
    geom = _build_rect_quad9(length=1.0, height=0.2, nx=20, ny=6)
    mdb = MaterialDB.with_defaults(["steel"])
    elast = LinearElasticityForm("u", domains=("steel_plate",), plane_stress=True)
    mdb.assign("steel_plate", elast, "steel")
    tip_load = NeumannFluxForm("u", domains=("tip",), flux=[0.0, -2.0e6], n_components=2)

    dm = DOFManager(geom, [Field("u", n_components=2)])
    asm = Assembler(geom, dm, mdb, [elast, tip_load])
    sol = LinearStaticSolver(asm).solve(bcs=[DirichletBC("u", boundaries=("clamped",), value=[0.0, 0.0])])

    u_nodal = dm.extract_field(sol, "u")
    stress_fields = compute_stress_strain(geom, dm, sol, mdb, field_name="u", plane_stress=True)
    print(f"Max tip deflection |u_y|: {np.abs(u_nodal[:, 1]).max() * 1e3:.3f} mm")
    print(f"Max von Mises stress:     {stress_fields['von_mises'].max() / 1e6:.2f} MPa")

    out_file = Path("examples/results/bracket_stress_analysis/bracket_stress_analysis.vtu")
    write_vtu(out_file, geom, point_data={"displacement": u_nodal, **stress_fields})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
