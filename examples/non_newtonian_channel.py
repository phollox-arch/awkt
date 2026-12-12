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

"""Example: Low-Re non-Newtonian channel flow (Carreau-Yasuda & Bingham yield-stress fluids)."""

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
    MaterialDB,
    NewtonRaphsonSolver,
    NonNewtonianNavierStokesForm,
    write_vtu,
)


def _build_channel_mesh(length: float = 2.0, height: float = 0.2, nx: int = 24, ny: int = 12) -> Geometry:
    """Build structured ``quad4`` 2D channel mesh."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Return node index ``(i, j)``."""
        return i * (ny + 1) + j

    elems = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for i in range(nx) for j in range(ny)]
    lines, ltags = [], []
    for j in range(ny):
        lines.extend([[nid(0, j), nid(0, j + 1)], [nid(nx, j), nid(nx, j + 1)]])
        ltags.extend([10, 11])
    for i in range(nx):
        lines.extend([[nid(i, 0), nid(i + 1, 0)], [nid(i, ny), nid(i + 1, ny)]])
        ltags.extend([12, 13])
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(elems, dtype=np.int64), np.ones(len(elems), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(ltags, dtype=np.int64)),
        ],
        physical_names={"fluid": (1, 2), "inlet": (10, 1), "outlet": (11, 1), "bottom": (12, 1), "top": (13, 1)},
    )


def main() -> None:
    """Solve laminar Bingham-Papanastasiou yield-stress channel flow and export plug profile."""
    height = 0.2
    geom = _build_channel_mesh(length=2.0, height=height, nx=30, ny=16)
    mdb = MaterialDB()
    mdb.define_material("slurry", rho=1.0)

    wf = NonNewtonianNavierStokesForm(
        "v",
        "p",
        domains=("fluid",),
        model="bingham",
        yield_stress=1.2,
        plastic_viscosity=0.1,
        papanastasiou_m=30.0,
        pspg_scale=0.1,
    )
    mdb.assign("fluid", wf, "slurry")
    dm = DOFManager(geom, [Field("v", 2), Field("p", 1)])
    asm = Assembler(geom, dm, mdb, [wf])

    def v_in(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Parabolic inflow profile with mean velocity 0.15 m/s."""
        _ = time
        y = coords[:, 1]
        return np.column_stack((6.0 * 0.15 * y * (height - y) / (height * height), np.zeros_like(y)))

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=v_in),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
    ]
    u0 = np.zeros(dm.n_dofs)
    dm.insert_field(u0, "v", v_in(geom.coords))
    sol = NewtonRaphsonSolver(asm, rtol=1e-7, atol=1e-7, max_iter=35, line_search=True).solve(bcs=bcs, u0=u0)

    v_nodal = dm.extract_field(sol, "v")
    p_nodal = dm.extract_field(sol, "p")
    print(f"Bingham plug peak v_x: {v_nodal[:, 0].max():.4f} m/s | Pressure drop: {p_nodal[geom.coords[:, 0] == 0.0].mean():.3f} Pa")

    out_file = Path("examples/results/non_newtonian_channel/non_newtonian_channel.vtu")
    write_vtu(out_file, geom, point_data={"velocity": v_nodal, "pressure": p_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
