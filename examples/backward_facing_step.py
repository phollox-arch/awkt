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

"""Example: Steady 2D laminar backward-facing step flow (Re = 100).

Problem setup
-------------
Domain:
    L-shaped 2D channel with 1:2 expansion ratio:
    - Upstream inlet section: ``[0, 2] x [0.5, 1.0]`` m (inlet height ``h_in = 0.5`` m).
    - Downstream expanded channel: ``[2, 12] x [0.0, 1.0]`` m (step height ``s = 0.5`` m).
Fluid:
    ``rho = 1.0`` kg/m^3, ``mu = 0.01`` Pa*s. With parabolic inlet mean velocity
    ``U_mean = 1.0`` m/s (``U_max = 1.5`` m/s) and hydraulic diameter ``D_h = 2 * h_in = 1.0`` m,
    the Reynolds number is ``Re = rho * U_mean * D_h / mu = 100``.
Boundary conditions:
    - ``inlet`` (``x = 0, y in [0.5, 1.0]``): parabolic Poiseuille profile.
    - ``walls`` (top wall, step vertical face, bottom floor): no-slip ``v = (0, 0)``.
    - ``outlet`` (``x = 12``): ``p = 0`` Pa reference with traction-free velocity.

Exports ``examples/results/backward_facing_step/backward_facing_step.vtu`` for ParaView visualization.
"""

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
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    write_vtu,
)


def build_backward_step_mesh(
    nx_up: int = 12,
    nx_down: int = 60,
    ny_half: int = 8,
    x_step: float = 2.0,
    x_end: float = 12.0,
) -> Geometry:
    """Build a conforming structured ``quad4`` mesh for a 1:2 backward-facing step."""
    xs_up = np.linspace(0.0, x_step, nx_up + 1)
    xs_down = np.linspace(x_step, x_end, nx_down + 1)
    xs = np.concatenate((xs_up[:-1], xs_down))
    ys = np.linspace(0.0, 1.0, 2 * ny_half + 1)
    i_step = nx_up
    j_step = ny_half

    # Collect active node coordinates on the L-shaped domain (exclude x < x_step, y < 0.5)
    node_map: dict[tuple[int, int], int] = {}
    coords_list = []
    for i, x in enumerate(xs):
        j_start = j_step if i < i_step else 0
        for j in range(j_start, 2 * ny_half + 1):
            node_map[(i, j)] = len(coords_list)
            coords_list.append([x, ys[j]])
    coords = np.array(coords_list, dtype=np.float64)

    quads = []
    for i in range(nx_up + nx_down):
        j_start = j_step if i < i_step else 0
        for j in range(j_start, 2 * ny_half):
            quads.append([
                node_map[(i, j)],
                node_map[(i + 1, j)],
                node_map[(i + 1, j + 1)],
                node_map[(i, j + 1)],
            ])

    lines = []
    btags = []
    # Inlet (tag 10): x = 0, y in [0.5, 1.0]
    for j in range(j_step, 2 * ny_half):
        lines.append([node_map[(0, j)], node_map[(0, j + 1)]])
        btags.append(10)
    # Outlet (tag 11): x = x_end, y in [0, 1]
    i_out = nx_up + nx_down
    for j in range(2 * ny_half):
        lines.append([node_map[(i_out, j)], node_map[(i_out, j + 1)]])
        btags.append(11)
    # Top wall (tag 12): y = 1
    for i in range(nx_up + nx_down):
        lines.append([node_map[(i, 2 * ny_half)], node_map[(i + 1, 2 * ny_half)]])
        btags.append(12)
    # Inlet bottom wall (tag 12): y = 0.5, x in [0, x_step]
    for i in range(i_step):
        lines.append([node_map[(i, j_step)], node_map[(i + 1, j_step)]])
        btags.append(12)
    # Step vertical wall (tag 12): x = x_step, y in [0, 0.5]
    for j in range(j_step):
        lines.append([node_map[(i_step, j)], node_map[(i_step, j + 1)]])
        btags.append(12)
    # Downstream bottom floor (tag 13): y = 0, x in [x_step, x_end]
    for i in range(i_step, nx_up + nx_down):
        lines.append([node_map[(i, 0)], node_map[(i + 1, 0)]])
        btags.append(13)

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(quads, dtype=np.int64), np.ones(len(quads), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names={"fluid": (1, 2), "inlet": (10, 1), "outlet": (11, 1), "walls": (12, 1), "floor": (13, 1)},
    )


def main() -> None:
    """Solve steady Re=100 backward-facing step flow and report reattachment length."""
    geom = build_backward_step_mesh()

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.01)

    ns = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
    mdb.assign("fluid", ns, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [ns])

    def v_inlet(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Parabolic inlet profile on y in [0.5, 1.0] with U_mean = 1.0 m/s (U_max = 1.5 m/s)."""
        y = coords[:, 1]
        vx = 24.0 * (y - 0.5) * (1.0 - y)
        return np.column_stack((vx, np.zeros_like(y)))

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=v_inlet),
        DirichletBC("v", boundaries=("walls", "floor"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, line_search=True)
    sol = solver.solve(bcs=bcs)

    v_nodal = dof_mgr.extract_field(sol, "v")
    p_nodal = dof_mgr.extract_field(sol, "p")

    # Estimate reattachment x-coordinate along one grid layer above bottom floor (y = 1/16)
    near_floor = np.isclose(geom.coords[:, 1], 1.0 / 16.0) & (geom.coords[:, 0] > 2.0)
    xs_nf = geom.coords[near_floor, 0]
    vx_nf = v_nodal[near_floor, 0]
    order = np.argsort(xs_nf)
    xs_nf, vx_nf = xs_nf[order], vx_nf[order]
    reattach_idx = np.flatnonzero(vx_nf[1:] >= 0.0)
    if reattach_idx.size > 0:
        k = int(reattach_idx[0])
        x_r = xs_nf[k] - vx_nf[k] * (xs_nf[k + 1] - xs_nf[k]) / (vx_nf[k + 1] - vx_nf[k])
        print(f"Estimated reattachment downstream of step: x_r - x_step = {x_r - 2.0:.3f} m ({(x_r - 2.0) / 0.5:.2f} step heights)")

    out_file = Path("examples/results/backward_facing_step/backward_facing_step.vtu")
    write_vtu(out_file, geom, point_data={"velocity": v_nodal, "pressure": p_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
