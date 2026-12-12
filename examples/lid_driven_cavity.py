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

"""Example: Steady 2D lid-driven cavity flow (Re = 100) using IncompressibleNavierStokesForm.

Problem setup
-------------
Domain:
    Unit square ``[0, 1] x [0, 1]`` m discretized with ``quad4`` elements.
Fluid:
    ``rho = 1.0`` kg/m^3, ``mu = 0.01`` Pa*s (``Re = rho * U * L / mu = 100``).
Boundary conditions:
    - ``top`` (``y = 1``): moving lid ``v = (1.0, 0.0)`` m/s.
    - ``left``, ``right``, ``bottom``: stationary no-slip walls ``v = (0.0, 0.0)`` m/s.
    - Pressure gauge fixed via small ``pressure_penalty=1e-8`` so boundary velocity
      symmetry is preserved.

Exports ``examples/results/lid_driven_cavity/lid_driven_cavity.vtu`` for ParaView visualization.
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


def build_cavity_mesh(nx: int = 32, ny: int = 32) -> Geometry:
    """Create a structured ``[0, 1] x [0, 1]`` ``quad4`` mesh with wall boundary tags."""
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Map grid indices ``(i, j)`` to global node ID."""
        return i * (ny + 1) + j

    quads = [
        [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
        for i in range(nx)
        for j in range(ny)
    ]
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

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(quads, dtype=np.int64), np.ones(len(quads), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names={"fluid": (1, 2), "left": (10, 1), "right": (11, 1), "bottom": (12, 1), "top": (13, 1)},
    )


def main() -> None:
    """Solve steady Re=100 lid-driven cavity flow and export VTU output."""
    nx = ny = 32
    geom = build_cavity_mesh(nx=nx, ny=ny)

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=0.01)  # Re = 1.0 * 1.0 * 1.0 / 0.01 = 100

    ns = IncompressibleNavierStokesForm(
        vel_field="v",
        pres_field="p",
        domains=("fluid",),
        pressure_penalty=1e-8,
    )
    mdb.assign("fluid", ns, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [ns])

    bcs = [
        DirichletBC("v", boundaries=("top",), value=[1.0, 0.0]),
        DirichletBC("v", boundaries=("left", "right", "bottom"), value=[0.0, 0.0]),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, line_search=True)
    sol = solver.solve(bcs=bcs)

    v_nodal = dof_mgr.extract_field(sol, "v")
    p_nodal = dof_mgr.extract_field(sol, "p")
    vx_centerline = v_nodal.reshape(nx + 1, ny + 1, 2)[nx // 2, :, 0]
    print(f"Minimum centerline u_x(0.5, y): {vx_centerline.min():.4f} m/s (Ghia et al. Re=100 ~ -0.2109)")

    out_file = Path("examples/results/lid_driven_cavity/lid_driven_cavity.vtu")
    write_vtu(out_file, geom, point_data={"velocity": v_nodal, "pressure": p_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
