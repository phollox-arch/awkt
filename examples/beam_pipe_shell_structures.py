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

"""Example: 3D pressurized steel pipe cantilever (PipeStructuralForm) and 3D Mindlin shell plate."""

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
    LinearStaticSolver,
    MaterialDB,
    MindlinShellForm,
    PipeStructuralForm,
    write_vtu,
)


def main() -> None:
    """Run structural 3D pipe cantilever and 3D Mindlin plate shell examples and export VTUs."""
    # 1. 3D hollow circular pipe cantilever under self-weight/distributed load + internal pressure
    L_pipe, n_seg = 4.0, 32
    xs = np.linspace(0.0, L_pipe, n_seg + 1)
    coords_p = np.column_stack((xs, np.zeros_like(xs), np.zeros_like(xs)))
    conn_p = np.column_stack((np.arange(n_seg), np.arange(1, n_seg + 1))).astype(np.int64)
    geom_p = Geometry(
        coords=coords_p,
        blocks=[
            ElementBlock("line2", conn_p, np.ones(n_seg, dtype=np.int64)),
            ElementBlock("point", np.array([[0], [n_seg]], dtype=np.int64), np.array([10, 11], dtype=np.int64)),
        ],
        physical_names={"pipe": (1, 1), "anchor": (10, 0), "free_end": (11, 0)},
    )
    mdb_p = MaterialDB()
    mdb_p.define_material("steel_pipe", E=200e9, nu=0.3, distributed_load=[0.0, 0.0, -1200.0])
    pipe_wf = PipeStructuralForm(
        "u", domains=("pipe",), outer_diameter=0.15, wall_thickness=0.008, internal_pressure=5.0e6, E=200e9, nu=0.3
    )
    mdb_p.assign("pipe", pipe_wf, "steel_pipe")
    dm_p = DOFManager(geom_p, [Field("u", 6)])
    asm_p = Assembler(geom_p, dm_p, mdb_p, [pipe_wf])
    sol_p = LinearStaticSolver(asm_p).solve(bcs=[DirichletBC("u", boundaries=("anchor",), value=0.0)])
    u_p = dm_p.extract_field(sol_p, "u")
    print(f"3D Pipe max tip deflection: {u_p[-1, 2] * 1e3:.3f} mm | Hoop stress: {pipe_wf.hoop_stress() / 1e6:.2f} MPa")
    out_p = Path("examples/results/beam_pipe_shell/pipe_3d.vtu")
    write_vtu(out_p, geom_p, point_data={"displacement": u_p[:, :3], "rotation": u_p[:, 3:6]})

    # 2. 3D clamped aluminum Mindlin-Reissner shell plate under uniform normal pressure
    nx, ny = 20, 8
    lx, ly = 2.0, 0.8
    gx, gy = np.meshgrid(np.linspace(0.0, lx, nx + 1), np.linspace(0.0, ly, ny + 1), indexing="ij")
    coords_s = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))

    def snid(i: int, j: int) -> int:
        """Return shell grid node index ``(i, j)``."""
        return i * (ny + 1) + j

    q_elems = [[snid(i, j), snid(i + 1, j), snid(i + 1, j + 1), snid(i, j + 1)] for i in range(nx) for j in range(ny)]
    b_edges = [[snid(0, j), snid(0, j + 1)] for j in range(ny)]
    geom_s = Geometry(
        coords=coords_s,
        blocks=[
            ElementBlock("quad4", np.array(q_elems, dtype=np.int64), np.ones(len(q_elems), dtype=np.int64)),
            ElementBlock("line2", np.array(b_edges, dtype=np.int64), np.full(len(b_edges), 10, dtype=np.int64)),
        ],
        physical_names={"shell": (1, 2), "root": (10, 1)},
    )
    mdb_s = MaterialDB()
    mdb_s.define_material("al_shell", E=70e9, nu=0.33, thickness=0.03, pressure=-2500.0)
    shell_wf = MindlinShellForm("u", domains=("shell",), thickness=0.03, E=70e9, nu=0.33)
    mdb_s.assign("shell", shell_wf, "al_shell")
    dm_s = DOFManager(geom_s, [Field("u", 6)])
    asm_s = Assembler(geom_s, dm_s, mdb_s, [shell_wf])
    sol_s = LinearStaticSolver(asm_s).solve(bcs=[DirichletBC("u", boundaries=("root",), value=0.0)])
    u_s = dm_s.extract_field(sol_s, "u")
    print(f"3D Shell max vertical deflection: {u_s[:, 2].min() * 1e3:.3f} mm")
    out_s = Path("examples/results/beam_pipe_shell/shell_3d.vtu")
    write_vtu(out_s, geom_s, point_data={"displacement": u_s[:, :3], "rotation": u_s[:, 3:6]})
    print(f"Wrote {out_p} and {out_s}")


if __name__ == "__main__":
    main()
