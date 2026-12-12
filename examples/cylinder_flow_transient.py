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

"""Example: Transient 2D Von Karman vortex street past an eccentric cylinder (Re = 100).

Problem setup
-------------
Uses the same eccentric-cylinder long-channel geometry as ``cylinder_flow_steady.py``
(``[0, 2.2] x [0, 0.41]`` m, cylinder diameter ``D = 0.1`` m at ``(0.30, 0.19)`` m):

Fluid:
    ``rho = 1.0`` kg/m^3, ``mu = 1e-3`` Pa*s. With parabolic inlet peak ``U_max = 1.5`` m/s
    (mean ``U_mean = 1.0`` m/s, smoothly ramped over ``t in [0, 0.25]`` s), the
    cylinder Reynolds number is ``Re_D = 100`` (laminar vortex shedding).

Time integration:
    Backward Euler (``theta = 1.0``) with transient SUPG/PSPG stabilization and
    ``SciPyBackend("splu")``. Writes ``.vtu`` snapshots and a ParaView collection
    ``examples/results/cylinder_transient/cylinder_transient.pvd``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    IncompressibleNavierStokesForm,
    MaterialDB,
    SciPyBackend,
    TransientSolver,
    write_pvd,
    write_vtu,
)
from examples.cylinder_flow_steady import build_eccentric_cylinder_mesh


def main(t_end: float = 4.0, dt: float = 0.015, save_every: int = 4) -> None:
    """Run transient Re=100 eccentric-cylinder Von Karman simulation and export PVD/VTU."""
    height = 0.41
    geom = build_eccentric_cylinder_mesh(
        height=height,
        lc_cyl=0.012,
        lc_wake=0.022,
        lc_far=0.045,
    )
    n_tri = sum(blk.n_elements for _, blk in geom.get_blocks_by_dim(2))
    print(f"Transient cylinder mesh: {geom.n_nodes} nodes, {n_tri} tri3 elements")

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-3)

    ns = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
    mdb.assign("fluid", ns, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [ns])

    def v_inlet_ramped(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Smoothly ramped parabolic inlet flow reaching U_max = 1.5 m/s."""
        ramp = min(1.0, max(0.0, t / 0.25))
        y = coords[:, 1]
        vx = ramp * 4.0 * 1.5 * y * (height - y) / (height * height)
        return np.column_stack((vx, np.zeros_like(y)))

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=v_inlet_ramped),
        DirichletBC("v", boundaries=("walls", "cylinder"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
    ]

    out_dir = Path("examples/results/cylinder_transient")
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_idx = int(np.argmin(np.hypot(geom.coords[:, 0] - 0.65, geom.coords[:, 1] - 0.20)))
    wake_vy: list[float] = []
    pvd_entries: list[tuple[float, Path]] = []

    def on_step(step_idx: int, t_val: float, u_vec: np.ndarray) -> None:
        """Record wake vertical velocity and periodically write VTU snapshots."""
        v_nodal = dof_mgr.extract_field(u_vec, "v")
        wake_vy.append(float(v_nodal[probe_idx, 1]))
        if step_idx % save_every == 0:
            p_nodal = dof_mgr.extract_field(u_vec, "p")
            vtu_path = out_dir / f"step_{step_idx:04d}.vtu"
            write_vtu(vtu_path, geom, point_data={"velocity": v_nodal, "pressure": p_nodal})
            pvd_entries.append((t_val, vtu_path))

    u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    solver = TransientSolver(
        asm,
        backend=SciPyBackend("splu"),
        theta=1.0,
        nonlinear=True,
        max_newton_iter=15,
        rtol=1e-7,
        atol=1e-9,
        verbose=False,
    )
    times, _snaps = solver.solve(u0, t_end=t_end, dt=dt, bcs=bcs, callback=on_step)

    pvd_path = out_dir / "cylinder_transient.pvd"
    write_pvd(pvd_path, pvd_entries)

    late_vy = np.array(wake_vy[len(wake_vy) // 2 :])
    print(f"Completed {len(times) - 1} steps up to t = {times[-1]:.2f} s")
    print(f"Late-time wake v_y range at probe: [{late_vy.min():.4f}, {late_vy.max():.4f}] m/s")
    print(f"Wrote {len(pvd_entries)} snapshots and {pvd_path}")


if __name__ == "__main__":
    main()
