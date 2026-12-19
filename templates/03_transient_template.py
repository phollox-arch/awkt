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

"""Template: Transient (time-dependent) finite-element simulation in AWKT.

Use this skeleton for unsteady problems such as:
    - Transient heat diffusion / thermal shock
    - Time-accurate vortex shedding (``IncompressibleNavierStokesForm``)
    - 3D LES turbulence decay or wake flows (``LESNavierStokesForm``)
    - Structural dynamics (``LinearElasticityForm``)

Exports numbered ``.vtu`` snapshots plus a ParaView ``.pvd`` time-series collection.
Copy this file to your working script, uncomment and customize Steps 1-7 below, and run it.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,  # or DiffusionForm, LESNavierStokesForm, etc.
    MaterialDB,
    SciPyBackend,
    TransientSolver,
    read_gmsh,
    write_pvd,
    write_vtu,
)


def main() -> None:
    """Template entry point for a transient AWKT simulation."""
    raise NotImplementedError(
        "03_transient_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Geometry / Mesh
    # =========================================================================
    # geom: Geometry = read_gmsh(Path("meshes/my_transient_mesh.msh"))

    # =========================================================================
    # 2. Material Database
    # =========================================================================
    # mdb = MaterialDB()
    # Fluid example:
    # mdb.define_material("fluid", rho=1.0, mu=1.0e-3)
    # Thermal diffusion example (requires `rho` and `cp` for thermal mass matrix):
    # mdb.define_material("solid", rho=7850.0, cp=490.0, k=45.0)

    # =========================================================================
    # 3. Unknown Fields & DOF Manager
    # =========================================================================
    # dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])

    # =========================================================================
    # 4. Weak Forms (ensure chosen forms implement `compute_element_mass`)
    # =========================================================================
    # wf_flow = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
    # mdb.assign("fluid", wf_flow, "fluid")
    # weak_forms = [wf_flow]

    # =========================================================================
    # 5. Time-Dependent or Constant Dirichlet Boundary Conditions & Initial State u0
    # =========================================================================
    # def ramped_inlet(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
    #     ramp = min(time / 1.0, 1.0)
    #     vx = ramp * 1.0
    #     return np.column_stack((np.full(coords.shape[0], vx), np.zeros(coords.shape[0])))
    #
    # bcs = [
    #     DirichletBC("v", boundaries=("inlet",), value=ramped_inlet),
    #     DirichletBC("v", boundaries=("walls",), value=[0.0, 0.0]),
    #     DirichletBC("p", boundaries=("outlet",), value=0.0),
    # ]
    #
    # u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    # Optional custom initial condition:
    # dof_mgr.insert_field(u0, "T", 300.0 * np.ones(geom.n_nodes))

    # =========================================================================
    # 6. Snapshot Output Setup & Transient Integration
    # =========================================================================
    # out_dir = Path("results/my_transient_case")
    # out_dir.mkdir(parents=True, exist_ok=True)
    # pvd_entries: list[tuple[float, Path]] = []
    # save_every = 5
    #
    # def on_step(step_idx: int, t_val: float, u_vec: np.ndarray) -> None:
    #     if step_idx % save_every != 0:
    #         return
    #     v_n = dof_mgr.extract_field(u_vec, "v")
    #     p_n = dof_mgr.extract_field(u_vec, "p")
    #     vtu_path = out_dir / f"step_{step_idx:04d}.vtu"
    #     write_vtu(
    #         vtu_path,
    #         geom,
    #         point_data={"velocity": v_n, "pressure": p_n, "speed": np.linalg.norm(v_n, axis=1)},
    #     )
    #     pvd_entries.append((float(t_val), vtu_path))
    #
    # Note: TransientSolver.solve() automatically invokes callback(0, t0, u0) before step 1.
    #
    # asm = Assembler(geom, dof_mgr, mdb, weak_forms)
    # solver = TransientSolver(
    #     asm,
    #     backend=SciPyBackend("splu"),
    #     theta=1.0,          # 1.0 = Backward Euler (L-stable), 0.5 = Crank-Nicolson (2nd order)
    #     nonlinear=True,     # False for purely linear transient diffusion/elasticity
    #     max_newton_iter=15,
    #     rtol=1e-7,
    #     atol=1e-9,
    #     verbose=True,
    # )
    # times, snapshots = solver.solve(u0, t_end=10.0, dt=0.05, bcs=bcs, callback=on_step)

    # =========================================================================
    # 7. Write ParaView .pvd Collection & NOTES.md
    # =========================================================================
    # write_pvd(out_dir / "simulation.pvd", pvd_entries)
    # (out_dir / "NOTES.md").write_text(
    #     "# Transient Results\n\nOpen `simulation.pvd` in ParaView.\n",
    #     encoding="utf-8",
    # )


if __name__ == "__main__":
    main()
