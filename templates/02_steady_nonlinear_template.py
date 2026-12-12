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

"""Template: Steady-state nonlinear or coupled multiphysics analysis in AWKT.

Use this skeleton for steady nonlinear problems such as:
    - Steady incompressible or MRF/non-Newtonian Navier-Stokes
    - Coupled thermal conduction + surface radiation / Joule heating / Thermo-elasticity
    - Steady RANS turbulence (Spalart-Allmaras or Menter k-omega SST via SegregatedCoupledSolver)
    - CoolProp enthalpy boiling / Neo-Hookean hyperelasticity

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
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    SciPyBackend,
    SegregatedCoupledSolver,
    read_gmsh,
    write_vtu,
)


def main() -> None:
    """Template entry point for a steady nonlinear AWKT simulation."""
    raise NotImplementedError(
        "02_steady_nonlinear_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Geometry / Mesh
    # =========================================================================
    # geom: Geometry = read_gmsh(Path("meshes/my_steady_mesh.msh"))

    # =========================================================================
    # 2. Material Database (physical properties + optional field callbacks)
    # =========================================================================
    # Note: Keep molecular `rho` and `mu` in MaterialDB even when using turbulence
    # or non-Newtonian weak forms; those forms inject eddy/apparent viscosity internally.
    # mdb = MaterialDB()
    # mdb.define_material("fluid", rho=1.0, mu=1.0e-3)
    #
    # Field-dependent thermal conductivity example:
    # mdb.define_material("solid", k=lambda T, coords, time=0.0: 20.0 + 0.05 * (T - 300.0))

    # =========================================================================
    # 3. Unknown Fields & DOF Manager
    # =========================================================================
    # Fluid example (velocity + pressure):
    # dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    #
    # Coupled RANS SA example:
    # dof_mgr = DOFManager(
    #     geom,
    #     [Field("v", n_components=2), Field("p", n_components=1), Field("nu_tilde", n_components=1)],
    # )

    # =========================================================================
    # 4. Weak Forms & Material Assignments
    # =========================================================================
    # wf_flow = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
    # mdb.assign("fluid", wf_flow, "fluid")
    # weak_forms = [wf_flow]

    # =========================================================================
    # 5. Dirichlet Boundary Conditions & Initial Guess
    # =========================================================================
    # def inlet_profile(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
    #     _ = time
    #     y = coords[:, 1]
    #     vx = 6.0 * y * (1.0 - y)
    #     return np.column_stack((vx, np.zeros_like(y)))
    #
    # bcs = [
    #     DirichletBC("v", boundaries=("inlet",), value=inlet_profile),
    #     DirichletBC("v", boundaries=("walls",), value=[0.0, 0.0]),
    #     DirichletBC("p", boundaries=("outlet",), value=0.0),
    # ]
    #
    # u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)

    # =========================================================================
    # 6. Nonlinear Solve (NewtonRaphsonSolver, optionally preconditioned by SegregatedCoupledSolver)
    # =========================================================================
    # asm = Assembler(geom, dof_mgr, mdb, weak_forms)
    # backend = SciPyBackend(method="splu")
    #
    # --- Option A: Direct monolithic Newton-Raphson with backtracking line search ---
    # solver = NewtonRaphsonSolver(
    #     asm,
    #     backend=backend,
    #     max_iter=30,
    #     rtol=1e-9,
    #     atol=1e-10,
    #     line_search=True,
    #     jacobian_rebuild_freq=1,  # Set >1 for modified Newton LU reuse
    #     verbose=True,
    # )
    # sol = solver.solve(bcs=bcs, u0=u0)
    #
    # --- Option B: Segregated warm-start (e.g. for RANS turbulence) + Newton polish ---
    # seg = SegregatedCoupledSolver(
    #     asm,
    #     field_groups=[("v", "p"), ("nu_tilde",)],
    #     backend=backend,
    #     max_iter=35,
    #     rtol=0.1,
    #     relaxations=[0.8, 0.85],
    #     pseudo_dts=[0.4, 0.5],
    #     field_bounds={"nu_tilde": (0.0, None)},
    #     verbose=True,
    # )
    # u_warm = seg.solve(bcs=bcs, u0=u0)
    # sol = NewtonRaphsonSolver(asm, backend=backend, line_search=True, verbose=True).solve(
    #     bcs=bcs, u0=u_warm
    # )

    # =========================================================================
    # 7. Postprocessing & ParaView Export
    # =========================================================================
    # out_dir = Path("results/my_steady_case")
    # out_dir.mkdir(parents=True, exist_ok=True)
    # v_nodal = dof_mgr.extract_field(sol, "v")
    # p_nodal = dof_mgr.extract_field(sol, "p")
    # write_vtu(
    #     out_dir / "steady_solution.vtu",
    #     geom,
    #     point_data={"velocity": v_nodal, "pressure": p_nodal, "speed": np.linalg.norm(v_nodal, axis=1)},
    # )


if __name__ == "__main__":
    main()
