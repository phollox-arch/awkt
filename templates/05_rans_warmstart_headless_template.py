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

"""Template: 3D RANS (k-omega SST / SST-CC) with VTU warm-start, per-group PETSc backends,
headless telemetry/steering (VPS-friendly), and Q/lambda2/Delta vortex postprocessing.

Copy this file to your working script, uncomment and customize Steps 1-7 below, and run it.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    Geometry,
    KOmegaSSTForm,
    MaterialDB,
    PETScBackend,
    RANSNavierStokesForm,
    SegregatedCoupledSolver,
    compute_vortex_criteria,
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
    read_gmsh,
    write_vtu,
)


def main() -> None:
    """Template entry point for a headless, warm-started 3D RANS SST-CC simulation."""
    raise NotImplementedError(
        "05_rans_warmstart_headless_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Load 3D Mesh & Wall Distance
    # =========================================================================
    # geom: Geometry = read_gmsh(Path("meshes/fine_3d.msh"), spatial_dim=3)
    # wall_dist = make_wall_distance_callable(geom, wall_boundaries=("walls",), min_dist=1e-6)

    # =========================================================================
    # 2. Fluid Material & Coupled RANS Weak Forms (log_omega + SST-CC)
    # =========================================================================
    # rho, mu = 1000.0, 1.0e-3
    # mdb = MaterialDB()
    # mdb.define_material("fluid", rho=rho, mu=mu)
    #
    # wf_mom = RANSNavierStokesForm(
    #     "v", "p", k_field="k", omega_field="omega", turb_model="k_omega_sst",
    #     wall_distance=wall_dist, domains=("fluid",), rho=rho, mu=mu, log_omega=True,
    # )
    # wf_sst = KOmegaSSTForm(
    #     "v", "k", "omega", wall_distance=wall_dist, domains=("fluid",),
    #     rho=rho, mu=mu, log_omega=True, curvature_correction=True,
    # )
    # mdb.assign("fluid", wf_mom, "fluid")
    # mdb.assign("fluid", wf_sst, "fluid")

    # =========================================================================
    # 3. DOFManager & Boundary Conditions
    # =========================================================================
    # dof_mgr = DOFManager(geom, [Field("v", 3), Field("p", 1), Field("k", 1), Field("omega", 1)])
    # dr1 = 5.0e-5  # first-cell thickness near wall [m]
    # lw_wall = math.log(6.0 * (mu / rho) / (0.075 * (0.5 * dr1) ** 2))
    # bcs = [
    #     DirichletBC("v", boundaries=("inlet",), value=[1.0, 0.0, 0.0]),
    #     DirichletBC("v", boundaries=("walls",), value=[0.0, 0.0, 0.0]),
    #     DirichletBC("p", boundaries=("outlet",), value=0.0),
    #     DirichletBC("k", boundaries=("walls",), value=1e-9),
    #     DirichletBC("omega", boundaries=("walls",), value=lw_wall),
    # ]

    # =========================================================================
    # 4. Warm-Start from Coarse VTU (with mesh correlation check + BC blend)
    # =========================================================================
    # u0 = dof_mgr.initialize_vector(
    #     source_file=Path("results/coarse_run.vtu"),
    #     transforms={"omega": lambda arr: np.log(np.maximum(arr, 1.0))},
    #     bcs=bcs,
    #     bc_blend_radius=3.0 * dr1,
    #     validate_meshes=True,
    # )

    # =========================================================================
    # 5. Per-Group PETSc Backends + Auto Continuation + Headless Monitor
    # =========================================================================
    # out_dir = Path("results/my_rans_run")
    # out_dir.mkdir(parents=True, exist_ok=True)
    #
    # backend_vp = PETScBackend(
    #     ksp_type="gmres", pc_type="asm", rtol=1e-6, max_it=2000,
    #     petsc_options={"ksp_gmres_restart": 120, "sub_pc_type": "ilu", "sub_pc_factor_levels": 2},
    # )
    # backend_lu = PETScBackend(ksp_type="preonly", pc_type="lu")
    #
    # asm = Assembler(geom, dof_mgr, mdb, [wf_mom, wf_sst])
    # solver = SegregatedCoupledSolver(
    #     asm,
    #     field_groups=[("v", "p"), ("k",), ("omega",)],
    #     backends=[backend_vp, backend_lu, backend_lu],
    #     pseudo_dts="auto",
    #     relaxations=(0.55, 0.55, 0.55),
    #     field_bounds={"k": (1e-9, None), "omega": (0.0, lw_wall + 1.5)},
    #     warmup_groups=(0,),
    #     warmup_iters=3,
    #     relaxation_ramp_iters=3,
    #     adaptive_relaxation=True,
    #     # Headless VPS monitoring (telemetry.jsonl + telemetry.csv + status.json + control.json):
    #     monitor_dir=out_dir / "monitor",
    #     telemetry_format="both",  # "jsonl", "csv", or "both"
    #     qoi_fn=lambda u: {"v_max": float(np.linalg.norm(dof_mgr.extract_field(u, "v"), axis=1).max())},
    #     checkpoint_fn=lambda u, it: write_vtu(out_dir / f"ckpt_{it:03d}.vtu", geom, point_data={"v": dof_mgr.extract_field(u, "v")}),
    # )
    # sol = solver.solve(bcs=bcs, u0=u0)

    # =========================================================================
    # 6. Eddy Viscosity & Vortex Identification (Q, lambda2, Delta) Export
    # =========================================================================
    # turb = evaluate_turbulence_eddy_viscosity("k_omega_sst", geom, dof_mgr, sol, rho=rho, mu=mu, log_omega=True)
    # vortex = compute_vortex_criteria(geom, sol, dof_manager=dof_mgr, vel_field="v")
    # write_vtu(
    #     out_dir / "rans_solution.vtu",
    #     geom,
    #     point_data={
    #         "velocity": dof_mgr.extract_field(sol, "v"),
    #         "pressure": dof_mgr.extract_field(sol, "p"),
    #         "eddy_viscosity_ratio": turb["viscosity_ratio"],
    #         "Q": vortex["Q"],
    #         "lambda2": vortex["lambda2"],
    #         "delta": vortex["delta"],
    #         "vorticity_magnitude": vortex["vorticity_magnitude"],
    #     },
    # )


if __name__ == "__main__":
    main()
