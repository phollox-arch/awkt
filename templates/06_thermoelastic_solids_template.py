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

"""Template: Temperature-dependent solid mechanics & coupled thermoelasticity
using AWKT's built-in open-source solid catalog or custom CSV property tables.

Copy this file to your working script, uncomment and customize Steps 1-6 below, and run it.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    Field,
    Geometry,
    MaterialDB,
    NewtonRaphsonSolver,
    RobinBCForm,
    SciPyBackend,
    ThermoElasticityForm,
    add_solid_material,
    compute_stress_strain,
    load_solid_material_csv,
    read_gmsh,
    write_vtu,
)


def main() -> None:
    """Template entry point for a T-dependent thermoelastic solid simulation."""
    raise NotImplementedError(
        "06_thermoelastic_solids_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Load 2D or 3D Mesh
    # =========================================================================
    # geom: Geometry = read_gmsh(Path("meshes/bracket.msh"))
    # dim = geom.spatial_dim

    # =========================================================================
    # 2. Temperature-Dependent Solid Material (Built-In Catalog OR Custom CSV)
    # =========================================================================
    # mdb = MaterialDB()
    #
    # Option A: Built-in cited solid (NIST / Eurocode / TPRC, exact PCHIP d/dT):
    # add_solid_material(mdb, "stainless_steel_304", T_ref=293.15, out_of_range="clamp_warn")
    # # (Pass constant_at_T=350.0 for fast isothermal linear solves.)
    #
    # Option B: Custom 1D or N-D CSV table (T, rho, k, cp, E, nu, alpha):
    # custom_mat = load_solid_material_csv(Path("materials/my_alloy.csv"), T_ref=293.15)
    # mdb.add_material(custom_mat)

    # =========================================================================
    # 3. Coupled Displacement + Temperature Fields & Weak Forms
    # =========================================================================
    # dof_mgr = DOFManager(geom, [Field("u", n_components=dim), Field("T", n_components=1)])
    # wf_mech = ThermoElasticityForm("u", "T", domains=("solid",), plane_stress=False)
    # wf_heat = DiffusionForm("T", domains=("solid",))
    # wf_conv = RobinBCForm("T", domains=("cooled_face",), h=40.0, u_inf=293.15)
    #
    # mdb.assign("solid", wf_mech, "stainless_steel_304")
    # mdb.assign("solid", wf_heat, "stainless_steel_304")
    # mdb.assign("cooled_face", wf_conv, "stainless_steel_304")

    # =========================================================================
    # 4. Boundary Conditions & Initial State
    # =========================================================================
    # bcs = [
    #     DirichletBC("u", boundaries=("fixed_face",), value=[0.0] * dim),
    #     DirichletBC("T", boundaries=("hot_face",), value=650.0),
    # ]
    # u0 = dof_mgr.initialize_vector(values={"T": 300.0}, bcs=bcs)

    # =========================================================================
    # 5. Nonlinear Solve with Auto PTC Continuation & Optional Monitor
    # =========================================================================
    # out_dir = Path("results/my_thermoelastic_case")
    # out_dir.mkdir(parents=True, exist_ok=True)
    #
    # asm = Assembler(geom, dof_mgr, mdb, [wf_mech, wf_heat, wf_conv])
    # solver = NewtonRaphsonSolver(
    #     asm,
    #     backend=SciPyBackend("spsolve"),
    #     pseudo_dt="auto",          # automatic PTC/SER continuation (set None for pure Newton)
    #     line_search=True,
    #     rtol=1e-9,
    #     monitor_dir=out_dir / "monitor",
    #     telemetry_format="csv",    # "jsonl", "csv", or "both"
    #     qoi_fn=lambda u: {"T_max": float(dof_mgr.extract_field(u, "T").max())},
    # )
    # sol = solver.solve(bcs=bcs, u0=u0)

    # =========================================================================
    # 6. Stress/Strain Recovery & ParaView Export
    # =========================================================================
    # post = compute_stress_strain(
    #     geom, dof_mgr, sol, mdb, field_name="u", temp_field="T",
    #     domains=("solid",), plane_stress=False, weak_form=wf_mech,
    # )
    # write_vtu(
    #     out_dir / "thermoelastic.vtu",
    #     geom,
    #     point_data={
    #         "displacement": dof_mgr.extract_field(sol, "u"),
    #         "temperature": dof_mgr.extract_field(sol, "T"),
    #         "von_mises_Pa": post["von_mises"],
    #     },
    # )


if __name__ == "__main__":
    main()
