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

"""Template: Linear static finite-element analysis in AWKT.

Use this skeleton for steady, linear problems such as:
    - Isotropic or anisotropic heat conduction (``DiffusionForm``)
    - Small-strain 2D/3D linear elasticity (``LinearElasticityForm``)
    - Electrostatics or 2D/3D linear magnetostatics (``ElectrostaticsForm``, ``Magnetostatics2DForm``)
    - Structural frames, pipes, or shells (``TimoshenkoBeamForm``, ``PipeStructuralForm``, ``MindlinShellForm``)

Copy this file to your working script, uncomment and customize Steps 1-7 below, and run it.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

# Header: import core AWKT building blocks (add specific weak forms / postprocessors as needed)
from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    DiffusionForm,  # Replace or add e.g. LinearElasticityForm, NeumannFluxForm, RobinBCForm
    Field,
    Geometry,
    LinearStaticSolver,
    MaterialDB,
    SciPyBackend,
    read_gmsh,
    write_vtu,
)


def build_mesh_with_gmsh(msh_path: Path) -> None:
    """Optional helper: generate a Gmsh mesh and save it as ``msh_path``."""
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError(
            "gmsh is not installed (`pip install -e .[gmsh]`). "
            "Alternatively create `mesh.msh` externally in Gmsh GUI and pass it to `read_gmsh`."
        ) from exc

    # --- TODO: Replace with your Gmsh geometry & Physical Groups ---
    gmsh.initialize()
    try:
        gmsh.model.add("linear_case")
        # Example:
        # surf = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 1.0, 0.5)
        # gmsh.model.occ.synchronize()
        # gmsh.model.addPhysicalGroup(2, [surf], tag=1, name="domain")
        # gmsh.model.mesh.generate(2)
        # msh_path.parent.mkdir(parents=True, exist_ok=True)
        # gmsh.write(str(msh_path))
        _ = msh_path
    finally:
        gmsh.finalize()


def main() -> None:
    """Template entry point for a linear static AWKT simulation."""
    raise NotImplementedError(
        "01_linear_static_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Geometry / Mesh (choose ONE: external .msh OR optional Gmsh Python API)
    # =========================================================================
    # msh_file = Path("meshes/my_mesh.msh")
    # if not msh_file.exists():
    #     build_mesh_with_gmsh(msh_file)
    # geom: Geometry = read_gmsh(msh_file)
    #
    # Inspect loaded physical group names and dimensions:
    # print("Loaded physical names:", geom.physical_names)

    # =========================================================================
    # 2. Material Database (define properties by physical domain name)
    # =========================================================================
    # mdb = MaterialDB()
    # mdb.define_material("steel", E=210e9, nu=0.30, rho=7850.0, k=45.0)
    # Optional heat source or body force:
    # mdb.define_material("heated_block", k=15.0, source=1.0e4)

    # =========================================================================
    # 3. Unknown Fields & DOF Manager
    # =========================================================================
    # Scalar field (e.g., temperature T):
    # dof_mgr = DOFManager(geom, [Field("T", n_components=1)])
    #
    # Vector field (e.g., 2D displacement u):
    # dof_mgr = DOFManager(geom, [Field("u", n_components=2)])

    # =========================================================================
    # 4. Weak Forms & Material Assignments (additive accumulation on Assembler)
    # =========================================================================
    # wf_bulk = DiffusionForm(field_name="T", domains=("domain",))
    # wf_conv = RobinBCForm(field_name="T", domains=("right",), h_conv=25.0, t_inf=300.0)
    # wf_flux = NeumannFluxForm(field_name="T", domains=("top",), flux=500.0)
    #
    # Bind materials to (domain_tag, weak_form):
    # mdb.assign("domain", wf_bulk, "steel")
    # mdb.assign("right", wf_conv, "steel")
    # mdb.assign("top", wf_flux, "steel")
    #
    # weak_forms = [wf_bulk, wf_conv, wf_flux]

    # =========================================================================
    # 5. Dirichlet (Essential) Boundary Conditions
    # =========================================================================
    # bcs = [
    #     DirichletBC("T", boundaries=("left",), value=350.0),
    #     # Vector component example: pin u_x=0 on "symmetry_x"
    #     # DirichletBC("u", boundaries=("symmetry_x",), value=0.0, components=(0,)),
    # ]

    # =========================================================================
    # 6. Assembly & Linear Static Solve
    # =========================================================================
    # asm = Assembler(geom, dof_mgr, mdb, weak_forms)
    # backend = SciPyBackend(method="spsolve")  # or "splu", "cg", "gmres"
    # solver = LinearStaticSolver(asm, backend=backend)
    # sol = solver.solve(bcs=bcs)

    # =========================================================================
    # 7. Postprocessing & ParaView Export (write into a dedicated results/ dir)
    # =========================================================================
    # out_dir = Path("results/my_linear_case")
    # out_dir.mkdir(parents=True, exist_ok=True)
    #
    # T_nodal = dof_mgr.extract_field(sol, "T")
    # print(f"Temperature range: [{T_nodal.min():.2f}, {T_nodal.max():.2f}] K")
    #
    # write_vtu(
    #     out_dir / "solution.vtu",
    #     geom,
    #     point_data={"temperature": T_nodal},
    # )


if __name__ == "__main__":
    main()
