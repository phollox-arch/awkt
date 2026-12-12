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

"""Template: Large 3D finite-element simulation using the PETSc linear backend.

Use this skeleton for 3D meshes (``tet4``, ``tet10``, ``hex8``, ``hex20``) where sparse
direct LU becomes memory- or runtime-bound and iterative Krylov + PETSc preconditioners
(e.g. ``gmres`` + ``ilu``, ``cg`` + ``gamg``/``hypre``, or ``bcgs``) are preferred.

Requires optional ``petsc4py`` (`pip install -e .[petsc]`).
Copy this file to your working script, uncomment and customize Steps 1-7 below, and run it.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    DiffusionForm,  # Replace with e.g. LinearElasticityForm, IncompressibleNavierStokesForm, Magnetostatics3DForm
    Field,
    Geometry,
    LinearStaticSolver,
    MaterialDB,
    NewtonRaphsonSolver,
    PETScBackend,
    read_gmsh,
    write_vtu,
)


def build_3d_mesh_with_gmsh(msh_path: Path) -> None:
    """Optional helper: generate a 3D tetrahedral or hexahedral mesh via Gmsh."""
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError(
            "gmsh is not installed (`pip install -e .[gmsh]`). "
            "Export a 3D `.msh` file from Gmsh or pass an existing file to `read_gmsh`."
        ) from exc

    # --- TODO: Replace with your 3D CAD / OCC geometry & volume/surface Physical Groups ---
    gmsh.initialize()
    try:
        gmsh.model.add("domain_3d")
        # Example 3D box with boundary face Physical Groups:
        # vol = gmsh.model.occ.addBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        # gmsh.model.occ.synchronize()
        # gmsh.model.addPhysicalGroup(3, [vol], tag=1, name="volume")
        # surfs = gmsh.model.getBoundary([(3, vol)], oriented=False)
        # ... assign Physical Groups for faces ("x0", "x1", "walls", etc.)
        # gmsh.model.mesh.generate(3)
        # msh_path.parent.mkdir(parents=True, exist_ok=True)
        # gmsh.write(str(msh_path))
        _ = msh_path
    finally:
        gmsh.finalize()


def main() -> None:
    """Template entry point for a 3D PETSc-backed AWKT simulation."""
    raise NotImplementedError(
        "04_3d_petsc_template.py is a commented starter template. "
        "Copy it and fill in the simulation steps below."
    )

    # =========================================================================
    # 1. Load 3D Mesh (tet4 / tet10 / hex8 / hex20)
    # =========================================================================
    # geom: Geometry = read_gmsh(Path("meshes/model_3d.msh"), spatial_dim=3)

    # =========================================================================
    # 2. Material Database
    # =========================================================================
    # mdb = MaterialDB()
    # mdb.define_material("block", k=120.0, rho=2700.0, cp=900.0, E=70e9, nu=0.33)

    # =========================================================================
    # 3. 3D Unknown Fields & DOF Manager
    # =========================================================================
    # Scalar 3D field (diffusion / potential):
    # dof_mgr = DOFManager(geom, [Field("T", n_components=1)])
    #
    # 3D vector field (solid elasticity displacement or 3D fluid velocity + pressure):
    # dof_mgr = DOFManager(geom, [Field("u", n_components=3)])
    # dof_mgr = DOFManager(geom, [Field("v", n_components=3), Field("p", n_components=1)])
    #
    # 3D H(curl) Whitney edge field (3D magnetostatics or RF microwaves):
    # dof_mgr = DOFManager(geom, [Field.edge("A")])

    # =========================================================================
    # 4. Weak Forms & Material Assignments
    # =========================================================================
    # wf_vol = DiffusionForm(field_name="T", domains=("volume",))
    # mdb.assign("volume", wf_vol, "block")
    # weak_forms = [wf_vol]

    # =========================================================================
    # 5. 3D Boundary Conditions
    # =========================================================================
    # bcs = [
    #     DirichletBC("T", boundaries=("x0",), value=300.0),
    #     DirichletBC("T", boundaries=("x1",), value=400.0),
    # ]

    # =========================================================================
    # 6. PETSc Krylov Backend & Solver
    # =========================================================================
    # asm = Assembler(geom, dof_mgr, mdb, weak_forms)
    #
    # Configure PETSc Krylov subspace (ksp_type) and preconditioner (pc_type):
    # - Symmetric positive definite (Poisson, elasticity): ksp_type="cg", pc_type="gamg" or "hypre" or "icc"
    # - Non-symmetric / saddle-point (Navier-Stokes, P1): ksp_type="gmres" or "bcgs", pc_type="ilu" or "asm"
    # backend = PETScBackend(
    #     ksp_type="cg",
    #     pc_type="gamg",
    #     rtol=1e-10,
    #     atol=1e-12,
    #     max_it=5000,
    # )
    #
    # Linear 3D solve:
    # sol = LinearStaticSolver(asm, backend=backend).solve(bcs=bcs)
    #
    # Or nonlinear 3D Newton-Raphson solve:
    # u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    # sol = NewtonRaphsonSolver(
    #     asm, backend=backend, max_iter=25, rtol=1e-8, line_search=True, verbose=True
    # ).solve(bcs=bcs, u0=u0)

    # =========================================================================
    # 7. ParaView 3D Export
    # =========================================================================
    # out_dir = Path("results/my_3d_petsc_case")
    # out_dir.mkdir(parents=True, exist_ok=True)
    # T_nodal = dof_mgr.extract_field(sol, "T")
    # write_vtu(out_dir / "solution_3d.vtu", geom, point_data={"temperature": T_nodal})


if __name__ == "__main__":
    main()
