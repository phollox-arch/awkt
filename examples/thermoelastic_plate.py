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

"""Example: Monolithic coupled thermo-elasticity on a two-material plate with Robin BCs."""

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
    MaterialDB,
    NewtonRaphsonSolver,
    RobinBCForm,
    ThermoElasticityForm,
    write_vtu,
)


def build_two_domain_plate(nx: int = 16, ny: int = 8) -> Geometry:
    """Create a 2D [0, 2] x [0, 1] quad4 mesh split into 'left_steel' and 'right_alum'."""
    xs = np.linspace(0.0, 2.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Map structured grid indices (i, j) to a global node ID."""
        return i * (ny + 1) + j

    quads = []
    tags = []
    for i in range(nx):
        for j in range(ny):
            quads.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
            tags.append(1 if i < nx // 2 else 2)

    lines = []
    btags = []
    # x = 0 (tag 10: 'left'), x = 2 (tag 11: 'right'), y = 0 (tag 12: 'bottom'), y = 1 (tag 13: 'top')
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
            ElementBlock("quad4", np.array(quads, dtype=np.int64), np.array(tags, dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names={
            "left_steel": (1, 2),
            "right_alum": (2, 2),
            "left": (10, 1),
            "right": (11, 1),
            "bottom": (12, 1),
            "top": (13, 1),
        },
    )


def main() -> None:
    """Run the coupled thermo-elastic plate example and export results to VTU."""
    geom = build_two_domain_plate()

    # Materials are bound to (domain, weak_form), never to Geometry directly.
    mdb = MaterialDB()
    mdb.define_material(
        "steel",
        E=210e9,
        nu=0.3,
        alpha=1.2e-5,
        T_ref=300.0,
        k=lambda T: 45.0 + 0.02 * (T - 300.0),
        Q=0.0,
    )
    mdb.define_material(
        "aluminum",
        E=70e9,
        nu=0.33,
        alpha=2.3e-5,
        T_ref=300.0,
        k=200.0,
        Q=5e5,
    )

    thermo_mech = ThermoElasticityForm(
        disp_field="u",
        temp_field="T",
        domains=("left_steel", "right_alum"),
        name="thermo_elasticity",
        plane_stress=True,
    )
    convection_bc = RobinBCForm(
        field_name="T",
        domains=("right", "top"),
        h=500.0,
        u_inf=300.0,
        name="convection_bc",
    )

    mdb.assign("left_steel", thermo_mech, "steel")
    mdb.assign("right_alum", thermo_mech, "aluminum")

    dof_mgr = DOFManager(geom, [Field("u", n_components=2), Field("T", n_components=1)])
    assembler = Assembler(geom, dof_mgr, mdb, [thermo_mech, convection_bc])

    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0, 1)),
        DirichletBC("T", boundaries=("left",), value=350.0),
    ]

    u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    u0[dof_mgr.field_slices["T"]] = 300.0

    solver = NewtonRaphsonSolver(assembler, rtol=1e-9, atol=1e-9)
    sol = solver.solve(bcs=bcs, u0=u0)

    u_nodal = dof_mgr.extract_field(sol, "u")
    T_nodal = dof_mgr.extract_field(sol, "T")
    print(f"Converged in {solver.last_info.iterations} Newton iterations.")
    print(f"T range: [{T_nodal.min():.2f}, {T_nodal.max():.2f}] K")
    print(f"Max displacement magnitude: {np.linalg.norm(u_nodal, axis=1).max():.4e} m")

    out_file = Path("examples/thermoelastic_plate.vtu")
    write_vtu(out_file, geom, point_data={"displacement": u_nodal, "temperature": T_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
