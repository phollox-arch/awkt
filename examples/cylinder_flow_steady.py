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

"""Example: Steady 2D flow past an eccentric cylinder in a long channel (Re = 20).

Problem setup
-------------
Domain (inspired by the Schäfer-Turek 1996 2D cylinder benchmark):
    - Channel: ``[0, 2.2] x [0, 0.41]`` m (height ``H = 0.41`` m, long downstream wake).
    - Circular cylinder: diameter ``D = 0.1`` m (``R = 0.05`` m) centered slightly
      off-axis at ``(x_c, y_c) = (0.30, 0.19)`` m (centerline is ``0.205`` m).
Fluid:
    ``rho = 1.0`` kg/m^3, ``mu = 1e-3`` Pa*s. With parabolic inlet peak ``U_max = 0.3`` m/s
    (mean ``U_mean = 0.2`` m/s), the cylinder Reynolds number is ``Re_D = 20``,
    yielding a steady attached asymmetric wake behind the eccentric cylinder.
Boundary conditions:
    - ``inlet`` (``x = 0``): parabolic profile ``v_x(y) = 4 * U_max * y * (H - y) / H^2``.
    - ``walls`` (top/bottom) and ``cylinder``: no-slip ``v = (0, 0)``.
    - ``outlet`` (``x = 2.2``): ``p = 0`` Pa reference with traction-free velocity.

Requires ``gmsh`` to build the graded triangle mesh. Exports ``examples/results/cylinder_steady/cylinder_steady.vtu``.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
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
    read_gmsh,
    write_vtu,
)


def build_eccentric_cylinder_mesh(
    length: float = 2.2,
    height: float = 0.41,
    cx: float = 0.30,
    cy: float = 0.19,
    radius: float = 0.05,
    lc_cyl: float = 0.010,
    lc_wake: float = 0.020,
    lc_far: float = 0.040,
) -> Geometry:
    """Generate a graded 2D Gmsh triangle mesh around an eccentric cylinder in a channel."""
    try:
        import gmsh
    except ImportError as exc:
        system_gmsh = Path("/usr/share/gmsh/api/python")
        if system_gmsh.is_dir():
            import sys

            sys.path.append(str(system_gmsh))
            import gmsh  # type: ignore[no-redef]
        else:
            raise ImportError(
                "gmsh is required to build the cylinder channel mesh. Install it with `pip install gmsh`."
            ) from exc

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("eccentric_cylinder")
        rect = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, length, height)
        disk = gmsh.model.occ.addDisk(cx, cy, 0.0, radius, radius)
        out_dim_tags, _ = gmsh.model.occ.cut([(2, rect)], [(2, disk)])
        gmsh.model.occ.synchronize()

        surf_tags = [tag for dim, tag in out_dim_tags if dim == 2]
        gmsh.model.addPhysicalGroup(2, surf_tags, tag=1, name="fluid")

        inlet_tags, outlet_tags, wall_tags, cyl_tags = [], [], [], []
        for dim, tag in gmsh.model.getEntities(1):
            mx, my, _ = gmsh.model.occ.getCenterOfMass(dim, tag)
            if abs(mx) < 1e-6:
                inlet_tags.append(tag)
            elif abs(mx - length) < 1e-6:
                outlet_tags.append(tag)
            elif abs(my) < 1e-6 or abs(my - height) < 1e-6:
                wall_tags.append(tag)
            else:
                cyl_tags.append(tag)

        gmsh.model.addPhysicalGroup(1, inlet_tags, tag=10, name="inlet")
        gmsh.model.addPhysicalGroup(1, outlet_tags, tag=11, name="outlet")
        gmsh.model.addPhysicalGroup(1, wall_tags, tag=12, name="walls")
        gmsh.model.addPhysicalGroup(1, cyl_tags, tag=13, name="cylinder")

        # Refine near the cylinder and across the downstream wake strip
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", cyl_tags)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 80)

        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", lc_cyl)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", lc_far)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.04)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", 0.35)

        f_wake = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(f_wake, "VIn", lc_wake)
        gmsh.model.mesh.field.setNumber(f_wake, "VOut", lc_far)
        gmsh.model.mesh.field.setNumber(f_wake, "XMin", cx)
        gmsh.model.mesh.field.setNumber(f_wake, "XMax", length - 0.1)
        gmsh.model.mesh.field.setNumber(f_wake, "YMin", max(0.02, cy - 2.6 * radius))
        gmsh.model.mesh.field.setNumber(f_wake, "YMax", min(height - 0.02, cy + 2.6 * radius))
        gmsh.model.mesh.field.setNumber(f_wake, "Thickness", 0.08)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thresh, f_wake])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.model.mesh.generate(2)
        with tempfile.TemporaryDirectory() as tmpdir:
            msh_path = Path(tmpdir) / "cylinder.msh"
            gmsh.write(str(msh_path))
            return read_gmsh(msh_path)
    finally:
        gmsh.finalize()


def parabolic_inlet(u_max: float, height: float = 0.41):
    """Return a DirichletBC callable for a parabolic channel inflow ``(v_x(y), 0)``."""
    def _fn(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Evaluate parabolic profile ``4 * U_max * y * (H - y) / H^2``."""
        y = coords[:, 1]
        vx = 4.0 * u_max * y * (height - y) / (height * height)
        return np.column_stack((vx, np.zeros_like(y)))

    return _fn


def main() -> None:
    """Solve steady Re=20 eccentric-cylinder channel flow and export VTU output."""
    height = 0.41
    geom = build_eccentric_cylinder_mesh(height=height)
    n_tri = sum(blk.n_elements for _, blk in geom.get_blocks_by_dim(2))
    print(f"Cylinder mesh: {geom.n_nodes} nodes, {n_tri} tri3 elements")

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=1.0, mu=1e-3)

    ns = IncompressibleNavierStokesForm("v", "p", domains=("fluid",))
    mdb.assign("fluid", ns, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [ns])

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=parabolic_inlet(u_max=0.3, height=height)),
        DirichletBC("v", boundaries=("walls", "cylinder"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
    ]
    solver = NewtonRaphsonSolver(asm, rtol=1e-10, atol=1e-10, line_search=True)
    sol = solver.solve(bcs=bcs)

    v_nodal = dof_mgr.extract_field(sol, "v")
    p_nodal = dof_mgr.extract_field(sol, "p")
    print(f"Max speed: {np.linalg.norm(v_nodal, axis=1).max():.4f} m/s")
    print(f"Pressure range: [{p_nodal.min():.4f}, {p_nodal.max():.4f}] Pa")

    out_file = Path("examples/results/cylinder_steady/cylinder_steady.vtu")
    write_vtu(out_file, geom, point_data={"velocity": v_nodal, "pressure": p_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
