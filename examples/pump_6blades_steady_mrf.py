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

"""Example: Steady 2D 6-blade centrifugal pump using Multiple Reference Frames (MRF).

Problem setup
-------------
Geometry (conformal 2-zone Gmsh ``tri3`` mesh):
    - Central radial suction eye ``inlet`` at radius ``R_in = 0.03`` m.
    - Rotating ``rotor_zone`` annulus (``0.03 <= r <= 0.13`` m) containing 6 straight
      radial impeller blades (``r in [0.045, 0.115]`` m, thickness ``0.008`` m).
    - Stationary ``stator_zone`` volute casing (outer radius ``0.18`` m) exhausting
      through a tangential discharge diffuser to ``outlet`` at ``x = 0.32`` m.
Physics:
    - ``rotor_zone`` uses ``MRFNavierStokesForm`` (steady rotating frame in absolute
      velocity ``(v, p)`` at angular speed ``omega = 25.0`` rad/s counterclockwise).
    - ``stator_zone`` uses standard ``IncompressibleNavierStokesForm``.
    - Because both zones share continuous absolute ``(v, p)`` across the conformal
      ``r = 0.13`` m interface, no sliding-mesh interpolation is required at steady state.
Boundary conditions:
    - ``inlet`` (``r = 0.03`` m): radial suction inflow ``u_r = 0.15`` m/s.
    - ``blades``: rigid rotating wall velocity ``v = omega x r`` (via ``mrf_wf.frame_velocity``).
    - ``casing``: stationary no-slip walls ``v = (0, 0)``.
    - ``outlet`` (``x = 0.32`` m): ``p = 0`` Pa reference.

Requires ``gmsh`` to build the mesh. Exports ``examples/results/pump_6blades_steady_mrf/pump_6blades_steady_mrf.vtu``.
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
    MRFNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    read_gmsh,
    write_vtu,
)


def build_pump_6blades_mesh(
    r_in: float = 0.03,
    r_blade_in: float = 0.045,
    r_blade_out: float = 0.115,
    blade_thickness: float = 0.008,
    n_blades: int = 6,
    r_mrf: float = 0.13,
    r_casing: float = 0.18,
    x_outlet: float = 0.32,
    lc_blade: float = 0.004,
    lc_outer: float = 0.010,
) -> Geometry:
    """Build a conformal 2-zone Gmsh ``tri3`` mesh for a 6-blade 2D centrifugal pump."""
    try:
        import gmsh
    except ImportError as exc:
        raise ImportError("This example requires 'gmsh' (pip install gmsh).") from exc

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("pump_6blades_mrf")
        occ = gmsh.model.occ

        # Stator volute disk + tangential top discharge nozzle
        volute_disk = occ.addDisk(0.0, 0.0, 0.0, r_casing, r_casing)
        nozzle_y0 = 0.10
        nozzle_h = r_casing - nozzle_y0
        nozzle_rect = occ.addRectangle(0.0, nozzle_y0, 0.0, x_outlet, nozzle_h)
        outer_shell, _ = occ.fuse([(2, volute_disk)], [(2, nozzle_rect)])

        # Subtract central suction eye
        eye_disk = occ.addDisk(0.0, 0.0, 0.0, r_in, r_in)
        chamber, _ = occ.cut(outer_shell, [(2, eye_disk)])

        # Subtract 6 straight radial blades
        blade_tools = []
        blade_len = r_blade_out - r_blade_in
        for k in range(n_blades):
            theta = 2.0 * np.pi * k / n_blades
            rect = occ.addRectangle(r_blade_in, -0.5 * blade_thickness, 0.0, blade_len, blade_thickness)
            occ.rotate([(2, rect)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, theta)
            blade_tools.append((2, rect))
        fluid_domain, _ = occ.cut(chamber, blade_tools)

        # Conformal split into rotating MRF disk (r <= r_mrf) and static volute
        mrf_disk = occ.addDisk(0.0, 0.0, 0.0, r_mrf, r_mrf)
        frags, _ = occ.fragment(fluid_domain, [(2, mrf_disk)])
        occ.synchronize()

        rotor_surfs = []
        stator_surfs = []
        for dim, tag in frags:
            if dim != 2:
                continue
            cx, cy, _ = occ.getCenterOfMass(2, tag)
            r_c = float(np.hypot(cx, cy))
            # Check bounding box: mrf_disk stays strictly inside |x|,|y| <= r_mrf + tol
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(2, tag)
            if max(abs(xmin), abs(xmax), abs(ymin), abs(ymax)) <= r_mrf + 1e-3 and r_c < r_mrf:
                rotor_surfs.append(tag)
            else:
                stator_surfs.append(tag)

        # Remove spurious inner disk fragment inside r < r_in if OCC fragment recreated it
        rotor_surfs_clean = []
        for tag in rotor_surfs:
            _, ymin, _, _, ymax, _ = gmsh.model.getBoundingBox(2, tag)
            if abs(ymax - ymin) > 1.5 * r_mrf:
                rotor_surfs_clean.append(tag)
        rotor_surfs = rotor_surfs_clean

        if not rotor_surfs or not stator_surfs:
            raise RuntimeError("Failed to partition pump mesh into rotor and stator surfaces.")

        gmsh.model.addPhysicalGroup(2, rotor_surfs, tag=1)
        gmsh.model.setPhysicalName(2, 1, "rotor_zone")
        gmsh.model.addPhysicalGroup(2, stator_surfs, tag=2)
        gmsh.model.setPhysicalName(2, 2, "stator_zone")

        # Classify exterior 1D boundary curves (excluding internal conformal interface)
        all_surfs = set(rotor_surfs + stator_surfs)
        inlet_curves, blade_curves, casing_curves, outlet_curves = [], [], [], []
        for _dim, ctag in gmsh.model.getEntities(1):
            up_surfs, _ = gmsh.model.getAdjacencies(1, ctag)
            # Keep only true external boundary edges (adjacent to 1 active fluid surface)
            adj = [s for s in up_surfs if s in all_surfs]
            if len(adj) != 1:
                continue
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, ctag)
            cx, cy, _ = occ.getCenterOfMass(1, ctag)
            r_curve = float(np.hypot(cx, cy))
            if abs(xmin - x_outlet) < 1e-4 and abs(xmax - x_outlet) < 1e-4:
                outlet_curves.append(ctag)
            elif max(abs(xmin), abs(xmax), abs(ymin), abs(ymax)) <= r_in + 1e-4:
                inlet_curves.append(ctag)
            elif r_curve < r_mrf - 1e-3 and max(abs(xmin), abs(xmax), abs(ymin), abs(ymax)) < r_mrf - 1e-3:
                blade_curves.append(ctag)
            else:
                casing_curves.append(ctag)

        gmsh.model.addPhysicalGroup(1, inlet_curves, tag=10)
        gmsh.model.setPhysicalName(1, 10, "inlet")
        gmsh.model.addPhysicalGroup(1, blade_curves, tag=11)
        gmsh.model.setPhysicalName(1, 11, "blades")
        gmsh.model.addPhysicalGroup(1, casing_curves, tag=12)
        gmsh.model.setPhysicalName(1, 12, "casing")
        gmsh.model.addPhysicalGroup(1, outlet_curves, tag=13)
        gmsh.model.setPhysicalName(1, 13, "outlet")

        # Local refinement near blades & suction eye, coarser in outer volute
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", blade_curves + inlet_curves)
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", lc_blade)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", lc_outer)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.005)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", 0.05)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.model.mesh.generate(2)
        with tempfile.TemporaryDirectory() as tmpdir:
            msh_path = Path(tmpdir) / "pump_6blades_mrf.msh"
            gmsh.write(str(msh_path))
            return read_gmsh(msh_path)
    finally:
        gmsh.finalize()


def main() -> None:
    """Solve steady 2D 6-blade centrifugal pump with MRF rotor and static volute."""
    r_in = 0.03
    u_rad_in = 0.15
    omega = 25.0  # rad/s counterclockwise (blade tip speed ~2.875 m/s, Re_tip ~132)
    rho = 1.0
    mu = 0.005

    geom = build_pump_6blades_mesh(r_in=r_in)

    mdb = MaterialDB()
    mdb.define_material("pump_fluid", rho=rho, mu=mu)

    rotor_wf = MRFNavierStokesForm(
        "v",
        "p",
        domains=("rotor_zone",),
        angular_velocity=omega,
        center=(0.0, 0.0),
        mu=mu,
    )
    stator_wf = IncompressibleNavierStokesForm("v", "p", domains=("stator_zone",), mu=mu)
    mdb.assign("rotor_zone", rotor_wf, "pump_fluid")
    mdb.assign("stator_zone", stator_wf, "pump_fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [rotor_wf, stator_wf])

    def radial_inlet(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        """Radial outward inflow across central suction eye."""
        _ = time
        r = np.maximum(np.hypot(coords[:, 0], coords[:, 1]), 1e-12)
        return np.column_stack((u_rad_in * coords[:, 0] / r, u_rad_in * coords[:, 1] / r))

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=radial_inlet),
        DirichletBC("v", boundaries=("blades",), value=rotor_wf.frame_velocity),
        DirichletBC("v", boundaries=("casing",), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
    ]

    solver = NewtonRaphsonSolver(asm, rtol=1e-8, atol=1e-8, max_iter=30, line_search=True)
    sol = solver.solve(bcs=bcs)

    v_nodal = dof_mgr.extract_field(sol, "v")
    p_nodal = dof_mgr.extract_field(sol, "p")

    inlet_nodes = geom.get_nodes_by_tags(("inlet",), ref_dim=1)
    outlet_nodes = geom.get_nodes_by_tags(("outlet",), ref_dim=1)
    p_in_mean = float(p_nodal[inlet_nodes].mean())
    p_out_mean = float(p_nodal[outlet_nodes].mean())
    print(f"Steady 6-blade pump mesh: {geom.n_nodes} nodes")
    print(f"Inlet mean p:  {p_in_mean:.4f} Pa, Outlet mean p: {p_out_mean:.4f} Pa")
    print(f"Pump head dP:  {p_out_mean - p_in_mean:.4f} Pa")
    print(f"Max speed |v|: {np.linalg.norm(v_nodal, axis=1).max():.4f} m/s")

    out_file = Path("examples/results/pump_6blades_steady_mrf/pump_6blades_steady_mrf.vtu")
    write_vtu(
        out_file,
        geom,
        point_data={
            "velocity": v_nodal,
            "pressure": p_nodal,
            "speed": np.linalg.norm(v_nodal, axis=1),
        },
    )
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
