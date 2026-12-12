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

"""Example: Crane lifting of a heavy hemispherical steel dome (3 vs. 5 anchors).

Engineering motivation
----------------------
A 20 m diameter (``R = 10.0`` m), ``12`` mm thick S235 steel hemispherical roof dome
(``sigma_y = 235`` MPa, carrying self-weight plus ``16.5`` kN/m^2 insulated cladding
dead load = ``17.5`` kN/m^2 total surface gravity load) is hoisted by crane cables:

1. **``rim_3`` (3 anchors at base rim, phi = 90 deg)**: Long 120-degree unsupported
   rim spans concentrate bending and membrane reactions near the 3 lugs, pushing
   peak outer-fiber von Mises stress dangerously close to yield (~232 MPa, SF ~ 1.01).
2. **``rim_5`` (5 anchors at base rim, phi = 90 deg)**: Adding two lifting cables
   reduces both lug reaction force and circumferential span (72 deg), cutting peak
   stress nearly in half (~129 MPa, SF ~ 1.82).
3. **``ring_3`` (moving 3 anchors inward to phi = 67.5 deg)**: Relocating lugs away
   from the free rim onto a mid-latitude lifting ring reduces edge bending (~122 MPa).
4. **``ring_5`` (5 anchors on mid-latitude ring, phi = 67.5 deg)**: Optimal lift layout
   keeping peak stress well below yield (~68 MPa, SF > 3.4) with minimal sag.

Exports VTU files for each configuration under ``examples/results/dome_crane_lift_shell/``.
"""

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
    LinearStaticSolver,
    MaterialDB,
    MindlinShellForm,
    compute_shell_stress,
    write_vtu,
)


def build_hemisphere_dome_mesh(
    radius: float = 10.0,
    n_rings: int = 12,
    n_circ: int = 60,
    inner_ring_idx: int = 9,
) -> Geometry:
    """Build a pure ``tri3`` 3D hemispherical shell with 3- and 5-point crane lug sets.

    Requires ``n_circ`` divisible by both 3 and 5 (default 60) so 3-lug (120 deg)
    and 5-lug (72 deg) crane patterns land on exact mesh vertices.
    """
    if n_circ % 15 != 0:
        raise ValueError("n_circ must be divisible by 15 (lcm(3, 5)) so 3 and 5 anchors align cleanly.")

    phis = np.linspace(0.0, 0.5 * np.pi, n_rings + 1)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    pts_list = [[0.0, 0.0, radius]]
    for i in range(1, n_rings + 1):
        sp, cp = float(np.sin(phis[i])), float(np.cos(phis[i]))
        for j in range(n_circ):
            pts_list.append([radius * sp * np.cos(thetas[j]), radius * sp * np.sin(thetas[j]), radius * cp])
    coords = np.array(pts_list, dtype=np.float64)

    def ring_nid(i: int, j: int) -> int:
        """Return vertex ID on latitude ring ``i`` and azimuth index ``j``."""
        return 1 + (i - 1) * n_circ + (j % n_circ)

    tris = []
    for j in range(n_circ):
        tris.append([0, ring_nid(1, j), ring_nid(1, j + 1)])
    for i in range(1, n_rings):
        for j in range(n_circ):
            a, b = ring_nid(i, j), ring_nid(i, j + 1)
            c, d = ring_nid(i + 1, j + 1), ring_nid(i + 1, j)
            tris.append([a, d, c])
            tris.append([a, c, b])

    rim_3 = np.array([[ring_nid(n_rings, k * (n_circ // 3))] for k in range(3)], dtype=np.int64)
    rim_5 = np.array([[ring_nid(n_rings, k * (n_circ // 5))] for k in range(5)], dtype=np.int64)
    ring_3 = np.array([[ring_nid(inner_ring_idx, k * (n_circ // 3))] for k in range(3)], dtype=np.int64)
    ring_5 = np.array([[ring_nid(inner_ring_idx, k * (n_circ // 5))] for k in range(5)], dtype=np.int64)

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("tri3", np.array(tris, dtype=np.int64), np.ones(len(tris), dtype=np.int64)),
            ElementBlock("point", rim_3, np.full(3, 10, dtype=np.int64)),
            ElementBlock("point", rim_5, np.full(5, 11, dtype=np.int64)),
            ElementBlock("point", ring_3, np.full(3, 12, dtype=np.int64)),
            ElementBlock("point", ring_5, np.full(5, 13, dtype=np.int64)),
        ],
        physical_names={"dome": (1, 2), "rim_3": (10, 0), "rim_5": (11, 0), "ring_3": (12, 0), "ring_5": (13, 0)},
    )


def main() -> None:
    """Compare crane lifting stresses across 3 vs. 5 anchors and rim vs. mid-ring locations."""
    radius = 10.0
    thickness = 0.012
    E_steel = 200.0e9
    nu_steel = 0.3
    sigma_yield = 235.0e6  # S235 structural steel
    surface_weight = 17500.0  # N/m^2 (shell self-weight + clad/insulation load)

    geom = build_hemisphere_dome_mesh(radius=radius, n_rings=12, n_circ=60, inner_ring_idx=9)

    mdb = MaterialDB()
    mdb.define_material(
        "dome_steel",
        E=E_steel,
        nu=nu_steel,
        thickness=thickness,
        surface_load=[0.0, 0.0, -surface_weight],
    )
    shell_wf = MindlinShellForm("u", domains=("dome",), thickness=thickness, E=E_steel, nu=nu_steel)
    mdb.assign("dome", shell_wf, "dome_steel")

    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [shell_wf])
    solver = LinearStaticSolver(asm)

    out_dir = Path("examples/results/dome_crane_lift_shell")
    cases = (
        ("rim_3", "3 anchors @ rim (phi=90 deg)   "),
        ("rim_5", "5 anchors @ rim (phi=90 deg)   "),
        ("ring_3", "3 anchors @ ring (phi=67.5 deg)"),
        ("ring_5", "5 anchors @ ring (phi=67.5 deg)"),
    )
    print(f"Hemispherical dome crane-lift study (R={radius:.1f} m, t={thickness*1e3:.0f} mm, S235 sigma_y=235 MPa):")
    for tag, label in cases:
        # Pinned crane shackle constraints: translations (u_x, u_y, u_z) = 0, rotations free
        sol = solver.solve(bcs=[DirichletBC("u", boundaries=(tag,), value=0.0, components=(0, 1, 2))])
        u = dm.extract_field(sol, "u")
        stress = compute_shell_stress(geom, dm, sol, mdb, shell_form=shell_wf)
        vm = stress["von_mises"]
        max_vm = float(vm.max())
        sf = sigma_yield / max_vm
        max_sag_mm = float(np.abs(u[:, 2]).max()) * 1e3
        print(f"  {label}: peak_vm = {max_vm / 1e6:6.2f} MPa | SF = {sf:.2f} | max_sag = {max_sag_mm:5.2f} mm")

        out_path = out_dir / f"dome_{tag}.vtu"
        write_vtu(
            out_path,
            geom,
            point_data={
                "displacement": u[:, :3],
                "rotation": u[:, 3:6],
                "membrane_stress": stress["membrane_stress"],
                "von_mises": vm,
                "yield_utilization": vm / sigma_yield,
            },
        )
    print(f"Wrote VTU files to {out_dir}")


if __name__ == "__main__":
    main()
