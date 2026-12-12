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

"""Example: 2D planar Pratt bridge truss using Timoshenko beam elements.

Problem setup
-------------
Geometry:
    Six-bay 2D planar Pratt truss spanning ``L = 12.0`` m (``6 x 2.0`` m bays) with
    height ``H = 2.0`` m:
    - ``chord_bottom``: bottom deck members carrying distributed downward traffic load
      ``q_y = -25.0`` kN/m (total vertical load ``300`` kN).
    - ``chord_top`` & ``web``: upper compression chord, verticals, and inward-sloping
      Pratt tension diagonals (subdivided 4 elements per member for moment visibility).
Boundary conditions:
    - ``support_pin`` at ``(0, 0)``: pinned (``u_x = u_y = 0``, ``theta_z`` free).
    - ``support_roller`` at ``(12, 0)``: roller (``u_y = 0``, ``u_x`` and ``theta_z`` free).

Exports ``displacement``, ``rotation_z``, ``axial_force``, ``axial_stress``,
``bending_moment``, and ``von_mises`` to
``examples/results/planar_truss_beam/planar_truss_beam.vtu``.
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
    TimoshenkoBeamForm,
    compute_beam_stresses,
    write_vtu,
)


def build_planar_pratt_truss(
    n_bays: int = 6, bay_length: float = 2.0, height: float = 2.0, elems_per_member: int = 4
) -> Geometry:
    """Build a 2D planar Pratt bridge truss ``line2`` mesh."""
    if n_bays % 2 != 0:
        raise ValueError("n_bays must be even for symmetric Pratt diagonal orientation.")

    coords_list: list[list[float]] = []
    node_map: dict[tuple[float, float], int] = {}

    def get_or_add(x: float, y: float) -> int:
        """Merge coincident joint coordinates."""
        key = (round(float(x), 9), round(float(y), 9))
        idx = node_map.get(key)
        if idx is None:
            idx = len(coords_list)
            coords_list.append([float(x), float(y)])
            node_map[key] = idx
        return idx

    elems: list[list[int]] = []
    tags: list[int] = []

    def add_member(p0: tuple[float, float], p1: tuple[float, float], tag: int) -> None:
        """Subdivide a straight truss member between ``p0`` and ``p1`` into ``line2`` segments."""
        ts = np.linspace(0.0, 1.0, elems_per_member + 1)
        prev = get_or_add(p0[0], p0[1])
        for t in ts[1:]:
            nxt = get_or_add(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
            elems.append([prev, nxt])
            tags.append(tag)
            prev = nxt

    # 1. Bottom chord (tag 1)
    for b in range(n_bays):
        add_member((b * bay_length, 0.0), ((b + 1) * bay_length, 0.0), tag=1)

    # 2. Top chord (tag 2)
    for b in range(n_bays):
        add_member((b * bay_length, height), ((b + 1) * bay_length, height), tag=2)

    # 3. Verticals and symmetric Pratt diagonals (tag 3)
    for k in range(n_bays + 1):
        add_member((k * bay_length, 0.0), (k * bay_length, height), tag=3)
    mid = n_bays // 2
    for b in range(n_bays):
        x0, x1 = b * bay_length, (b + 1) * bay_length
        if b < mid:
            add_member((x0, height), (x1, 0.0), tag=3)
        else:
            add_member((x0, 0.0), (x1, height), tag=3)

    pin_nid = get_or_add(0.0, 0.0)
    roller_nid = get_or_add(n_bays * bay_length, 0.0)
    pts = np.array([[pin_nid], [roller_nid]], dtype=np.int64)
    ptags = np.array([10, 11], dtype=np.int64)

    return Geometry(
        coords=np.array(coords_list, dtype=np.float64),
        blocks=[
            ElementBlock("line2", np.array(elems, dtype=np.int64), np.array(tags, dtype=np.int64)),
            ElementBlock("point", pts, ptags),
        ],
        physical_names={
            "chord_bottom": (1, 1),
            "chord_top": (2, 1),
            "web": (3, 1),
            "support_pin": (10, 0),
            "support_roller": (11, 0),
        },
    )


def main() -> None:
    """Solve planar steel Pratt truss under deck load and export internal forces & stresses."""
    geom = build_planar_pratt_truss(n_bays=6, bay_length=2.0, height=2.0, elems_per_member=4)

    E = 200.0e9
    nu = 0.3
    area = 2.5e-3  # 25 cm^2 structural steel RHS section
    I_z = 2.0e-6

    mdb = MaterialDB()
    mdb.define_material("deck_steel", E=E, nu=nu, distributed_load=[0.0, -25.0e3])
    mdb.define_material("frame_steel", E=E, nu=nu, distributed_load=[0.0, 0.0])

    beam_wf = TimoshenkoBeamForm(
        "u", domains=("chord_bottom", "chord_top", "web"), area=area, I_z=I_z, E=E, nu=nu
    )
    mdb.assign("chord_bottom", beam_wf, "deck_steel")
    mdb.assign("chord_top", beam_wf, "frame_steel")
    mdb.assign("web", beam_wf, "frame_steel")

    dm = DOFManager(geom, [Field("u", 3)])  # [u_x, u_y, theta_z]
    asm = Assembler(geom, dm, mdb, [beam_wf])

    bcs = [
        DirichletBC("u", boundaries=("support_pin",), value=0.0, components=(0, 1)),
        DirichletBC("u", boundaries=("support_roller",), value=0.0, components=(1,)),
    ]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)

    u = dm.extract_field(sol, "u")
    stresses = compute_beam_stresses(geom, dm, sol, mdb, beam_form=beam_wf, outer_fiber_dist=0.05)

    mid_sag_mm = float(-u[:, 1].min()) * 1e3
    n_max_kN = float(stresses["axial_force"].max()) / 1e3
    n_min_kN = float(stresses["axial_force"].min()) / 1e3
    print(f"Planar truss ({geom.n_nodes} nodes): midspan sag = {mid_sag_mm:.2f} mm")
    print(f"Axial force range: [{n_min_kN:.1f}, +{n_max_kN:.1f}] kN")
    print(f"Axial stress range: [{stresses['axial_stress'].min()/1e6:.1f}, +{stresses['axial_stress'].max()/1e6:.1f}] MPa")
    print(f"Max combined von Mises stress: {stresses['von_mises'].max()/1e6:.1f} MPa")

    out_file = Path("examples/results/planar_truss_beam/planar_truss_beam.vtu")
    write_vtu(
        out_file,
        geom,
        point_data={
            "displacement": u[:, :2],
            "rotation_z": u[:, 2],
            **stresses,
        },
    )
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
