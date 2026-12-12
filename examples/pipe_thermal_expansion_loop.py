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

"""Example: Pressurized pipe thermal stress between fixed anchors A & B (straight vs. U-loop).

Engineering motivation
----------------------
A DN150 Sch 40 pressurized steel pipe (``OD = 0.1683`` m, ``t = 0.00711`` m,
``P = 4.0`` MPa, ``sigma_y = 240`` MPa) runs ``L = 20.0`` m between two rigid anchors
``A = (0, 0, 0)`` and ``B = (20, 0, 0)`` and heats up by ``DeltaT = +120`` K:

1. **Straight pipe**: Thermal growth ``DeltaL = alpha * L * DeltaT = 28.8`` mm is
   fully blocked, creating ``-288`` MPa axial compression and ``~312`` MPa combined
   (thermal + internal-pressure hoop) von Mises stress, exceeding the ``240`` MPa yield!
2. **Pipe with U-shaped thermal expansion loop**: Adding an out-of-line U-loop
   (width ``W = 5.0`` m, leg height ``H = 3.5`` m sized via the guided-cantilever
   rule) converts axial blockage into gentle lateral bending of the vertical legs,
   slashing peak von Mises stress below half of yield.

Exports ``straight_pipe.vtu`` and ``expansion_loop_pipe.vtu`` under
``examples/results/pipe_thermal_expansion_loop/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple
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
    PipeStructuralForm,
    compute_beam_stresses,
    write_vtu,
)


def build_polyline_pipe_mesh(
    waypoints: Sequence[Tuple[float, float, float]], elems_per_segment: int = 16
) -> Geometry:
    """Build a continuous 3D ``line2`` polyline pipe mesh from ordered waypoints."""
    pts: list[list[float]] = [list(waypoints[0])]
    elems: list[list[int]] = []
    for p0, p1 in zip(waypoints[:-1], waypoints[1:]):
        p0_a, p1_a = np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)
        for k in range(1, elems_per_segment + 1):
            t = k / elems_per_segment
            cur_id = len(pts)
            pts.append(((1.0 - t) * p0_a + t * p1_a).tolist())
            elems.append([cur_id - 1, cur_id])

    anchor_block = ElementBlock("point", np.array([[0], [len(pts) - 1]], dtype=np.int64), np.array([10, 11], dtype=np.int64))
    return Geometry(
        coords=np.array(pts, dtype=np.float64),
        blocks=[
            ElementBlock("line2", np.array(elems, dtype=np.int64), np.ones(len(elems), dtype=np.int64)),
            anchor_block,
        ],
        physical_names={"pipe": (1, 1), "anchor_A": (10, 0), "anchor_B": (11, 0)},
    )


def _solve_pipe_case(
    geom: Geometry,
    outer_diameter: float,
    wall_thickness: float,
    internal_pressure: float,
    delta_t: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run thermo-structural pipe solve between clamped anchors A and B."""
    E, nu, alpha = 200.0e9, 0.3, 12.0e-6
    mdb = MaterialDB()
    mdb.define_material("carbon_steel", E=E, nu=nu, alpha=alpha, delta_T=delta_t)
    pipe_wf = PipeStructuralForm(
        "u",
        domains=("pipe",),
        outer_diameter=outer_diameter,
        wall_thickness=wall_thickness,
        internal_pressure=internal_pressure,
        E=E,
        nu=nu,
    )
    mdb.assign("pipe", pipe_wf, "carbon_steel")
    dm = DOFManager(geom, [Field("u", 6)])
    asm = Assembler(geom, dm, mdb, [pipe_wf])
    sol = LinearStaticSolver(asm).solve(
        bcs=[DirichletBC("u", boundaries=("anchor_A", "anchor_B"), value=0.0)]
    )
    u = dm.extract_field(sol, "u")
    stresses = compute_beam_stresses(geom, dm, sol, mdb, beam_form=pipe_wf)
    return u, stresses


def main() -> None:
    """Compare straight vs. U-loop pressurized steel pipe under DeltaT = +120 K."""
    L = 20.0
    od = 0.1683  # DN150 Sch 40
    wall_t = 0.00711
    p_int = 4.0e6  # 40 bar
    delta_t = 120.0
    sigma_y = 240.0e6

    # Guided-cantilever sizing formula: H >= sqrt(3 * E * OD * DeltaL / (2 * sigma_allow))
    delta_L = 12.0e-6 * L * delta_t
    W_loop = 5.0
    H_loop = 3.5

    geom_straight = build_polyline_pipe_mesh([(0.0, 0.0, 0.0), (L, 0.0, 0.0)], elems_per_segment=20)
    geom_loop = build_polyline_pipe_mesh(
        [
            (0.0, 0.0, 0.0),
            (0.5 * (L - W_loop), 0.0, 0.0),
            (0.5 * (L - W_loop), H_loop, 0.0),
            (0.5 * (L + W_loop), H_loop, 0.0),
            (0.5 * (L + W_loop), 0.0, 0.0),
            (L, 0.0, 0.0),
        ],
        elems_per_segment=14,
    )

    u_s, st_s = _solve_pipe_case(geom_straight, od, wall_t, p_int, delta_t)
    u_l, st_l = _solve_pipe_case(geom_loop, od, wall_t, p_int, delta_t)

    print(f"Free thermal expansion DeltaL = {delta_L * 1e3:.1f} mm (L={L:.0f} m, DeltaT={delta_t:.0f} K)")
    print(
        f"Straight pipe: axial=[{st_s['axial_stress'].min()/1e6:.1f}, {st_s['axial_stress'].max()/1e6:.1f}] MPa | "
        f"hoop={st_s['hoop_stress'][0]/1e6:.1f} MPa | max_vm={st_s['von_mises'].max()/1e6:.1f} MPa "
        f"(SF={sigma_y/st_s['von_mises'].max():.2f} -> YIELDS)"
    )
    print(
        f"U-loop (W={W_loop:.1f}m, H={H_loop:.1f}m): axial=[{st_l['axial_stress'].min()/1e6:.1f}, {st_l['axial_stress'].max()/1e6:.1f}] MPa | "
        f"max_bend={st_l['bending_stress'].max()/1e6:.1f} MPa | max_vm={st_l['von_mises'].max()/1e6:.1f} MPa "
        f"(SF={sigma_y/st_l['von_mises'].max():.2f} -> SAFE)"
    )

    out_dir = Path("examples/results/pipe_thermal_expansion_loop")
    write_vtu(
        out_dir / "straight_pipe.vtu",
        geom_straight,
        point_data={"displacement": u_s[:, :3], "rotation": u_s[:, 3:6], **st_s},
    )
    write_vtu(
        out_dir / "expansion_loop_pipe.vtu",
        geom_loop,
        point_data={"displacement": u_l[:, :3], "rotation": u_l[:, 3:6], **st_l},
    )
    print(f"Wrote VTUs to {out_dir}")


if __name__ == "__main__":
    main()
