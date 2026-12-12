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

"""Example: Coupled conduction, P1 participating-media radiation, and surface Stefan-Boltzmann cooling."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    MarshakRadiationBCForm,
    MaterialDB,
    NewtonRaphsonSolver,
    P1RadiationForm,
    ThermalRadiationBCForm,
    write_vtu,
)
from awkt.weak_forms.radiation import STEFAN_BOLTZMANN


def _build_unit_slab(nx: int = 24, ny: int = 8) -> Geometry:
    """Build 2D structured ``quad4`` hot participating slab ``[0, 1] x [0, 0.25]``."""
    xs, ys = np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 0.25, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Return node index ``(i, j)``."""
        return i * (ny + 1) + j

    elems = [[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)] for i in range(nx) for j in range(ny)]
    lines, ltags = [], []
    for j in range(ny):
        lines.extend([[nid(0, j), nid(0, j + 1)], [nid(nx, j), nid(nx, j + 1)]])
        ltags.extend([10, 11])
    for i in range(nx):
        lines.extend([[nid(i, 0), nid(i + 1, 0)], [nid(i, ny), nid(i + 1, ny)]])
        ltags.extend([12, 13])
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(elems, dtype=np.int64), np.ones(len(elems), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(ltags, dtype=np.int64)),
        ],
        physical_names={"slab": (1, 2), "hot_left": (10, 1), "rad_right": (11, 1), "bottom": (12, 1), "top": (13, 1)},
    )


def main() -> None:
    """Solve coupled conductive + P1 radiative + Stefan-Boltzmann cooling problem."""
    geom = _build_unit_slab()
    mdb = MaterialDB()
    mdb.define_material("ceramic", k=4.0, kappa=3.5, sigma_s=1.0, refractive_index=1.0, emissivity=0.85)

    diff_wf = DiffusionForm("T", domains=("slab",))
    p1_wf = P1RadiationForm("G", "T", domains=("slab",))
    rad_bc = ThermalRadiationBCForm("T", domains=("rad_right",), emissivity=0.85, t_inf=300.0)
    marshak_bc = MarshakRadiationBCForm("G", "T", domains=("hot_left", "rad_right", "bottom", "top"), emissivity=0.85)

    for wf in (diff_wf, p1_wf):
        mdb.assign("slab", wf, "ceramic")
    mdb.assign("rad_right", rad_bc, "ceramic")
    mdb.assign(("hot_left", "rad_right", "bottom", "top"), marshak_bc, "ceramic")

    dm = DOFManager(geom, [Field("T", 1), Field("G", 1)])
    asm = Assembler(geom, dm, mdb, [diff_wf, p1_wf, rad_bc, marshak_bc])

    u0 = np.zeros(dm.n_dofs)
    u0[dm.field_slices["T"]] = 800.0
    u0[dm.field_slices["G"]] = 4.0 * STEFAN_BOLTZMANN * 800.0 ** 4
    sol = NewtonRaphsonSolver(asm, rtol=1e-9, atol=1e-7, max_iter=25).solve(
        bcs=[DirichletBC("T", boundaries=("hot_left",), value=1200.0)],
        u0=u0,
    )

    T_nodal = dm.extract_field(sol, "T")
    G_nodal = dm.extract_field(sol, "G")
    print(f"Temperature range: [{T_nodal.min():.2f}, {T_nodal.max():.2f}] K")
    print(f"Incident rad G:    [{G_nodal.min():.2e}, {G_nodal.max():.2e}] W/m^2")

    out_file = Path("examples/results/radiation_cooled_block/radiation_cooled_block.vtu")
    write_vtu(out_file, geom, point_data={"temperature": T_nodal, "incident_radiation": G_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
