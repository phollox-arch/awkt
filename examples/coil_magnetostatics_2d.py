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

"""Example: 2D magnetostatics with dual copper coils and a nonlinear saturating iron bar."""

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
    Magnetostatics2DForm,
    MaterialDB,
    NewtonRaphsonSolver,
    compute_magnetic_field_2d,
    write_vtu,
)
from awkt.weak_forms.em import MU0


def _build_coil_core_mesh(nx: int = 32, ny: int = 32) -> Geometry:
    """Build ``[-0.1, 0.1]^2`` m domain containing iron core and +/- current coil windows."""
    xs, ys = np.linspace(-0.1, 0.1, nx + 1), np.linspace(-0.1, 0.1, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Return structured grid node index ``(i, j)``."""
        return i * (ny + 1) + j

    elems, tags = [], []
    for i in range(nx):
        for j in range(ny):
            xc = 0.5 * (xs[i] + xs[i + 1])
            yc = 0.5 * (ys[j] + ys[j + 1])
            if abs(xc) <= 0.025 and abs(yc) <= 0.05:
                tag = 2  # Iron core
            elif 0.03 <= xc <= 0.055 and abs(yc) <= 0.035:
                tag = 3  # +J coil
            elif -0.055 <= xc <= -0.03 and abs(yc) <= 0.035:
                tag = 4  # -J return coil
            else:
                tag = 1  # Air
            elems.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
            tags.append(tag)

    lines = (
        [[nid(0, j), nid(0, j + 1)] for j in range(ny)]
        + [[nid(nx, j), nid(nx, j + 1)] for j in range(ny)]
        + [[nid(i, 0), nid(i + 1, 0)] for i in range(nx)]
        + [[nid(i, ny), nid(i + 1, ny)] for i in range(nx)]
    )
    ltags = np.full(len(lines), 10, dtype=np.int64)
    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(elems, dtype=np.int64), np.array(tags, dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), ltags),
        ],
        physical_names={"air": (1, 2), "iron_core": (2, 2), "coil_plus": (3, 2), "coil_minus": (4, 2), "farfield": (10, 1)},
    )


def main() -> None:
    """Solve nonlinear 2D magnetostatics for coils + saturating ferromagnetic core."""
    geom = _build_coil_core_mesh()
    mdb = MaterialDB()
    mdb.define_material("air", mu_r=1.0, J_z=0.0)
    mdb.define_material("coil_pos", mu_r=1.0, J_z=5.0e6)
    mdb.define_material("coil_neg", mu_r=1.0, J_z=-5.0e6)
    mdb.define_material("iron", mu_r=500.0, J_z=0.0)

    def iron_bh(B_mag: np.ndarray, _ctx):
        """Smooth Frohlich-like nonlinear B-H reluctivity for soft steel."""
        nu_0 = 1.0 / MU0
        nu_lin = nu_0 / 800.0
        # Saturation around ~1.6 T
        alpha = 0.08 * nu_0
        nu = nu_lin + alpha * (B_mag ** 4)
        dnu_dB = 4.0 * alpha * (B_mag ** 3)
        return nu, dnu_dB

    wf_air = Magnetostatics2DForm("Az", domains=("air", "coil_plus", "coil_minus"), name="mag_air")
    wf_iron = Magnetostatics2DForm("Az", domains=("iron_core",), reluctivity_fn=iron_bh, name="mag_iron")
    mdb.assign("air", wf_air, "air")
    mdb.assign("coil_plus", wf_air, "coil_pos")
    mdb.assign("coil_minus", wf_air, "coil_neg")
    mdb.assign("iron_core", wf_iron, "iron")

    dm = DOFManager(geom, [Field("Az", 1)])
    asm = Assembler(geom, dm, mdb, [wf_air, wf_iron])
    sol = NewtonRaphsonSolver(asm, rtol=1e-8, atol=1e-8, max_iter=20).solve(
        bcs=[DirichletBC("Az", boundaries=("farfield",), value=0.0)]
    )

    Az = dm.extract_field(sol, "Az")
    b_fields = compute_magnetic_field_2d(geom, dm, sol, field_name="Az")
    print(f"Max |A_z|: {np.abs(Az).max():.4e} Wb/m | Peak |B|: {b_fields['B_magnitude'].max():.3f} T")

    out_file = Path("examples/results/coil_magnetostatics_2d/coil_magnetostatics_2d.vtu")
    write_vtu(out_file, geom, point_data={"Az": Az, **b_fields})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
