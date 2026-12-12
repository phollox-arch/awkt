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

"""Example: Single-phase 2D heated pipe via ConvectionDiffusionForm (no phase change).

Problem setup
-------------
Domain:
    Straight 2D rectangular pipe ``[0, 2.0] x [0, 0.1]`` m discretized with a
    structured ``quad4`` mesh (shared by ``pipe_boiling_enthalpy.py`` and
    ``pipe_boiling_coupled.py``).
Fluid:
    Liquid water (from ``MaterialDB.with_defaults(["water"])``) with constant
    properties and prescribed parabolic Poiseuille velocity ``v_x(y)``.
Boundary conditions:
    - ``inlet`` (``x = 0``): uniform subcooled inlet temperature ``T = 300.0`` K.
    - ``top`` & ``bottom`` walls: sinusoidal heat flux ``q''(x) = q_0 * sin^2(pi * x / L)``
      with ``q_0 = 4.0e3`` W/m^2 (moderate heating; fluid stays subcooled liquid).
    - ``outlet`` (``x = 2.0``): natural convective outflow (zero conductive flux).

Note on scaling:
    ``ConvectionDiffusionForm`` assembles ``-div(k_eff grad(T)) + v . grad(T) = 0``,
    so dividing thermal conductivity and wall heat flux by ``rho * cp`` puts the
    steady single-phase energy balance in exact physical units.

Exports ``examples/results/pipe_convection_diffusion/pipe_convection_diffusion.vtu``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    ConvectionDiffusionForm,
    DOFManager,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    LinearStaticSolver,
    MaterialDB,
    NeumannFluxForm,
    write_vtu,
)


def build_heated_pipe_mesh(
    length: float = 2.0,
    height: float = 0.1,
    nx: int = 80,
    ny: int = 12,
) -> Geometry:
    """Create a structured ``[0, length] x [0, height]`` ``quad4`` mesh for a 2D pipe."""
    xs = np.linspace(0.0, length, nx + 1)
    ys = np.linspace(0.0, height, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel()))

    def nid(i: int, j: int) -> int:
        """Map grid indices ``(i, j)`` to global node ID."""
        return i * (ny + 1) + j

    quads = [
        [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
        for i in range(nx)
        for j in range(ny)
    ]
    lines = []
    btags = []
    for j in range(ny):
        lines.append([nid(0, j), nid(0, j + 1)])
        btags.append(10)  # inlet
        lines.append([nid(nx, j), nid(nx, j + 1)])
        btags.append(11)  # outlet
    for i in range(nx):
        lines.append([nid(i, 0), nid(i + 1, 0)])
        btags.append(12)  # bottom
        lines.append([nid(i, ny), nid(i + 1, ny)])
        btags.append(13)  # top

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(quads, dtype=np.int64), np.ones(len(quads), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names={"fluid": (1, 2), "inlet": (10, 1), "outlet": (11, 1), "bottom": (12, 1), "top": (13, 1)},
    )


def main() -> None:
    """Solve single-phase heated pipe convection-diffusion and export VTU."""
    length = 2.0
    height = 0.1
    geom = build_heated_pipe_mesh(length=length, height=height)

    defaults = MaterialDB.with_defaults(["water"]).get_material("water")
    rho = float(defaults.properties["rho"])
    cp = float(defaults.properties["cp"])
    k = float(defaults.properties["k"])
    alpha_th = k / (rho * cp)

    u_mean = 0.02  # m/s
    u_max = 1.5 * u_mean
    q_peak = 4.0e3  # W/m^2 (keeps water strictly subcooled < 373 K)

    mdb = MaterialDB()
    mdb.define_material(
        "water_thermal",
        k=alpha_th,
        v=lambda coords, t=0.0: np.stack(
            (4.0 * u_max * coords[..., 1] * (height - coords[..., 1]) / (height * height), np.zeros_like(coords[..., 1])),
            axis=-1,
        ),
        Q=0.0,
    )

    conv_diff = ConvectionDiffusionForm("T", domains=("fluid",), supg=True)
    mdb.assign("fluid", conv_diff, "water_thermal")

    def wall_heat_flux(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Sinusoidal inward wall heat flux divided by ``rho * cp``."""
        x = coords[..., 0]
        return (q_peak * np.sin(np.pi * x / length) ** 2) / (rho * cp)

    wall_bc = NeumannFluxForm("T", domains=("bottom", "top"), flux=wall_heat_flux)

    dof_mgr = DOFManager(geom, [Field("T", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [conv_diff, wall_bc])

    bcs = [DirichletBC("T", boundaries=("inlet",), value=300.0)]
    sol = LinearStaticSolver(asm).solve(bcs=bcs)
    T_nodal = dof_mgr.extract_field(sol, "T")
    print(f"Single-phase pipe T range: [{T_nodal.min():.2f}, {T_nodal.max():.2f}] K")

    out_file = Path("examples/results/pipe_convection_diffusion/pipe_convection_diffusion.vtu")
    write_vtu(out_file, geom, point_data={"temperature": T_nodal})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
