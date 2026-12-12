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

"""Example (Path A): 2D heated boiling pipe via EnthalpyTransportForm + CoolProp.

Problem setup
-------------
Domain:
    Same ``[0, 2.0] x [0, 0.1]`` m ``quad4`` pipe as ``pipe_convection_diffusion.py``.
Physics & CoolProp:
    Solves the steady enthalpy energy equation ``G . grad(h) - div(alpha_h(h) grad(h)) = 0``
    under a prescribed plug-flow mass flux ``G = rho * v = (10.0, 0.0)`` kg/(m^2*s)
    using a two-phase CoolProp ``Water`` material at ``P = 101325`` Pa.
Boundary conditions:
    - ``inlet`` (``x = 0``): subcooled water at ``T = 345 K`` (``h_in ~ 3.01e5`` J/kg).
    - ``top`` & ``bottom`` walls: sinusoidal heat flux ``q''(x) = q_0 * sin^2(pi * x / L)``
      with ``q_0 = 1.5e6`` W/m^2, driving subcooled liquid -> boiling -> superheated steam.

Exports ``temperature``, ``density``, ``quality``, ``phase`` (0=liquid, 1=boiling, 2=vapor),
and expansion-accelerated ``velocity = G / rho`` to
``examples/results/pipe_boiling_enthalpy/pipe_boiling_enthalpy.vtu``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    EnthalpyTransportForm,
    Field,
    MaterialDB,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    evaluate_boiling_diagnostics,
    write_vtu,
)
from examples.pipe_convection_diffusion import build_heated_pipe_mesh


def main() -> None:
    """Solve Path A enthalpy boiling pipe using CoolProp and export VTU diagnostics."""
    length = 2.0
    height = 0.1
    geom = build_heated_pipe_mesh(length=length, height=height)

    g_mean = 10.0  # kg / (m^2 * s)
    q_peak = 1.5e6  # W / m^2
    h_inlet = 3.01e5  # ~72 C subcooled liquid water at 1 atm

    mdb = MaterialDB()
    water_mat = mdb.add_coolprop_boiling_material(
        fluid="Water",
        name="water_boiling",
        enthalpy_field="h",
        pres_field=None,
        default_enthalpy=h_inlet,
        default_pressure=101325.0,
    )
    water_mat.properties["mass_flux"] = np.array([g_mean, 0.0], dtype=np.float64)

    energy_wf = EnthalpyTransportForm(
        enthalpy_field="h",
        domains=("fluid",),
        supg=True,
        min_diffusivity=1e-2,
    )
    mdb.assign("fluid", energy_wf, "water_boiling")

    def wall_heat_flux(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Sinusoidal inward wall heat flux [W/m^2]."""
        return q_peak * np.sin(np.pi * coords[..., 0] / length) ** 2

    wall_bc = NeumannFluxForm("h", domains=("bottom", "top"), flux=wall_heat_flux)

    dof_mgr = DOFManager(geom, [Field("h", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [energy_wf, wall_bc])

    bcs = [DirichletBC("h", boundaries=("inlet",), value=h_inlet)]
    u0 = np.full(dof_mgr.n_dofs, h_inlet, dtype=np.float64)
    solver = NewtonRaphsonSolver(asm, rtol=1e-8, atol=1e-6, max_iter=35, line_search=True)
    sol = solver.solve(bcs=bcs, u0=u0)

    h_nodal = dof_mgr.extract_field(sol, "h")
    diag = evaluate_boiling_diagnostics(water_mat, h_nodal)

    vel_nodal = np.column_stack((g_mean / np.maximum(diag["density"], 1e-6), np.zeros(geom.n_nodes)))

    print(f"Enthalpy range:    [{h_nodal.min():.3e}, {h_nodal.max():.3e}] J/kg")
    print(f"Temperature range: [{diag['temperature'].min():.2f}, {diag['temperature'].max():.2f}] K")
    print(f"Vapor quality:     [{diag['quality'].min():.3f}, {diag['quality'].max():.3f}]")
    print(f"Max steam speed:   {vel_nodal[:, 0].max():.3f} m/s")

    out_file = Path("examples/results/pipe_boiling_enthalpy/pipe_boiling_enthalpy.vtu")
    write_vtu(
        out_file,
        geom,
        point_data={
            "enthalpy": h_nodal,
            "velocity": vel_nodal,
            **diag,
        },
    )
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
