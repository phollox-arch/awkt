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

"""Example (Path B): Coupled 2D low-Mach boiling pipe via LowMachBoilingFlowForm + CoolProp.

Problem setup
-------------
Domain:
    Same ``[0, 2.0] x [0, 0.1]`` m ``quad4`` pipe as ``pipe_convection_diffusion.py``.
Physics & CoolProp:
    Solves the fully coupled variable-density system for ``(v, p, h)``:
      - ``rho(h, p) * (v . grad) v + grad(p) - div(2 * mu(h, p) * eps(v)) = 0``
      - ``div(rho(h, p) * v) = 0``
      - ``rho(h, p) * (v . grad(h)) - div(alpha_h(h, p) * grad(h)) = 0``
    capturing thermal/boiling density expansion and fluid acceleration along the pipe.
Boundary conditions:
    - ``inlet`` (``x = 0``): subcooled liquid parabolic inflow (``U_mean = 0.015`` m/s,
      ``h_in = 4.05e5`` J/kg, ~96.7 C at 1 atm).
    - ``top`` & ``bottom`` walls: no-slip ``v = (0, 0)`` and sinusoidal heat flux
      ``q''(x) = q_0 * sin^2(pi * x / L)`` ramped from ``2.5e5`` to ``4.5e5`` W/m^2.
    - ``outlet`` (``x = 2.0``): gauge pressure ``p = 0`` Pa (``101325`` Pa absolute).

Exports ``velocity``, ``pressure``, ``enthalpy``, ``temperature``, ``density``,
``quality``, and ``phase`` to
``examples/results/pipe_boiling_coupled/pipe_boiling_coupled.vtu``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    Field,
    LowMachBoilingFlowForm,
    MaterialDB,
    NeumannFluxForm,
    NewtonRaphsonSolver,
    evaluate_boiling_diagnostics,
    write_vtu,
)
from examples.pipe_convection_diffusion import build_heated_pipe_mesh


def main() -> None:
    """Solve Path B coupled low-Mach boiling pipe flow and export VTU diagnostics."""
    length = 2.0
    height = 0.1
    geom = build_heated_pipe_mesh(length=length, height=height, nx=60, ny=10)

    u_mean_in = 0.015  # m / s
    u_max_in = 1.5 * u_mean_in
    h_inlet = 4.05e5  # ~96.7 C subcooled water at 1 atm
    q_stages = (2.5e5, 4.5e5)  # W / m^2 (2-step continuation across boiling/vaporization)

    mdb = MaterialDB()
    water_mat = mdb.add_coolprop_boiling_material(
        fluid="Water",
        name="water_boiling",
        enthalpy_field="h",
        pres_field="p",
        default_enthalpy=h_inlet,
        default_pressure=101325.0,
        pressure_offset=101325.0,  # p field is gauge pressure relative to 1 atm
        enthalpy_smoothing=1.5e4,
    )

    flow_wf = LowMachBoilingFlowForm(
        vel_field="v",
        pres_field="p",
        enthalpy_field="h",
        domains=("fluid",),
        stabilization=True,
        min_diffusivity=1e-2,
    )
    mdb.assign("fluid", flow_wf, "water_boiling")

    def v_inlet(coords: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Parabolic liquid inlet velocity profile."""
        y = coords[:, 1]
        vx = 4.0 * u_max_in * y * (height - y) / (height * height)
        return np.column_stack((vx, np.zeros_like(y)))

    dof_mgr = DOFManager(
        geom,
        [Field("v", n_components=2), Field("p", n_components=1), Field("h", n_components=1)],
    )

    bcs = [
        DirichletBC("v", boundaries=("inlet",), value=v_inlet),
        DirichletBC("v", boundaries=("bottom", "top"), value=[0.0, 0.0]),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("h", boundaries=("inlet",), value=h_inlet),
    ]

    sol = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(sol, "v", v_inlet(geom.coords))
    sol[dof_mgr.field_slices["h"]] = h_inlet

    for q_peak in q_stages:
        def wall_heat_flux(coords: np.ndarray, t: float = 0.0, qp: float = q_peak) -> np.ndarray:
            """Sinusoidal inward wall heat flux [W/m^2]."""
            return qp * np.sin(np.pi * coords[..., 0] / length) ** 2

        wall_bc = NeumannFluxForm("h", domains=("bottom", "top"), flux=wall_heat_flux)
        asm = Assembler(geom, dof_mgr, mdb, [flow_wf, wall_bc])
        solver = NewtonRaphsonSolver(asm, rtol=1e-7, atol=1e-4, max_iter=35, line_search=True)
        sol = solver.solve(bcs=bcs, u0=sol)

    v_nodal = dof_mgr.extract_field(sol, "v")
    p_nodal = dof_mgr.extract_field(sol, "p")
    h_nodal = dof_mgr.extract_field(sol, "h")
    diag = evaluate_boiling_diagnostics(
        water_mat, h_nodal, p_values=p_nodal + 101325.0
    )

    print(f"Enthalpy range:    [{h_nodal.min():.3e}, {h_nodal.max():.3e}] J/kg")
    print(f"Temperature range: [{diag['temperature'].min():.2f}, {diag['temperature'].max():.2f}] K")
    print(f"Vapor quality:     [{diag['quality'].min():.3f}, {diag['quality'].max():.3f}]")
    print(f"Velocity range:    [{v_nodal[:, 0].min():.4f}, {v_nodal[:, 0].max():.4f}] m/s")
    print(f"Pressure drop:     {p_nodal[geom.coords[:, 0] == 0.0].mean():.3f} Pa")

    out_file = Path("examples/results/pipe_boiling_coupled/pipe_boiling_coupled.vtu")
    write_vtu(
        out_file,
        geom,
        point_data={
            "velocity": v_nodal,
            "pressure": p_nodal,
            "enthalpy": h_nodal,
            **diag,
        },
    )
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
