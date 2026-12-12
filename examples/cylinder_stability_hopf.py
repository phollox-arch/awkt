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

"""Example: Hydrodynamic Linear Stability Analysis (Hopf bifurcation) on 2D cylinder flow.

Problem setup
-------------
Reuses the eccentric confined-channel cylinder mesh from ``cylinder_flow_steady.py``
(``[0, 2.2] x [0, 0.41]`` m channel, cylinder diameter ``D = 0.1`` m centered at
``(0.30, 0.19)`` m).

For increasing Reynolds numbers ``Re_D = rho * U_mean * D / mu``:
1. Solves the steady incompressible Navier-Stokes base flow ``u_0`` via Newton
   continuation (``Re = 20 -> 40 -> 60 -> 80 -> 100 -> 115 -> 125 -> 135``).
2. Linearizes around ``u_0`` and solves the non-symmetric DAE generalized
   eigenproblem ``(-J(u_0)) phi = lambda M phi`` via shift-invert complex Arnoldi
   (``EigenSolver.solve_stability``).
3. Tracks the critical eigenvalue ``lambda_crit = Re(lambda) + i Im(lambda)`` until
   ``Re(lambda)`` crosses from negative (stable) to positive (Hopf instability
   leading to von Karman vortex shedding).

Exports the base flow and supercritical eigenmode (``Re = 125``) to
``examples/results/cylinder_stability_hopf/cylinder_stability_hopf.vtu``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    EigenSolver,
    Field,
    IncompressibleNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    write_vtu,
)
from examples.cylinder_flow_steady import build_eccentric_cylinder_mesh


def _require_matplotlib():
    """Verify optional ``matplotlib`` is installed upfront before starting the stability sweep."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to plot the bifurcation diagram in this example. "
            "Install it in your active virtual environment with: pip install matplotlib"
        ) from exc
    return plt


def main() -> None:
    """Sweep Reynolds number, locate Hopf sign change, and export critical eigenmode."""
    plt = _require_matplotlib()
    height = 0.41
    diam = 0.10
    rho = 1.0
    mu = 1e-3

    geom = build_eccentric_cylinder_mesh(lc_cyl=0.014, lc_wake=0.022, lc_far=0.05)

    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=mu)
    flow_wf = IncompressibleNavierStokesForm("v", "p", domains=("fluid",), stabilization=True)
    mdb.assign("fluid", flow_wf, "fluid")

    dm = DOFManager(geom, [Field("v", n_components=2), Field("p", n_components=1)])

    re_sweep = [20.0, 40.0, 60.0, 80.0, 100.0, 115.0, 125.0, 135.0]
    u0 = None
    history: list[tuple[float, complex, np.ndarray, np.ndarray]] = []

    for re_val in re_sweep:
        u_max = 1.5 * re_val * mu / (rho * diam)
        u_mean = (2.0 / 3.0) * u_max

        def v_inlet(coords: np.ndarray, t: float = 0.0, umax: float = u_max) -> np.ndarray:
            """Parabolic channel inflow profile."""
            y = coords[:, 1]
            vx = 4.0 * umax * y * (height - y) / (height * height)
            return np.column_stack((vx, np.zeros_like(y)))

        bcs = [
            DirichletBC("v", boundaries=("inlet",), value=v_inlet),
            DirichletBC("v", boundaries=("walls", "cylinder"), value=[0.0, 0.0]),
            DirichletBC("p", boundaries=("outlet",), value=0.0),
        ]
        asm = Assembler(geom, dm, mdb, [flow_wf])
        u0 = NewtonRaphsonSolver(asm, rtol=1e-9, max_iter=30, line_search=True, verbose=False).solve(
            bcs=bcs, u0=u0
        )

        if re_val < 60.0:
            print(f"Re = {re_val:5.1f}  (base flow converged)")
            continue

        omega_est = 2.0 * np.pi * 0.25 * u_mean / diam
        evals, modes = EigenSolver(asm).solve_stability(
            u0, n_modes=6, bcs=bcs, sigmas=(0.0j, omega_est * 1j)
        )
        lam_crit = complex(evals[0])
        freq_hz = abs(lam_crit.imag) / (2.0 * np.pi)
        strouhal = freq_hz * diam / u_mean
        state = "UNSTABLE" if lam_crit.real > 0.0 else "stable"
        print(
            f"Re = {re_val:5.1f}  lam_crit = {lam_crit.real:+.5f} {lam_crit.imag:+.5f}j  "
            f"| f = {freq_hz:.3f} Hz (St = {strouhal:.3f}) [{state}]"
        )
        history.append((re_val, lam_crit, u0.copy(), modes[:, 0].copy()))

    # Interpolate critical Reynolds number where Re(lambda) crosses 0
    re_crit = None
    for (re0, l0, _, _), (re1, l1, _, _) in zip(history[:-1], history[1:]):
        if l0.real <= 0.0 < l1.real:
            frac = -l0.real / (l1.real - l0.real)
            re_crit = re0 + frac * (re1 - re0)
            print(f"Critical Hopf onset detected near Re_c = {re_crit:.2f}")
            break

    # Export first unstable mode (or last mode) alongside its steady base flow
    export_entry = next((item for item in history if item[1].real > 0.0), history[-1])
    export_re, _, export_u0, export_mode = export_entry
    v0 = dm.extract_field(export_u0, "v")
    p0 = dm.extract_field(export_u0, "p")
    phi_v = dm.extract_field(export_mode, "v")
    phi_p = dm.extract_field(export_mode, "p")

    out_dir = Path("examples/results/cylinder_stability_hopf")
    out_file = out_dir / "cylinder_stability_hopf.vtu"
    write_vtu(
        out_file,
        geom,
        point_data={
            "base_velocity": v0,
            "base_pressure": p0,
            "mode_velocity_re": np.real(phi_v),
            "mode_velocity_im": np.imag(phi_v),
            "mode_pressure_re": np.real(phi_p),
            "mode_pressure_im": np.imag(phi_p),
            "mode_speed_mag": np.linalg.norm(phi_v, axis=1),
        },
    )
    print(f"Exported critical eigenmode at Re = {export_re:.1f} to {out_file}")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(
        [item[0] for item in history],
        [item[1].real for item in history],
        "o-",
        lw=2.0,
        label=r"$\mathrm{Re}(\lambda_{\mathrm{crit}})$",
    )
    ax.axhline(0.0, color="k", ls="--", lw=1.0, label="Neutral stability")
    if re_crit is not None:
        ax.axvline(re_crit, color="tab:red", ls=":", lw=1.4, label=f"$Re_c \\approx {re_crit:.2f}$")
    ax.set_xlabel("Reynolds number $Re_D$")
    ax.set_ylabel(r"Critical growth rate $\mathrm{Re}(\lambda)$ [1/s]")
    ax.set_title("2D Cylinder Wake Hopf Bifurcation Diagram")
    ax.grid(True, alpha=0.3)
    ax.legend()
    png_path = out_dir / "cylinder_bifurcation.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    notes_path = out_dir / "NOTES.md"
    notes_path.write_text(
        f"# Results: 2D Cylinder Wake Hopf Stability (`cylinder_stability_hopf.py`)\n\n"
        f"- `cylinder_stability_hopf.vtu`: Steady Navier-Stokes base flow (`base_velocity`, "
        f"`base_pressure`) and supercritical complex Hopf eigenmode (`mode_velocity_re`, "
        f"`mode_velocity_im`, `mode_pressure_re`, `mode_pressure_im`, `mode_speed_mag`) at Re = {export_re:.1f}.\n"
        f"- `cylinder_bifurcation.png`: Plot of critical growth rate Re(lambda) vs Reynolds number Re_D"
        + (f" (Hopf onset near Re_c = {re_crit:.2f}).\n" if re_crit is not None else ".\n"),
        encoding="utf-8",
    )
    print(f"Saved bifurcation diagram to {png_path}")
    print(f"Wrote file guide to {notes_path}")


if __name__ == "__main__":
    main()
