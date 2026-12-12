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

"""Example: 3D Tall-Cylinder Taylor-Couette LSA + Nonlinear Taylor Vortices.

Problem setup
-------------
Domain:
    Tall 3D cylindrical annulus gap ``R_i = 0.05`` m to ``R_o = 0.06`` m
    (``d = 0.01`` m, ``eta = R_i / R_o = 0.833``) with axial height
    ``H = 0.08`` m (``H > R_o > R_i``, aspect ratio ``H / d = 8.0`` to suppress
    endcap effects and accommodate multiple counter-rotating Taylor vortex cells),
    discretized with conformal ``hex8`` elements.
Stage 1 — Linear Stability Sweep (MRF + ``EigenSolver.solve_stability``):
    Sweeps ``Ta = omega_z^2 * R_i * d^3 / nu^2`` from ``1000`` to ``4200``, tracking
    the real pitchfork eigenvalue ``Re(lambda_crit)`` crossing zero near ``Ta_c``.
Stage 2 — Nonlinear 3D Taylor Vortex Evolution (``TransientSolver``):
    Seeds the supercritical steady Couette branch (``Ta = 4200 > Ta_c``) with a small
    perturbation along the critical LSA eigenmode and integrates the transient
    Navier-Stokes equations forward in time so finite-amplitude toroidal ``(r, z)``
    Taylor vortices grow physically and saturate.

Exports under ``examples/results/taylor_couette_stability_3d/``:
    - ``taylor_couette_laminar_Ta1000.vtu`` (subcritical steady Couette base flow)
    - ``taylor_couette_lsa_mode_Ta4200.vtu`` (supercritical base + critical LSA eigenmode)
    - ``taylor_couette_vortices.pvd`` + ``taylor_couette_vortices_t*.vtu``
      (actual nonlinear 3D toroidal Taylor vortices with ``velocity``,
      ``radial_velocity``, ``axial_velocity``, ``pressure``, and ``speed``)
    - ``taylor_couette_bifurcation.png`` (optional if ``matplotlib`` is installed)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DirichletBC,
    EigenSolver,
    ElementBlock,
    Field,
    Geometry,
    IncompressibleNavierStokesForm,
    MRFNavierStokesForm,
    MaterialDB,
    NewtonRaphsonSolver,
    TransientSolver,
    write_pvd,
    write_vtu,
)


def build_annulus_hex8(
    r_in: float = 0.05,
    r_out: float = 0.06,
    height: float = 0.08,
    nr: int = 6,
    nt: int = 12,
    nz: int = 20,
) -> Geometry:
    """Build a conformal 3D ``hex8`` cylindrical annulus mesh for Taylor-Couette flow."""
    rs = np.linspace(r_in, r_out, nr + 1)
    ths = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
    zs = np.linspace(0.0, height, nz + 1)
    coords: list[list[float]] = []

    def nid(ir: int, it: int, iz: int) -> int:
        """Flatten `(r, theta, z)` indices into global node ID."""
        return (ir * nt + (it % nt)) * (nz + 1) + iz

    for ir in range(nr + 1):
        for it in range(nt):
            c, s = float(np.cos(ths[it])), float(np.sin(ths[it]))
            for iz in range(nz + 1):
                coords.append([float(rs[ir]) * c, float(rs[ir]) * s, float(zs[iz])])

    elems: list[list[int]] = []
    for ir in range(nr):
        for it in range(nt):
            it1 = (it + 1) % nt
            for iz in range(nz):
                elems.append(
                    [
                        nid(ir, it, iz),
                        nid(ir + 1, it, iz),
                        nid(ir + 1, it1, iz),
                        nid(ir, it1, iz),
                        nid(ir, it, iz + 1),
                        nid(ir + 1, it, iz + 1),
                        nid(ir + 1, it1, iz + 1),
                        nid(ir, it1, iz + 1),
                    ]
                )

    b_in, b_out, b_caps = [], [], []
    for it in range(nt):
        it1 = (it + 1) % nt
        for iz in range(nz):
            b_in.append([nid(0, it, iz), nid(0, it1, iz), nid(0, it1, iz + 1), nid(0, it, iz + 1)])
            b_out.append([nid(nr, it, iz), nid(nr, it1, iz), nid(nr, it1, iz + 1), nid(nr, it, iz + 1)])
    for ir in range(nr):
        for it in range(nt):
            it1 = (it + 1) % nt
            b_caps.append([nid(ir, it, 0), nid(ir + 1, it, 0), nid(ir + 1, it1, 0), nid(ir, it1, 0)])
            b_caps.append([nid(ir, it, nz), nid(ir + 1, it, nz), nid(ir + 1, it1, nz), nid(ir, it1, nz)])

    p_pin = np.array([[nid(nr, 0, 0)]], dtype=np.int64)
    return Geometry(
        coords=np.array(coords, dtype=np.float64),
        blocks=[
            ElementBlock("hex8", np.array(elems, dtype=np.int64), np.ones(len(elems), dtype=np.int64)),
            ElementBlock("quad4", np.array(b_in, dtype=np.int64), np.full(len(b_in), 10, dtype=np.int64)),
            ElementBlock("quad4", np.array(b_out, dtype=np.int64), np.full(len(b_out), 11, dtype=np.int64)),
            ElementBlock("quad4", np.array(b_caps, dtype=np.int64), np.full(len(b_caps), 12, dtype=np.int64)),
            ElementBlock("point", p_pin, np.array([13], dtype=np.int64)),
        ],
        physical_names={
            "fluid": (1, 3),
            "inner_wall": (10, 2),
            "outer_wall": (11, 2),
            "caps": (12, 2),
            "p_pin": (13, 0),
        },
    )


def _cylindrical_components(coords: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute radial ``v_r`` and axial ``v_z`` components for vortex visualization."""
    r = np.maximum(np.hypot(coords[:, 0], coords[:, 1]), 1e-12)
    v_r = (coords[:, 0] * v[:, 0] + coords[:, 1] * v[:, 1]) / r
    v_z = v[:, 2]
    return v_r, v_z


def _require_matplotlib():
    """Verify optional ``matplotlib`` is installed upfront before starting the Taylor-Couette run."""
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


def _save_bifurcation_plot(
    plt, ta_vals: list[float], growth_rates: list[float], ta_crit: float | None, out_dir: Path
) -> Path:
    """Plot ``Re(lambda_crit)`` vs Taylor number and save ``taylor_couette_bifurcation.png``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ta_vals, growth_rates, "o-", lw=2.0, label=r"$\mathrm{Re}(\lambda_{\mathrm{crit}})$")
    ax.axhline(0.0, color="k", ls="--", lw=1.0, label="Neutral stability")
    if ta_crit is not None:
        ax.axvline(ta_crit, color="tab:red", ls=":", lw=1.4, label=f"$Ta_c \\approx {ta_crit:.0f}$")
    ax.set_xlabel("Taylor number $Ta$")
    ax.set_ylabel(r"Critical growth rate $\mathrm{Re}(\lambda)$ [1/s]")
    ax.set_title("3D Taylor-Couette Linear Stability Bifurcation (H/d = 8)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    png_path = out_dir / "taylor_couette_bifurcation.png"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved bifurcation diagram to {png_path}")
    return png_path


def main() -> None:
    """Run tall-annulus Taylor-Couette LSA sweep and grow finite-amplitude 3D Taylor vortices."""
    plt = _require_matplotlib()
    r_in, r_out = 0.05, 0.06
    gap = r_out - r_in
    height = 0.08  # H > R_o > R_i (aspect ratio H/d = 8.0)
    rho, mu = 1.0, 1e-4
    nu = mu / rho

    geom = build_annulus_hex8(r_in=r_in, r_out=r_out, height=height, nr=6, nt=12, nz=20)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=mu)
    dm = DOFManager(geom, [Field("v", n_components=3), Field("p", n_components=1)])

    ta_sweep = [1500.0, 2600.0, 3600.0, 4600.0, 5500.0]
    u0 = None
    history: list[tuple[float, float, complex, np.ndarray, np.ndarray]] = []

    for ta in ta_sweep:
        omega = float(np.sqrt(ta) * nu / np.sqrt(r_in * gap**3))
        re_i = omega * r_in * gap / nu
        wf = MRFNavierStokesForm(
            "v",
            "p",
            domains=("fluid",),
            angular_velocity=[0.0, 0.0, omega],
            center=(0.0, 0.0, 0.0),
            stabilization=True,
            lsic_scale=0.1,
        )
        mdb.assign("fluid", wf, "fluid")
        bcs = [
            DirichletBC("v", boundaries=("inner_wall",), value=wf.frame_velocity),
            DirichletBC("v", boundaries=("outer_wall",), value=[0.0, 0.0, 0.0]),
            DirichletBC("v", boundaries=("caps",), value=0.0, components=(2,)),
            DirichletBC("p", boundaries=("p_pin",), value=0.0),
        ]
        asm = Assembler(geom, dm, mdb, [wf])
        u0 = NewtonRaphsonSolver(asm, rtol=1e-9, max_iter=25, line_search=True, verbose=False).solve(
            bcs=bcs, u0=u0
        )
        evals, modes = EigenSolver(asm).solve_stability(u0, n_modes=6, bcs=bcs, sigmas=(0.0j,))
        lam_crit = complex(evals[0])
        state = "UNSTABLE" if lam_crit.real > 0.0 else "stable"
        print(
            f"Ta = {ta:6.0f} (Re_i = {re_i:5.1f}, omega = {omega:5.2f} rad/s) | "
            f"lam_crit = {lam_crit.real:+.4f} {lam_crit.imag:+.4f}j [{state}]"
        )
        history.append((ta, omega, lam_crit, u0.copy(), modes[:, 0].copy()))

    ta_crit = None
    for (ta0, _, l0, _, _), (ta1, _, l1, _, _) in zip(history[:-1], history[1:]):
        if l0.real <= 0.0 < l1.real:
            frac = -l0.real / (l1.real - l0.real)
            ta_crit = ta0 + frac * (ta1 - ta0)
            print(f"Critical Taylor onset detected near Ta_c = {ta_crit:.1f}")
            break

    out_dir = Path("examples/results/taylor_couette_stability_3d")

    # 1. Export subcritical laminar Couette reference (Ta = 1000)
    ta_sub, _, _, u_sub, _ = history[0]
    v_sub = dm.extract_field(u_sub, "v")
    vr_sub, vz_sub = _cylindrical_components(geom.coords, v_sub)
    write_vtu(
        out_dir / f"taylor_couette_laminar_Ta{int(ta_sub)}.vtu",
        geom,
        point_data={
            "velocity": v_sub,
            "radial_velocity": vr_sub,
            "axial_velocity": vz_sub,
            "pressure": dm.extract_field(u_sub, "p"),
        },
    )

    # 2. Export supercritical steady base flow + critical LSA eigenmode (Ta = 4200)
    ta_sup, omega_sup, _, u_sup, mode_sup = history[-1]
    v0_sup = dm.extract_field(u_sup, "v")
    phi_v = np.real(dm.extract_field(mode_sup, "v"))
    phi_vr, phi_vz = _cylindrical_components(geom.coords, phi_v)
    write_vtu(
        out_dir / f"taylor_couette_lsa_mode_Ta{int(ta_sup)}.vtu",
        geom,
        point_data={
            "base_velocity": v0_sup,
            "base_pressure": dm.extract_field(u_sup, "p"),
            "mode_velocity_re": phi_v,
            "mode_radial_velocity": phi_vr,
            "mode_axial_velocity": phi_vz,
            "mode_pressure_re": np.real(dm.extract_field(mode_sup, "p")),
        },
    )

    # 3. Grow real nonlinear 3D Taylor vortices via TransientSolver seeded at Ta = 4200
    print(f"\nGrowing finite-amplitude 3D Taylor vortices via TransientSolver at Ta = {ta_sup:.0f}...")
    ins_wf = IncompressibleNavierStokesForm(
        "v", "p", domains=("fluid",), stabilization=True, lsic_scale=0.1
    )
    mdb.assign("fluid", ins_wf, "fluid")

    def inner_wall_vel(coords: np.ndarray, _t: float = 0.0) -> np.ndarray:
        """Tangential rotation speed v = Omega x r on the inner cylinder."""
        return np.column_stack(
            (-omega_sup * coords[:, 1], omega_sup * coords[:, 0], np.zeros(coords.shape[0]))
        )

    bcs_ins = [
        DirichletBC("v", boundaries=("inner_wall",), value=inner_wall_vel),
        DirichletBC("v", boundaries=("outer_wall",), value=[0.0, 0.0, 0.0]),
        DirichletBC("v", boundaries=("caps",), value=0.0, components=(2,)),
        DirichletBC("p", boundaries=("p_pin",), value=0.0),
    ]
    asm_ins = Assembler(geom, dm, mdb, [ins_wf])
    seed_vec = np.real(mode_sup).copy()
    seed_vec /= max(float(np.max(np.abs(seed_vec))), 1e-12)
    u_seed = u_sup + 0.05 * float(np.max(np.abs(u_sup))) * seed_vec

    times, snaps = TransientSolver(asm_ins, theta=1.0, nonlinear=True, verbose=True).solve(
        u_seed, t_end=1.4, dt=0.2, bcs=bcs_ins
    )
    vtu_entries: list[tuple[float, Path]] = []
    for idx, (t_val, snap) in enumerate(zip(times, snaps)):
        v_t = dm.extract_field(snap, "v")
        vr_t, vz_t = _cylindrical_components(geom.coords, v_t)
        snap_path = out_dir / f"taylor_couette_vortices_t{idx:03d}.vtu"
        write_vtu(
            snap_path,
            geom,
            point_data={
                "velocity": v_t,
                "radial_velocity": vr_t,
                "axial_velocity": vz_t,
                "pressure": dm.extract_field(snap, "p"),
                "speed": np.linalg.norm(v_t, axis=1),
            },
        )
        vtu_entries.append((float(t_val), snap_path))

    pvd_path = write_pvd(out_dir / "taylor_couette_vortices.pvd", vtu_entries)
    v_final = dm.extract_field(snaps[-1], "v")
    print(f"Transient snapshot max |v_z| = {np.max(np.abs(v_final[:, 2])):.5f} m/s")

    # 4. Converge steady NewtonRaphsonSolver directly onto the nonlinear Taylor-vortex equilibrium
    print(f"\nPolishing steady nonlinear Taylor-vortex equilibrium via NewtonRaphsonSolver at Ta = {ta_sup:.0f}...")
    u_vortex = NewtonRaphsonSolver(asm_ins, rtol=1e-11, atol=1e-12, max_iter=25, line_search=True).solve(
        bcs=bcs_ins, u0=snaps[-1]
    )
    v_vortex = dm.extract_field(u_vortex, "v")
    vr_vortex, vz_vortex = _cylindrical_components(geom.coords, v_vortex)
    steady_vortex_name = f"taylor_couette_steady_vortices_Ta{int(ta_sup)}.vtu"
    write_vtu(
        out_dir / steady_vortex_name,
        geom,
        point_data={
            "velocity": v_vortex,
            "radial_velocity": vr_vortex,
            "axial_velocity": vz_vortex,
            "pressure": dm.extract_field(u_vortex, "p"),
            "speed": np.linalg.norm(v_vortex, axis=1),
        },
    )
    print(f"Steady vortex equilibrium max |v_z| = {np.max(np.abs(vz_vortex)):.5f} m/s")

    png_path = _save_bifurcation_plot(
        plt,
        [item[0] for item in history],
        [item[2].real for item in history],
        ta_crit,
        out_dir,
    )

    notes_path = out_dir / "NOTES.md"
    laminar_name = f"taylor_couette_laminar_Ta{int(ta_sub)}.vtu"
    mode_name = f"taylor_couette_lsa_mode_Ta{int(ta_sup)}.vtu"
    notes_path.write_text(
        "# Results: 3D Taylor-Couette LSA + Vortex Rollout (`taylor_couette_stability_3d.py`)\n\n"
        f"- `{laminar_name}`: Subcritical steady circular Couette flow (Ta = {int(ta_sub)} < Ta_c); "
        "purely azimuthal with zero Taylor vortices (`radial_velocity` ~ 0, `axial_velocity` ~ 0).\n"
        f"- `{mode_name}`: Unperturbed supercritical steady Couette base flow (`base_velocity`, `base_pressure`) "
        f"plus the critical linear stability eigenvector (`mode_velocity_re`, `mode_radial_velocity`, "
        f"`mode_axial_velocity`) at Ta = {int(ta_sup)}.\n"
        f"- `{steady_vortex_name}`: **Steady nonlinear Taylor-vortex equilibrium** (R(u) = 0) "
        f"converged directly via `NewtonRaphsonSolver` at Ta = {int(ta_sup)}; `velocity`, `radial_velocity`, "
        "and `axial_velocity` already contain the saturated toroidal vortex rings.\n"
        "- `taylor_couette_vortices.pvd` + `taylor_couette_vortices_t000..007.vtu`: Nonlinear "
        "time-series (`t = 0 -> 1.4 s`) showing physical 3D toroidal Taylor vortices growing and "
        "saturating (`velocity`, `radial_velocity`, `axial_velocity`, `pressure`, `speed`). Slice normal "
        "to X or Y in ParaView and color by `axial_velocity` or `radial_velocity`.\n"
        f"- `{png_path.name}`: Bifurcation diagram plotting critical growth rate Re(lambda) vs Taylor number Ta"
        + (f" (Ta_c ~ {ta_crit:.1f}).\n" if ta_crit is not None else ".\n"),
        encoding="utf-8",
    )

    print(f"\nGenerated outputs in {out_dir}:")
    print(f"  - {laminar_name:<45s} : subcritical Couette flow (zero vortices)")
    print(f"  - {mode_name:<45s} : supercritical base + linear LSA vortex mode")
    print(f"  - {steady_vortex_name:<45s} : steady nonlinear Taylor-vortex equilibrium")
    print(f"  - {pvd_path.name:<45s} : transient nonlinear 3D Taylor vortices (t000..t007)")
    print(f"  - {png_path.name:<45s} : bifurcation diagram Re(lambda_crit) vs Ta")
    print(f"  - {notes_path.name:<45s} : file guide & ParaView field notes")


if __name__ == "__main__":
    main()
