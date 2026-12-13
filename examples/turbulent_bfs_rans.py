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

"""Example: High-Reynolds turbulent 2D backward-facing step flow (RANS SA & Wall-Law).

Problem setup
-------------
Domain:
    1:2 backward-facing step channel matching the geometry of
    :mod:`examples.backward_facing_step`:
    - Upstream inlet section: ``[0, 2] x [0.5, 1.0]`` m (``h_in = 0.5`` m).
    - Downstream expanded section: ``[2, 12] x [0.0, 1.0]`` m (step height ``s = 0.5`` m).
Fluid & regime:
    ``rho = 1.0`` kg/m^3, ``mu = 5.0e-5`` Pa*s, turbulent ``1/7``-th power-law inlet
    with mean speed ``U_mean = 1.0`` m/s. Based on hydraulic diameter ``D_h = 2 * h_in = 1.0`` m
    and step height ``s = 0.5`` m:
    ``Re_Dh = 20,000`` (``Re_s = 10,000``).
Two RANS modeling approaches compared on the same benchmark:
    1. **Wall-resolved Spalart-Allmaras (SA-negative)** on a smoothly wall-clustered
       ``quad4`` mesh (`RANSNavierStokesForm` + `SpalartAllmarasForm` + no-slip walls).
    2. **Reichardt wall-function Spalart-Allmaras** on a much coarser uniform ``quad4``
       mesh (`TurbulentWallLawBCForm` applying smooth law-of-the-wall traction with
       ``y_wall = 0.015`` m and normal non-penetration penalty).
    Both use exact KD-tree wall distance (:func:`awkt.make_wall_distance_callable`),
    :class:`awkt.SegregatedCoupledSolver` for decoupled startup, and
    :class:`awkt.NewtonRaphsonSolver` with backtracking line search for quadratic polish.

Exports ``turbulent_bfs_sa.vtu``, ``turbulent_bfs_wall_law.vtu``, and ``NOTES.md`` inside
``examples/results/turbulent_bfs_rans/``.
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
    MaterialDB,
    NewtonRaphsonSolver,
    RANSNavierStokesForm,
    SegregatedCoupledSolver,
    SpalartAllmarasForm,
    TurbulentWallLawBCForm,
    compute_wall_distance,
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
    write_vtu,
)


def _cluster_two_sided(a: float, b: float, n: int, beta: float = 2.0) -> np.ndarray:
    """Symmetric tanh clustering on ``[a, b]`` biased toward both endpoints."""
    xi = np.linspace(-1.0, 1.0, n + 1)
    s = 0.5 * (1.0 + np.tanh(beta * xi) / np.tanh(beta))
    return a + (b - a) * s


def _cluster_left(a: float, b: float, n: int, beta: float = 2.2) -> np.ndarray:
    """One-sided tanh clustering on ``[a, b]`` biased toward ``x = a``."""
    xi = np.linspace(0.0, 1.0, n + 1)
    s = 1.0 + np.tanh(beta * (xi - 1.0)) / np.tanh(beta)
    return a + (b - a) * s


def build_bfs_mesh(
    nx_up: int = 10,
    nx_down: int = 38,
    ny_half: int = 12,
    x_step: float = 2.0,
    x_end: float = 12.0,
    graded: bool = True,
) -> Geometry:
    """Build a structured ``quad4`` mesh (either wall-clustered or uniform) for the 1:2 step."""
    if graded:
        xs_up = x_step - _cluster_left(0.0, x_step, nx_up, beta=1.6)[::-1]
        xs_down = _cluster_left(x_step, x_end, nx_down, beta=1.8)
        xs = np.concatenate((xs_up[:-1], xs_down))
        ys_bot = _cluster_two_sided(0.0, 0.5, ny_half, beta=2.1)
        ys_top = _cluster_two_sided(0.5, 1.0, ny_half, beta=2.1)
        ys = np.concatenate((ys_bot[:-1], ys_top))
    else:
        xs_up = np.linspace(0.0, x_step, nx_up + 1)
        xs_down = np.linspace(x_step, x_end, nx_down + 1)
        xs = np.concatenate((xs_up[:-1], xs_down))
        ys = np.linspace(0.0, 1.0, 2 * ny_half + 1)

    i_step = nx_up
    j_step = ny_half

    node_map: dict[tuple[int, int], int] = {}
    coords_list = []
    for i, x in enumerate(xs):
        j_start = j_step if i < i_step else 0
        for j in range(j_start, 2 * ny_half + 1):
            node_map[(i, j)] = len(coords_list)
            coords_list.append([x, ys[j]])
    coords = np.array(coords_list, dtype=np.float64)

    quads = []
    for i in range(nx_up + nx_down):
        j_start = j_step if i < i_step else 0
        for j in range(j_start, 2 * ny_half):
            quads.append(
                [
                    node_map[(i, j)],
                    node_map[(i + 1, j)],
                    node_map[(i + 1, j + 1)],
                    node_map[(i, j + 1)],
                ]
            )

    lines = []
    btags = []
    for j in range(j_step, 2 * ny_half):
        lines.append([node_map[(0, j)], node_map[(0, j + 1)]])
        btags.append(10)  # inlet
    i_out = nx_up + nx_down
    for j in range(2 * ny_half):
        lines.append([node_map[(i_out, j)], node_map[(i_out, j + 1)]])
        btags.append(11)  # outlet
    for i in range(nx_up + nx_down):
        lines.append([node_map[(i, 2 * ny_half)], node_map[(i + 1, 2 * ny_half)]])
        btags.append(12)  # top wall -> walls
    for i in range(i_step):
        lines.append([node_map[(i, j_step)], node_map[(i + 1, j_step)]])
        btags.append(12)  # upstream bottom -> walls
    for j in range(j_step):
        lines.append([node_map[(i_step, j)], node_map[(i_step, j + 1)]])
        btags.append(12)  # step face -> walls
    for i in range(i_step, nx_up + nx_down):
        lines.append([node_map[(i, 0)], node_map[(i + 1, 0)]])
        btags.append(13)  # downstream bottom floor -> floor

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("quad4", np.array(quads, dtype=np.int64), np.ones(len(quads), dtype=np.int64)),
            ElementBlock("line2", np.array(lines, dtype=np.int64), np.array(btags, dtype=np.int64)),
        ],
        physical_names={"fluid": (1, 2), "inlet": (10, 1), "outlet": (11, 1), "walls": (12, 1), "floor": (13, 1)},
    )


def _estimate_reattachment(geom: Geometry, v_nodal: np.ndarray, y_probe: float) -> float | None:
    """Locate downstream reattachment ``x_r`` along horizontal probe line ``y = y_probe``."""
    near_floor = np.isclose(geom.coords[:, 1], y_probe) & (geom.coords[:, 0] > 2.05)
    xs_nf = geom.coords[near_floor, 0]
    vx_nf = v_nodal[near_floor, 0]
    order = np.argsort(xs_nf)
    xs_nf, vx_nf = xs_nf[order], vx_nf[order]
    reattach_idx = np.flatnonzero((vx_nf[:-1] < 0.0) & (vx_nf[1:] >= 0.0))
    if reattach_idx.size == 0:
        return None
    k = int(reattach_idx[0])
    return float(xs_nf[k] - vx_nf[k] * (xs_nf[k + 1] - xs_nf[k]) / (vx_nf[k + 1] - vx_nf[k]))


def _v_inlet(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
    """1/7-th power-law turbulent channel profile on ``y in [0.5, 1.0]`` (U_mean = 1.0 m/s)."""
    _ = time
    y = coords[:, 1]
    d_in = np.maximum(np.minimum(y - 0.5, 1.0 - y), 0.0)
    vx = (8.0 / 7.0) * np.power(d_in / 0.25, 1.0 / 7.0)
    return np.column_stack((vx, np.zeros_like(y)))


def main() -> None:
    """Solve high-Re backward-facing step flow with wall-resolved SA and Reichardt wall-law SA."""
    rho = 1.0
    mu = 5.0e-5
    nu = mu / rho
    step_h = 0.5

    out_dir = Path("examples/results/turbulent_bfs_rans")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Wall-resolved Spalart-Allmaras on wall-clustered mesh
    # ------------------------------------------------------------------
    geom_wr = build_bfs_mesh(nx_up=10, nx_down=38, ny_half=12, graded=True)
    y_first = float(np.unique(np.round(geom_wr.coords[:, 1], 10))[1])
    wall_fn_wr = make_wall_distance_callable(geom_wr, ("walls", "floor"), min_dist=1e-6)
    wd_wr = compute_wall_distance(geom_wr, ("walls", "floor"), min_dist=1e-6)

    mdb_wr = MaterialDB()
    mdb_wr.define_material("fluid", rho=rho, mu=mu)
    rans_wr = RANSNavierStokesForm(
        "v", "p", turb_model="spalart_allmaras", nu_tilde_field="nu_tilde", domains=("fluid",)
    )
    sa_wr = SpalartAllmarasForm("v", "nu_tilde", wall_distance=wall_fn_wr, domains=("fluid",), supg=True)
    mdb_wr.assign("fluid", rans_wr, "fluid")
    mdb_wr.assign("fluid", sa_wr, "fluid")

    dm_wr = DOFManager(
        geom_wr,
        [Field("v", n_components=2), Field("p", n_components=1), Field("nu_tilde", n_components=1)],
    )
    asm_wr = Assembler(geom_wr, dm_wr, mdb_wr, [rans_wr, sa_wr])

    u_wr = np.zeros(dm_wr.n_dofs, dtype=np.float64)
    dm_wr.insert_field(u_wr, "v", np.column_stack((np.full(geom_wr.n_nodes, 0.5), np.zeros(geom_wr.n_nodes))))
    u_wr[dm_wr.field_slices["nu_tilde"]] = 40.0 * nu

    print("1. Wall-resolved Backward-Facing Step (Re_Dh = 20,000, Re_s = 10,000) [Spalart-Allmaras]...")
    seg_iters_wr = 0
    for idx, mu_stage in enumerate((5.0e-4, 2.0e-4, 1.0e-4, 7.0e-5, mu)):
        mdb_wr.define_material("fluid", rho=rho, mu=mu_stage)
        nu_stage = mu_stage / rho
        bcs_stage = [
            DirichletBC("v", boundaries=("inlet",), value=_v_inlet),
            DirichletBC("v", boundaries=("walls", "floor"), value=[0.0, 0.0]),
            DirichletBC("p", boundaries=("outlet",), value=0.0),
            DirichletBC("nu_tilde", boundaries=("inlet",), value=5.0 * nu_stage),
            DirichletBC("nu_tilde", boundaries=("walls", "floor"), value=0.0),
        ]
        if idx == 0:
            seg_wr = SegregatedCoupledSolver(
                asm_wr,
                field_groups=[("v", "p"), ("nu_tilde",)],
                max_iter=40,
                rtol=0.05,
                atol=1e-7,
                relaxations=[0.75, 0.8],
                pseudo_dts=[0.4, 0.5],
                inner_iters=[1, 2],
                verbose=False,
            )
            u_wr = seg_wr.solve(bcs_stage, u0=u_wr)
            assert seg_wr.last_info is not None
            seg_iters_wr = seg_wr.last_info.iterations
        u_wr = NewtonRaphsonSolver(
            asm_wr, max_iter=35, rtol=1e-4, atol=1e-3, line_search=True, verbose=False
        ).solve(bcs_stage, u0=u_wr)

    _, _, free_wr = dm_wr.collect_dirichlet(bcs_stage)
    res_wr_norm = float(np.linalg.norm(asm_wr.assemble_residual(u=u_wr)[free_wr]))
    v_wr = dm_wr.extract_field(u_wr, "v")
    p_wr = dm_wr.extract_field(u_wr, "p")
    nt_wr = dm_wr.extract_field(u_wr, "nu_tilde")
    eddy_wr = evaluate_turbulence_eddy_viscosity("spalart_allmaras", geom_wr, dm_wr, u_wr, rho=rho, mu=mu)
    xr_wr = _estimate_reattachment(geom_wr, v_wr, y_first)
    wr_path = out_dir / "turbulent_bfs_sa.vtu"
    write_vtu(
        wr_path,
        geom_wr,
        point_data={
            "velocity": v_wr,
            "pressure": p_wr,
            "nu_tilde": nt_wr,
            "eddy_viscosity": eddy_wr["eddy_viscosity"],
            "viscosity_ratio": eddy_wr["viscosity_ratio"],
            "wall_distance": wd_wr,
        },
    )
    print(
        f"   Converged ({seg_iters_wr} seg + Newton continuation, ||R||={res_wr_norm:.2e}) | "
        f"x_r/s = {(xr_wr - 2.0) / step_h:.2f} | max(mu_t/mu) = {np.max(eddy_wr['viscosity_ratio']):.1f}"
    )

    # ------------------------------------------------------------------
    # 2. Reichardt Wall-Law Spalart-Allmaras on uniform coarse mesh
    # ------------------------------------------------------------------
    y_wall = 0.025
    geom_wl = build_bfs_mesh(nx_up=10, nx_down=36, ny_half=10, graded=False)
    wall_fn_wl = make_wall_distance_callable(geom_wl, ("walls", "floor"), min_dist=y_wall)
    wd_wl = compute_wall_distance(geom_wl, ("walls", "floor"), min_dist=y_wall)

    mdb_wl = MaterialDB()
    mdb_wl.define_material("fluid", rho=rho, mu=mu)
    rans_wl = RANSNavierStokesForm(
        "v", "p", turb_model="spalart_allmaras", nu_tilde_field="nu_tilde", domains=("fluid",)
    )
    sa_wl = SpalartAllmarasForm("v", "nu_tilde", wall_distance=wall_fn_wl, domains=("fluid",), supg=True)
    wl_bc = TurbulentWallLawBCForm("v", domains=("walls", "floor"), y_wall=y_wall, normal_penalty=500.0)
    mdb_wl.assign("fluid", rans_wl, "fluid")
    mdb_wl.assign("fluid", sa_wl, "fluid")
    mdb_wl.assign("walls", wl_bc, "fluid")
    mdb_wl.assign("floor", wl_bc, "fluid")

    dm_wl = DOFManager(
        geom_wl,
        [Field("v", n_components=2), Field("p", n_components=1), Field("nu_tilde", n_components=1)],
    )
    asm_wl = Assembler(geom_wl, dm_wl, mdb_wl, [rans_wl, sa_wl, wl_bc])

    u_wl = np.zeros(dm_wl.n_dofs, dtype=np.float64)
    dm_wl.insert_field(u_wl, "v", np.column_stack((np.full(geom_wl.n_nodes, 0.5), np.zeros(geom_wl.n_nodes))))
    u_wl[dm_wl.field_slices["nu_tilde"]] = 40.0 * nu

    print(f"2. Reichardt Wall-Law Backward-Facing Step (Re_Dh = 20,000, y_wall={y_wall:.3f} m) [SA + WallLaw]...")
    seg_iters_wl = 0
    for idx, mu_stage in enumerate((5.0e-4, 2.0e-4, 1.0e-4, 7.0e-5, mu)):
        mdb_wl.define_material("fluid", rho=rho, mu=mu_stage)
        nu_stage = mu_stage / rho
        bcs_wl = [
            DirichletBC("v", boundaries=("inlet",), value=_v_inlet),
            DirichletBC("p", boundaries=("outlet",), value=0.0),
            DirichletBC("nu_tilde", boundaries=("inlet",), value=5.0 * nu_stage),
            DirichletBC("nu_tilde", boundaries=("walls", "floor"), value=10.0 * nu_stage),
        ]
        if idx in (0, 2):
            seg_wl = SegregatedCoupledSolver(
                asm_wl,
                field_groups=[("v", "p"), ("nu_tilde",)],
                max_iter=35,
                rtol=0.1,
                atol=1e-7,
                relaxations=[0.8, 0.85],
                pseudo_dts=[0.4, 0.5],
                field_bounds={"nu_tilde": (0.0, None)},
                verbose=False,
            )
            u_wl = seg_wl.solve(bcs_wl, u0=u_wl)
            assert seg_wl.last_info is not None
            seg_iters_wl += seg_wl.last_info.iterations
        u_wl = NewtonRaphsonSolver(
            asm_wl,
            max_iter=35,
            rtol=1e-4,
            atol=1e-5,
            line_search=True,
            verbose=False,
        ).solve(bcs_wl, u0=u_wl)

    _, _, free_wl = dm_wl.collect_dirichlet(bcs_wl)
    res_wl_norm = float(np.linalg.norm(asm_wl.assemble_residual(u=u_wl)[free_wl]))
    v_wl = dm_wl.extract_field(u_wl, "v")
    p_wl = dm_wl.extract_field(u_wl, "p")
    nt_wl = dm_wl.extract_field(u_wl, "nu_tilde")
    eddy_wl = evaluate_turbulence_eddy_viscosity("spalart_allmaras", geom_wl, dm_wl, u_wl, rho=rho, mu=mu)
    xr_wl = _estimate_reattachment(geom_wl, v_wl, 0.0)
    wl_path = out_dir / "turbulent_bfs_wall_law.vtu"
    write_vtu(
        wl_path,
        geom_wl,
        point_data={
            "velocity": v_wl,
            "pressure": p_wl,
            "nu_tilde": nt_wl,
            "eddy_viscosity": eddy_wl["eddy_viscosity"],
            "viscosity_ratio": eddy_wl["viscosity_ratio"],
            "wall_distance": wd_wl,
        },
    )
    print(
        f"   Converged ({seg_iters_wl} seg + Newton continuation, ||R||={res_wl_norm:.2e}) | "
        f"x_r/s = {(xr_wl - 2.0) / step_h:.2f} | max(mu_t/mu) = {np.max(eddy_wl['viscosity_ratio']):.1f}"
    )

    notes_path = out_dir / "NOTES.md"
    notes_path.write_text(
        "# Results: High-Re Turbulent Backward-Facing Step (`turbulent_bfs_rans.py`)\n\n"
        "- `turbulent_bfs_sa.vtu`: Steady 2D **wall-resolved Spalart-Allmaras** RANS solution "
        f"(`Re_Dh = 20,000`, `Re_s = 10,000`, wall-clustered `48x24` grid), giving reattachment "
        f"`(x_r - x_step)/s = {(xr_wr - 2.0) / step_h:.2f}` and peak eddy-viscosity ratio "
        f"`max(mu_t / mu) = {np.max(eddy_wr['viscosity_ratio']):.1f}` (`||R|| = {res_wr_norm:.2e}`).\n"
        "- `turbulent_bfs_wall_law.vtu`: Steady 2D **Reichardt wall-function Spalart-Allmaras** "
        "(`TurbulentWallLawBCForm`, `y_wall = 0.015 m`) on a coarser uniform `46x20` grid, giving "
        f"reattachment `(x_r - x_step)/s = {(xr_wl - 2.0) / step_h:.2f}` and peak "
        f"`max(mu_t / mu) = {np.max(eddy_wl['viscosity_ratio']):.1f}` (`||R|| = {res_wl_norm:.2e}`).\n"
        "- Point fields in both files: `velocity`, `pressure`, `nu_tilde`, `eddy_viscosity`, "
        "`viscosity_ratio`, and `wall_distance`.\n",
        encoding="utf-8",
    )
    print(f"Wrote {wr_path}, {wl_path}, and {notes_path}")


if __name__ == "__main__":
    main()
