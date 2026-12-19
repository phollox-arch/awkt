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

"""3D steady high-Reynolds RANS over an idealized airplane (SA with self-consistent wall law).

Demonstrates AWKT's full 3D aerodynamic workflow:
- Conformal 3D all-hex O-grid mesh with hemispherical nose, cylindrical fuselage,
  cosine-clustered straight constant-chord wing, funnel aft taper, and empennage
  (supports ``--resolution coarse`` and ``--resolution fine``).
- High-Reynolds incompressible cruise regime (``Re_c = 1e6``, ``alpha = 8 deg``)
  solved directly at target Re with **two-stage self-consistent Reichardt wall
  treatment**:
    1. Stage 1: Reichardt smooth law of the wall (``TurbulentWallLawBCForm``) with
       auto-measured O-grid cell-center distance ``y_wall = 0.5 * median(h_n)``,
       per-group PETSc backends (``GMRES+ILU(1)`` for ``(v, p)`` and direct ``LU``
       for scalar ``nu_tilde``), adaptive overshoot damping, and headless
       ``SolverMonitor`` telemetry (``telemetry.jsonl`` + ``telemetry.csv`` +
       ``status.json`` + live ``control.json``).
    2. Stage 2: Evaluates local ``u_tau(x)``, ``y+(x)``, ``tau_w(x)``, and ``Cf(x)``
       on ``aircraft_wall``, updates the SA wall BC to the spatially varying
       ``nu_tilde_w(x) = kappa * u_tau(x) * y_wall``, and polishes the solution.
- Optional coarse-to-fine VTU warm-starting via ``DOFManager.initialize_vector``.
- Full wingtip-vortex identification via ``compute_vortex_criteria`` (``Q``,
  ``lambda2``, ``delta``, ``swirling_strength``, ``vorticity``, ``helicity``)
  plus downstream wingtip-wake diagnostics and integrated ``CL`` / ``CD``.

Usage:
    python examples/turbulent_airplane_rans_3d.py                        # coarse, SA (default)
    python examples/turbulent_airplane_rans_3d.py --model both           # SA then k-omega SST
    python examples/turbulent_airplane_rans_3d.py --resolution fine      # fine mesh (~116k hex8)
    python examples/turbulent_airplane_rans_3d.py --mesh-only            # preview mesh only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from awkt import (
    Assembler,
    DiffusionForm,
    DirichletBC,
    DOFManager,
    ElementBlock,
    Field,
    Geometry,
    KOmegaSSTForm,
    LinearStaticSolver,
    MaterialDB,
    PETScBackend,
    RANSNavierStokesForm,
    SegregatedCoupledSolver,
    SpalartAllmarasForm,
    TurbulentWallLawBCForm,
    compute_vortex_criteria,
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
)
from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
from awkt.io.vtk_writer import write_vtu
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element
from awkt.weak_forms.turbulence import _solve_reichardt_friction_vel
from examples.airplane_mesh import build_airplane_ogrid_mesh, export_airplane_mesh_preview


def compute_ogrid_first_layer_thickness(geometry: Geometry, wall_tag: int = 14) -> Tuple[float, NDArray[np.float64]]:
    """Measure median O-grid first-layer normal thickness ``h_n`` on ``aircraft_wall``."""
    bnd_block = geometry.blocks[1]
    wall_quads = bnd_block.connectivity[bnd_block.physical_tags == wall_tag]
    wall_nodes = np.unique(wall_quads)
    wall_set = set(wall_nodes.tolist())

    hexes = geometry.blocks[0].connectivity
    in_wall = np.isin(hexes, wall_nodes)
    near_hexes = hexes[np.sum(in_wall, axis=1) == 4]

    dists = np.empty(near_hexes.shape[0], dtype=np.float64)
    for idx, h in enumerate(near_hexes):
        w_idx = [n for n in h if int(n) in wall_set]
        o_idx = [n for n in h if int(n) not in wall_set]
        c_in = geometry.coords[w_idx].mean(axis=0)
        c_out = geometry.coords[o_idx].mean(axis=0)
        dists[idx] = float(np.linalg.norm(c_out - c_in))
    return float(np.median(dists)), dists


def compute_wall_diagnostics(
    geometry: Geometry,
    v_sol: NDArray[np.float64],
    p_sol: NDArray[np.float64],
    y_wall: float,
    rho: float,
    mu: float,
    u_vec: NDArray[np.float64],
    s_ref: float = 5.8,
    wall_tag: int = 14,
) -> Dict[str, Any]:
    """Compute nodal ``y+``, ``tau_w``, ``Cf``, ``u_tau`` on ``aircraft_wall`` and half-aircraft ``CL``/``CD``."""
    nu = mu / rho
    u_inf = float(np.linalg.norm(u_vec))
    q_inf = 0.5 * rho * u_inf * u_inf
    e_drag = u_vec / max(u_inf, 1e-30)
    # Lift unit vector in (x, z) plane perpendicular to freestream
    e_lift = np.array([-e_drag[2], 0.0, e_drag[0]], dtype=np.float64)

    bnd_block = geometry.blocks[1]
    wall_quads = bnd_block.connectivity[bnd_block.physical_tags == wall_tag]
    n_nodes = geometry.n_nodes

    node_normal = np.zeros((n_nodes, 3), dtype=np.float64)
    node_area = np.zeros(n_nodes, dtype=np.float64)
    f_press = np.zeros(3, dtype=np.float64)
    f_visc = np.zeros(3, dtype=np.float64)

    coords = geometry.coords
    for q in wall_quads:
        p0, p1, p2, p3 = coords[q[0]], coords[q[1]], coords[q[2]], coords[q[3]]
        n_vec = 0.5 * np.cross(p2 - p0, p3 - p1)
        area = float(np.linalg.norm(n_vec))
        if area <= 1e-18:
            continue
        n_hat = n_vec / area
        # Orient outward from fluid into aircraft body (or consistent sign via pressure)
        # Note: quad4 normal on aircraft_wall points consistently; accumulate nodal normals
        for nid in q:
            node_normal[nid] += n_vec
            node_area[nid] += 0.25 * area

        v_q = v_sol[q].mean(axis=0)
        p_q = float(p_sol[q].mean())
        v_tang = v_q - float(np.dot(v_q, n_hat)) * n_hat
        vt_mag = float(np.linalg.norm(v_tang))
        utau_q = float(_solve_reichardt_friction_vel(np.array([vt_mag]), y_wall, np.array([nu]))[0])
        tau_q = rho * utau_q * utau_q
        if vt_mag > 1e-12:
            f_visc += tau_q * (v_tang / vt_mag) * area
        # Fluid exerts +p * n_into_body on the wall; orient n_into_body using centroid toward fuselage axis
        f_press += p_q * n_vec

    # Ensure pressure normal orientation gives positive drag component along freestream
    if float(np.dot(f_press, e_drag)) < 0.0:
        f_press = -f_press

    wall_nodes = np.unique(wall_quads)
    n_mag = np.linalg.norm(node_normal, axis=1)
    n_unit = np.zeros_like(node_normal)
    valid = n_mag > 1e-18
    n_unit[valid] = node_normal[valid] / n_mag[valid, None]

    v_w = v_sol[wall_nodes]
    n_w = n_unit[wall_nodes]
    v_tang_w = v_w - np.sum(v_w * n_w, axis=1, keepdims=True) * n_w
    vt_mag_w = np.linalg.norm(v_tang_w, axis=1)
    utau_w = _solve_reichardt_friction_vel(vt_mag_w, y_wall, np.full_like(vt_mag_w, nu))
    yplus_w = utau_w * y_wall / nu
    tau_w = rho * utau_w * utau_w
    cf_w = tau_w / max(q_inf, 1e-30)

    utau_all = np.zeros(n_nodes, dtype=np.float64)
    yplus_all = np.zeros(n_nodes, dtype=np.float64)
    tau_all = np.zeros(n_nodes, dtype=np.float64)
    cf_all = np.zeros(n_nodes, dtype=np.float64)
    utau_all[wall_nodes] = utau_w
    yplus_all[wall_nodes] = yplus_w
    tau_all[wall_nodes] = tau_w
    cf_all[wall_nodes] = cf_w

    f_tot = f_press + f_visc
    cl = float(np.dot(f_tot, e_lift)) / (q_inf * s_ref)
    cd_p = float(np.dot(f_press, e_drag)) / (q_inf * s_ref)
    cd_f = float(np.dot(f_visc, e_drag)) / (q_inf * s_ref)

    return {
        "wall_nodes": wall_nodes,
        "u_tau_nodal": utau_all,
        "y_plus_nodal": yplus_all,
        "tau_w_nodal": tau_all,
        "Cf_nodal": cf_all,
        "y_plus_min": float(np.min(yplus_w)),
        "y_plus_median": float(np.median(yplus_w)),
        "y_plus_p95": float(np.percentile(yplus_w, 95)),
        "y_plus_max": float(np.max(yplus_w)),
        "cf_mean": float(np.average(cf_w, weights=np.maximum(node_area[wall_nodes], 1e-18))),
        "CL": cl,
        "CD_pressure": cd_p,
        "CD_friction": cd_f,
        "CD_total": cd_p + cd_f,
    }


def compute_potential_flow_init(
    geometry: Geometry,
    u_vec: NDArray[np.float64],
    rho: float = 1.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute inviscid potential-flow ``(v_pot, p_pot)`` via one 3D Laplace solve (Hybrid Init)."""
    dm_phi = DOFManager(geometry, [Field("phi", 1)])
    mdb_phi = MaterialDB()
    mdb_phi.define_material("unit", k=1.0)
    wf_lap = DiffusionForm("phi", domains=("fluid",))
    mdb_phi.assign("fluid", wf_lap, "unit")
    asm_phi = Assembler(geometry, dm_phi, mdb_phi, [wf_lap])
    bc_phi = [
        DirichletBC(
            "phi",
            boundaries=("inlet", "outlet", "farfield"),
            value=lambda c, _t=0.0: c @ u_vec,
        )
    ]
    be_phi = PETScBackend(ksp_type="cg", pc_type="gamg", rtol=1e-8, atol=1e-10, max_it=500)
    phi = LinearStaticSolver(asm_phi, backend=be_phi).solve(bcs=bc_phi)

    n_nodes = geometry.n_nodes
    v_num = np.zeros((n_nodes, 3), dtype=np.float64)
    vol_w = np.zeros(n_nodes, dtype=np.float64)
    for blk in geometry.blocks:
        if blk.ref_dim != 3:
            continue
        ref = get_reference_element(blk.cell_type)
        qr = get_quadrature(blk.cell_type, 2)
        N_mat = ref.shape_functions(qr.points)
        dN_ref = ref.shape_gradients(qr.points)
        conn = blk.connectivity
        grad_N, jxw, _ = compute_volume_kinematics_numba(geometry.coords, conn, N_mat, dN_ref, qr.weights)
        gphi = np.einsum("eqaj,ea->eqj", grad_N, phi[conn])
        w_ea = np.einsum("qa,eq->ea", N_mat, jxw)
        v_ea = np.einsum("qa,eqj,eq->eaj", N_mat, gphi, jxw)
        flat = conn.ravel()
        np.add.at(vol_w, flat, w_ea.ravel())
        for c in range(3):
            np.add.at(v_num[:, c], flat, v_ea[:, :, c].ravel())

    v_pot = v_num / np.maximum(vol_w[:, None], 1e-30)
    u_inf_sq = float(np.dot(u_vec, u_vec))
    p_pot = 0.5 * rho * (u_inf_sq - np.sum(v_pot * v_pot, axis=1))
    return v_pot, p_pot


def _configure_petsc_backends() -> Tuple[PETScBackend, PETScBackend]:
    """Return per-group PETSc backends: GMRES+ILU(1) for (v, p) and direct LU for scalar turbulence."""
    try:
        be_vp = PETScBackend(
            ksp_type="gmres",
            pc_type="ilu",
            rtol=1e-5,
            atol=1e-9,
            max_it=1500,
            petsc_options={
                "ksp_gmres_restart": 150,
                "pc_factor_levels": 1,
                "pc_factor_mat_ordering_type": "rcm",
                "pc_factor_shift_type": "nonzero",
                "pc_factor_shift_amount": 1e-10,
            },
        )
        be_scalar = PETScBackend(ksp_type="preonly", pc_type="lu")
        return be_vp, be_scalar
    except ImportError as exc:
        raise RuntimeError(
            "3D airplane RANS requires PETSc (petsc4py). Install it with `pip install -e .[petsc]`."
        ) from exc


def _export_solution_vtu(
    out_path: Path,
    tag: str,
    resolution: str,
    geom: Geometry,
    v_sol: NDArray[np.float64],
    p_sol: NDArray[np.float64],
    mut_ratio: NDArray[np.float64],
    d_w_nodes: NDArray[np.float64],
    wall_diag: Dict[str, Any],
    rho: float,
    u_inf: float,
    extra_point_data: Dict[str, NDArray[np.float64]],
) -> Tuple[Path, Path, Dict[str, float]]:
    """Compute Cp, full vortex criteria (Q, lambda2, Delta, lambda_ci, helicity), and export VTUs."""
    cp = p_sol / (0.5 * rho * u_inf * u_inf)
    vortex = compute_vortex_criteria(geom, v_sol)
    omega = vortex["vorticity"]
    omega_mag = vortex["vorticity_magnitude"]
    q_crit = vortex["Q"]
    lam2 = vortex["lambda2"]
    delta = vortex["delta"]
    lci = vortex["swirling_strength"]
    helicity = vortex["helicity"]

    # Wingtip wake corridor downstream of wing trailing edge (x > 5.0, y in [6.0, 8.2])
    c = geom.coords
    tip_wake = (c[:, 0] > 5.0) & (c[:, 1] > 5.8) & (c[:, 1] < 8.4)
    wake_ox = float(np.max(np.abs(omega[tip_wake, 0]))) if np.any(tip_wake) else 0.0
    wake_q = float(np.max(q_crit[tip_wake])) if np.any(tip_wake) else 0.0
    wake_l2 = float(np.min(lam2[tip_wake])) if np.any(tip_wake) else 0.0
    wake_lci = float(np.max(lci[tip_wake])) if np.any(tip_wake) else 0.0

    vol_data: Dict[str, NDArray[np.float64]] = {
        "velocity": v_sol,
        "pressure": p_sol,
        "Cp": cp,
        "eddy_viscosity_ratio": mut_ratio,
        "wall_distance": d_w_nodes,
        "vorticity": omega,
        "vorticity_x": omega[:, 0],
        "vorticity_mag": omega_mag,
        "Q_criterion": q_crit,
        "lambda2": lam2,
        "delta_criterion": delta,
        "swirling_strength": lci,
        "helicity": helicity,
    }
    vol_data.update(extra_point_data)

    vol_vtu = write_vtu(out_path / f"airplane_{tag}_{resolution}.vtu", geom, point_data=vol_data, min_dim=3)

    bnd_block = geom.blocks[1]
    mask_view = np.isin(bnd_block.physical_tags, [13, 14])
    surf_geom = Geometry(
        coords=geom.coords,
        blocks=[ElementBlock("quad4", bnd_block.connectivity[mask_view], bnd_block.physical_tags[mask_view])],
        physical_names={"symmetry": (13, 2), "aircraft_wall": (14, 2)},
    )
    surf_vtu = write_vtu(
        out_path / f"airplane_{tag}_surface_{resolution}.vtu",
        surf_geom,
        point_data={
            "velocity": v_sol,
            "pressure": p_sol,
            "Cp": cp,
            "y_plus": wall_diag["y_plus_nodal"],
            "tau_w": wall_diag["tau_w_nodal"],
            "Cf": wall_diag["Cf_nodal"],
            "eddy_viscosity_ratio": mut_ratio,
            "vorticity_mag": omega_mag,
        },
        min_dim=2,
    )
    metrics = {
        "max_omega_x": float(np.max(np.abs(omega[:, 0]))),
        "max_q": float(np.max(q_crit)),
        "wake_max_omega_x": wake_ox,
        "wake_max_q": wake_q,
        "wake_min_lambda2": wake_l2,
        "wake_max_lambda_ci": wake_lci,
        "max_mut_ratio": float(np.max(mut_ratio)),
        "cp_min": float(np.min(cp)),
        "cp_max": float(np.max(cp)),
        "y_plus_median": wall_diag["y_plus_median"],
        "y_plus_p95": wall_diag["y_plus_p95"],
        "CL": wall_diag["CL"],
        "CD_total": wall_diag["CD_total"],
    }
    return vol_vtu, surf_vtu, metrics


def _write_notes(
    out_dir: Path,
    resolution: str,
    stats: Dict[str, float],
    alpha_deg: float,
    re_chord: float,
    y_wall: float,
    results: Dict[str, Dict[str, float]],
) -> Path:
    """Write ``NOTES.md`` summarizing wall-treatment y+, aerodynamic forces, and wingtip vortex metrics."""
    rows = []
    for tag, m in results.items():
        rows.append(
            f"| `{tag.upper()}` | `{m['elapsed_s']:.1f} s` | `{m['y_plus_median']:.1f}` (`p95={m['y_plus_p95']:.1f}`) "
            f"| `{m['CL']:.3f}` / `{m['CD_total']:.4f}` | `{m['wake_max_omega_x']:.2f}` "
            f"| `{m['wake_max_q']:.3f}` / `{m['wake_min_lambda2']:.3f}` | `{m['max_mut_ratio']:.1f}` |"
        )
    table = "\n".join(rows)
    notes = f"""# 3D Airplane High-Reynolds RANS Results (`resolution={resolution}`)

## Setup
- **Mesh:** `{int(stats['n_hex']):,}` conformal `hex8` cells (`{int(stats['n_nodes']):,}` nodes), half-aircraft (`y >= 0`) with 3D O-grid boundary-layer shell (`median scaled_jacobian = {stats['median_scaled_j']:.3f}`).
- **Cruise flow:** Incompressible (`M ~ 0.30`), `U_inf = 1.0`, `alpha = {alpha_deg:.1f} deg`, wing chord `c = 1.6`, `Re_c = {re_chord:.2e}`.
- **Wall treatment:** Two-stage self-consistent Reichardt smooth law of the wall (`TurbulentWallLawBCForm`) at actual O-grid first-cell center `y_wall = {y_wall:.4f}` (`0.5 * median(h_n)`), with spatially varying SA wall BC `nu_tilde_w(x) = kappa * u_tau(x) * y_wall` updated from the local Reichardt solution.
- **Solver & monitoring:** Per-group PETSc backends (`GMRES+ILU(1)` for `(v, p)`, direct `LU` for scalar turbulence), `ContinuationController` adaptive damping, and headless `SolverMonitor` (`monitor/telemetry.jsonl`, `monitor/telemetry.csv`, `monitor/status.json`).

## Summary Metrics

| Model | Wall Time | Surface `y+` (med / p95) | Half-Plane `CL` / `CD` | Wingtip Wake `|omega_x|` | Wake `Q` / `lambda2` | Peak `mu_t / mu` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
{table}

## Output Files
- `airplane_sa_{resolution}.vtu` / `airplane_sa_surface_{resolution}.vtu` — Spalart-Allmaras volume (`Q_criterion`, `lambda2`, `delta_criterion`, `swirling_strength`, `vorticity`, `helicity`) & surface (`Cp`, `y_plus`, `tau_w`, `Cf`) fields.
- `monitor/telemetry.jsonl`, `monitor/telemetry.csv`, `monitor/status.json` — live residual & QoI convergence history.

## ParaView Wingtip-Vortex & `y+` Workflow
1. Open `airplane_sa_surface_{resolution}.vtu`:
   - Inspect **`y_plus`** and **`Cf`** directly on the fuselage, wing, and empennage, or color by **`Cp`** (Cool to Warm) and apply **Filters → Alphabetical → Reflect** (`Plane: Y Min`).
2. Open `airplane_sa_{resolution}.vtu`:
   - **Wingtip vortex core (`lambda2` / `Q` / `Delta`):** Apply **Contour** on **`Q_criterion`** (try `0.02`–`0.15`) or **`lambda2`** (try `-0.02` to `-0.10`), color by **`vorticity_x`** or **`swirling_strength`**, and **Reflect** (`Y Min`) to see both counter-rotating wingtip vortices.
   - **3D rolling streamlines:** Apply **Stream Tracer** with a **Point Cloud** seed at `(4.6, 7.2, 0.0)`, radius `0.45`, `40` points; color by **`vorticity_x`**.
   - **Wake slices:** Add **Slice** filters at `x = 6.0`, `x = 9.0`, and `x = 14.0` colored by **`vorticity_x`** or **`swirling_strength`**.
"""
    p = out_dir / "NOTES.md"
    p.write_text(notes, encoding="utf-8")
    return p


def solve_sa(
    geom: Geometry,
    wall_dist,
    be_vp: PETScBackend,
    be_scalar: PETScBackend,
    u_vec: NDArray[np.float64],
    rho: float,
    mu: float,
    y_wall: float,
    max_iter: int,
    out_path: Path,
    v_init: Optional[NDArray[np.float64]] = None,
    p_init: Optional[NDArray[np.float64]] = None,
    warm_start_vtu: Optional[Path] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict[str, Any]]:
    """Solve 3D steady Spalart-Allmaras with two-stage self-consistent Reichardt wall law."""
    nu = mu / rho
    nu_tilde_inf = 5.0 * nu
    dm = DOFManager(geom, [Field("v", 3), Field("p", 1), Field("nu_tilde", 1)])
    print(f"\n=== Spalart-Allmaras + Self-Consistent Wall Law (DOFs: {dm.n_dofs:,}, nu={nu:.3e}, y_wall={y_wall:.4f}) ===")

    mdb = MaterialDB()
    mdb.define_material("air", rho=rho, mu=mu)
    wf_mom = RANSNavierStokesForm(
        vel_field="v",
        pres_field="p",
        nu_tilde_field="nu_tilde",
        turb_model="spalart_allmaras",
        domains=("fluid",),
        rho=rho,
        mu=mu,
        stabilization=True,
        variable_viscosity_stabilization=True,
    )
    wf_wall = TurbulentWallLawBCForm(
        vel_field="v",
        domains=("aircraft_wall",),
        y_wall=y_wall,
        rho=rho,
        mu=mu,
        normal_penalty=50.0,
    )
    u_tau_est = 0.035 * float(np.linalg.norm(u_vec))
    nt_wall_stage1 = 0.41 * u_tau_est * y_wall
    wf_sa = SpalartAllmarasForm(
        vel_field="v",
        nu_tilde_field="nu_tilde",
        wall_distance=wall_dist,
        domains=("fluid",),
        rho=rho,
        mu=mu,
    )
    mdb.assign("fluid", wf_mom, "air")
    mdb.assign("aircraft_wall", wf_wall, "air")
    mdb.assign("fluid", wf_sa, "air")

    bcs_stage1 = [
        DirichletBC("v", boundaries=("inlet", "farfield"), value=u_vec),
        DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("nu_tilde", boundaries=("inlet", "farfield"), value=nu_tilde_inf),
        DirichletBC("nu_tilde", boundaries=("aircraft_wall",), value=nt_wall_stage1),
    ]

    if warm_start_vtu is not None and warm_start_vtu.exists():
        print(f"  [Warm-start] Interpolating (v, p, nu_tilde) from {warm_start_vtu}...")
        u0 = dm.initialize_vector(
            source_file=warm_start_vtu,
            transforms={"nu_tilde": lambda arr: np.clip(arr, 0.0, 2000.0 * nu)},
            bcs=bcs_stage1,
            bc_blend_radius=3.0 * y_wall,
            validate_meshes=True,
        )
    else:
        u0 = np.zeros(dm.n_dofs, dtype=np.float64)
        dm.insert_field(u0, "v", v_init.copy() if v_init is not None else np.broadcast_to(u_vec, (geom.n_nodes, 3)).copy())
        dm.insert_field(u0, "p", p_init.copy() if p_init is not None else np.zeros(geom.n_nodes, dtype=np.float64))
        dm.insert_field(u0, "nu_tilde", np.full(geom.n_nodes, nu_tilde_inf, dtype=np.float64))

    def _qoi_monitor(u_vec_cur: NDArray[np.float64]) -> Dict[str, float]:
        v_c = dm.extract_field(u_vec_cur, "v")
        p_c = dm.extract_field(u_vec_cur, "p")
        wd = compute_wall_diagnostics(geom, v_c, p_c, y_wall, rho, mu, u_vec)
        return {
            "y_plus_med": wd["y_plus_median"],
            "CL": wd["CL"],
            "CD": wd["CD_total"],
        }

    asm = Assembler(geom, dm, mdb, [wf_mom, wf_wall, wf_sa])

    # Stage 1: Coupled SA + Reichardt wall law with per-group PETSc backends + adaptive damping
    stage1_iters = max(4, max_iter - 4)
    solver1 = SegregatedCoupledSolver(
        asm,
        field_groups=[("v", "p"), ("nu_tilde",)],
        backends=[be_vp, be_scalar],
        max_iter=stage1_iters,
        rtol=2e-2,
        atol=1e-7,
        relaxations=(0.45, 0.60),
        pseudo_dts=(1.5, 1.5),
        inner_iters=(1, 1),
        field_bounds={"nu_tilde": (0.0, 2500.0 * nu)},
        warmup_groups=(0,),
        warmup_iters=2,
        adaptive_relaxation=True,
        monitor_dir=out_path / "monitor",
        telemetry_format="both",
        qoi_fn=_qoi_monitor,
        verbose=True,
    )
    last_u = [u0]
    try:
        u = solver1.solve(bcs=bcs_stage1, u0=u0, callback=lambda _i, _r, uc: last_u.__setitem__(0, uc))
    except RuntimeError as exc:
        print(f"  [SA Stage 1] Proceeding to Stage 2 polish: {exc}")
        u = last_u[0]

    # Stage 2: Update SA wall BC to local nu_tilde_w(x) = kappa * u_tau(x) * y_wall & polish
    v_s1 = dm.extract_field(u, "v")
    p_s1 = dm.extract_field(u, "p")
    wd_s1 = compute_wall_diagnostics(geom, v_s1, p_s1, y_wall, rho, mu, u_vec)
    print(
        f"  [SA Stage 1 wall check] y+ median={wd_s1['y_plus_median']:.1f}, "
        f"p95={wd_s1['y_plus_p95']:.1f}, max={wd_s1['y_plus_max']:.1f} | "
        f"Updating local nu_tilde_w(x) = kappa * u_tau(x) * y_wall..."
    )

    wall_nodes = wd_s1["wall_nodes"]
    wall_tree = cKDTree(geom.coords[wall_nodes])
    nt_wall_local = np.clip(0.41 * wd_s1["u_tau_nodal"][wall_nodes] * y_wall, nu_tilde_inf, 2000.0 * nu)

    def _nt_wall_fn(coords: NDArray[np.float64], _time: float = 0.0) -> NDArray[np.float64]:
        _, idx = wall_tree.query(coords)
        return nt_wall_local[idx]

    bcs_stage2 = [
        DirichletBC("v", boundaries=("inlet", "farfield"), value=u_vec),
        DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("nu_tilde", boundaries=("inlet", "farfield"), value=nu_tilde_inf),
        DirichletBC("nu_tilde", boundaries=("aircraft_wall",), value=_nt_wall_fn),
    ]

    solver2 = SegregatedCoupledSolver(
        asm,
        field_groups=[("v", "p"), ("nu_tilde",)],
        backends=[be_vp, be_scalar],
        max_iter=max(4, max_iter - stage1_iters + 2),
        rtol=1e-2,
        atol=1e-7,
        relaxations=(0.45, 0.65),
        pseudo_dts=(2.0, 2.0),
        inner_iters=(1, 1),
        field_bounds={"nu_tilde": (0.0, 2500.0 * nu)},
        adaptive_relaxation=True,
        verbose=True,
    )
    last_u2 = [u]
    try:
        u = solver2.solve(bcs=bcs_stage2, u0=u, callback=lambda _i, _r, uc: last_u2.__setitem__(0, uc))
    except RuntimeError as exc:
        print(f"  [SA Stage 2] Stopped at polish budget: {exc}")
        u = last_u2[0]

    v_sol = dm.extract_field(u, "v")
    p_sol = dm.extract_field(u, "p")
    nt_sol = dm.extract_field(u, "nu_tilde")
    turb_post = evaluate_turbulence_eddy_viscosity("spalart_allmaras", geom, dm, u, rho=rho, mu=mu)
    wall_diag = compute_wall_diagnostics(geom, v_sol, p_sol, y_wall, rho, mu, u_vec)
    return v_sol, p_sol, nt_sol, turb_post["viscosity_ratio"], wall_diag


def solve_sst(
    geom: Geometry,
    wall_dist,
    d_w_nodes: NDArray[np.float64],
    be_vp: PETScBackend,
    be_scalar: PETScBackend,
    u_vec: NDArray[np.float64],
    rho: float,
    mu: float,
    chord: float,
    y_wall: float,
    max_iter: int,
    v_init: Optional[NDArray[np.float64]] = None,
    p_init: Optional[NDArray[np.float64]] = None,
    mut_ratio_init: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Dict[str, Any]]:
    """Solve 3D steady Menter k-omega SST (log_omega=True) with per-group PETSc backends."""
    u_inf = float(np.linalg.norm(u_vec))
    k_inf = 1.5 * (0.01 * u_inf) ** 2
    omega_inf = max(5.0 * u_inf / chord, rho * k_inf / (20.0 * mu))
    u_tau_est = 0.035 * u_inf
    omega_wall = u_tau_est / (np.sqrt(0.09) * 0.41 * y_wall)

    dm = DOFManager(geom, [Field("v", 3), Field("p", 1), Field("k", 1), Field("omega", 1)])
    print(f"\n=== Menter k-omega SST (log_omega=True) + Wall Law (DOFs: {dm.n_dofs:,}) ===")

    mdb = MaterialDB()
    mdb.define_material("air", rho=rho, mu=mu)
    wf_mom = RANSNavierStokesForm(
        vel_field="v", pres_field="p", k_field="k", omega_field="omega",
        turb_model="k_omega_sst", wall_distance=wall_dist, domains=("fluid",),
        rho=rho, mu=mu, stabilization=True, variable_viscosity_stabilization=True, log_omega=True,
    )
    wf_wall = TurbulentWallLawBCForm(
        vel_field="v", domains=("aircraft_wall",), y_wall=y_wall, rho=rho, mu=mu, normal_penalty=50.0,
    )
    wf_sst = KOmegaSSTForm(
        vel_field="v", k_field="k", omega_field="omega", wall_distance=wall_dist,
        domains=("fluid",), rho=rho, mu=mu, log_omega=True,
    )
    mdb.assign("fluid", wf_mom, "air")
    mdb.assign("aircraft_wall", wf_wall, "air")
    mdb.assign("fluid", wf_sst, "air")

    lw_inf = float(np.log(omega_inf))
    lw_wall = float(np.log(omega_wall))
    lw_bounds = (float(np.log(0.2 * omega_inf)), float(np.log(20.0 * omega_wall)))
    bcs = [
        DirichletBC("v", boundaries=("inlet", "farfield"), value=u_vec),
        DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("k", boundaries=("inlet", "farfield"), value=k_inf),
        DirichletBC("omega", boundaries=("inlet", "farfield"), value=lw_inf),
        DirichletBC("omega", boundaries=("aircraft_wall",), value=lw_wall),
    ]

    w_init_phys = omega_inf + (omega_wall - omega_inf) * np.exp(-d_w_nodes / (4.0 * y_wall))
    lw_init = np.log(w_init_phys)
    if mut_ratio_init is not None:
        k_init = np.clip((mut_ratio_init * mu) * w_init_phys / rho, k_inf, 0.05 * u_inf * u_inf)
    else:
        k_init = np.full(geom.n_nodes, k_inf, dtype=np.float64)

    u = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u, "v", v_init.copy() if v_init is not None else np.broadcast_to(u_vec, (geom.n_nodes, 3)).copy())
    dm.insert_field(u, "p", p_init.copy() if p_init is not None else np.zeros(geom.n_nodes, dtype=np.float64))
    dm.insert_field(u, "k", k_init)
    dm.insert_field(u, "omega", lw_init)

    asm = Assembler(geom, dm, mdb, [wf_mom, wf_wall, wf_sst])
    solver = SegregatedCoupledSolver(
        asm,
        field_groups=[("v", "p"), ("k",), ("omega",)],
        backends=[be_vp, be_scalar, be_scalar],
        max_iter=max_iter,
        rtol=3e-2,
        atol=1e-7,
        relaxations=(0.40, 0.55, 0.55),
        pseudo_dts=(1.5, 0.5, 0.5),
        inner_iters=(1, 1, 1),
        field_bounds={"k": (1e-8, 0.10 * u_inf * u_inf), "omega": lw_bounds},
        warmup_groups=(1, 2),
        warmup_iters=2,
        adaptive_relaxation=True,
        verbose=True,
    )
    last_u = [u]
    try:
        u = solver.solve(bcs=bcs, u0=u, callback=lambda _i, _r, uc: last_u.__setitem__(0, uc))
    except RuntimeError as exc:
        print(f"  [SST] Stopped at budget: {exc}")
        u = last_u[0]

    v_sol = dm.extract_field(u, "v")
    p_sol = dm.extract_field(u, "p")
    k_sol = dm.extract_field(u, "k")
    w_sol = np.exp(np.clip(dm.extract_field(u, "omega"), -15.0, 25.0))
    turb_post = evaluate_turbulence_eddy_viscosity(
        "k_omega_sst", geom, dm, u, rho=rho, mu=mu, wall_distance=d_w_nodes, log_omega=True
    )
    wall_diag = compute_wall_diagnostics(geom, v_sol, p_sol, y_wall, rho, mu, u_vec)
    return v_sol, p_sol, k_sol, w_sol, turb_post["viscosity_ratio"], wall_diag


def run_airplane_rans(
    resolution: str = "coarse",
    model: str = "sa",
    alpha_deg: float = 8.0,
    re_chord: float = 1.0e6,
    max_iter: int = 16,
    warm_start: Optional[Path] = None,
    out_dir: Path | str = "examples/results/airplane_rans_3d",
) -> None:
    """Build the 3D airplane O-grid mesh and run SA (and optionally SST) at cruise Re."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Building 3D all-hex O-grid airplane mesh (resolution={resolution!r})...")
    geom, stats = build_airplane_ogrid_mesh(resolution=resolution)
    quality = geom.check_quality()
    if not quality.is_valid:
        raise RuntimeError(f"Mesh invalid: {len(quality.inverted_elements)} inverted elements.")
    h_n_med, _ = compute_ogrid_first_layer_thickness(geom)
    y_wall = 0.5 * h_n_med
    print(
        f"  Nodes: {int(stats['n_nodes']):,} | Hex8: {int(stats['n_hex']):,} | "
        f"Scaled Jacobian median={stats['median_scaled_j']:.3f} | "
        f"O-grid h_n_med={h_n_med:.4f} -> y_wall={y_wall:.4f}"
    )

    t0 = time.perf_counter()
    wall_dist = make_wall_distance_callable(geom, wall_boundaries=("aircraft_wall",), wall_offset=y_wall)
    d_w_nodes = wall_dist(geom.coords)
    print(f"  Exact 3D wall distance (wall_offset={y_wall:.4f}) precomputed in {time.perf_counter() - t0:.2f} s.")

    rho = 1.0
    u_inf = 1.0
    chord = 1.6
    alpha = np.deg2rad(alpha_deg)
    u_vec = np.array([u_inf * np.cos(alpha), 0.0, u_inf * np.sin(alpha)], dtype=np.float64)
    mu = rho * u_inf * chord / re_chord
    print(f"  Cruise flow: U_inf={u_inf:.2f}, alpha={alpha_deg:.1f} deg, Re_c={re_chord:.2e}, mu={mu:.3e}")

    v_pot, p_pot = None, None
    if warm_start is None:
        t_pot = time.perf_counter()
        v_pot, p_pot = compute_potential_flow_init(geom, u_vec, rho=rho)
        print(
            f"  Potential-flow init in {time.perf_counter() - t_pot:.2f} s: "
            f"|v| in [{np.min(np.linalg.norm(v_pot, axis=1)):.3f}, {np.max(np.linalg.norm(v_pot, axis=1)):.3f}]"
        )

    be_vp, be_scalar = _configure_petsc_backends()
    results: Dict[str, Dict[str, float]] = {}
    v_sa: Optional[NDArray[np.float64]] = None
    p_sa: Optional[NDArray[np.float64]] = None
    mut_sa: Optional[NDArray[np.float64]] = None

    if model in ("sa", "both"):
        t_sa = time.perf_counter()
        v_sa, p_sa, nt_sa, mut_sa, wd_sa = solve_sa(
            geom, wall_dist, be_vp, be_scalar, u_vec, rho, mu, y_wall, max_iter, out_path,
            v_init=v_pot, p_init=p_pot, warm_start_vtu=warm_start,
        )
        elapsed_sa = time.perf_counter() - t_sa
        vol_vtu, surf_vtu, metrics_sa = _export_solution_vtu(
            out_path, "sa", resolution, geom, v_sa, p_sa, mut_sa, d_w_nodes, wd_sa,
            rho, u_inf, {"nu_tilde": nt_sa},
        )
        metrics_sa["elapsed_s"] = elapsed_sa
        results["sa"] = metrics_sa
        print(
            f"  [SA] Done in {elapsed_sa:.1f} s | y+ med={metrics_sa['y_plus_median']:.1f} (p95={metrics_sa['y_plus_p95']:.1f}) | "
            f"CL={metrics_sa['CL']:.3f}, CD={metrics_sa['CD_total']:.4f} | "
            f"Wingtip wake: |omega_x|={metrics_sa['wake_max_omega_x']:.2f}, Q={metrics_sa['wake_max_q']:.3f}, "
            f"lambda2={metrics_sa['wake_min_lambda2']:.3f}, lambda_ci={metrics_sa['wake_max_lambda_ci']:.3f}"
        )
        print(f"  [SA] Exported: {vol_vtu}, {surf_vtu}")

    if model in ("sst", "both"):
        t_sst = time.perf_counter()
        v_sst, p_sst, k_sst, w_sst, mut_sst, wd_sst = solve_sst(
            geom, wall_dist, d_w_nodes, be_vp, be_scalar, u_vec, rho, mu, chord, y_wall, max_iter,
            v_init=v_sa if v_sa is not None else v_pot,
            p_init=p_sa if p_sa is not None else p_pot,
            mut_ratio_init=mut_sa,
        )
        elapsed_sst = time.perf_counter() - t_sst
        vol_vtu, surf_vtu, metrics_sst = _export_solution_vtu(
            out_path, "sst", resolution, geom, v_sst, p_sst, mut_sst, d_w_nodes, wd_sst,
            rho, u_inf, {"k": k_sst, "omega": w_sst},
        )
        metrics_sst["elapsed_s"] = elapsed_sst
        results["sst"] = metrics_sst
        print(
            f"  [SST] Done in {elapsed_sst:.1f} s | y+ med={metrics_sst['y_plus_median']:.1f} | "
            f"Wingtip wake: |omega_x|={metrics_sst['wake_max_omega_x']:.2f}, Q={metrics_sst['wake_max_q']:.3f}"
        )
        print(f"  [SST] Exported: {vol_vtu}, {surf_vtu}")

    notes_path = _write_notes(out_path, resolution, stats, alpha_deg, re_chord, y_wall, results)
    print(f"\nParaView guide written to: {notes_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D steady turbulent RANS (SA + self-consistent wall law) over an airplane.")
    parser.add_argument("--resolution", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--model", choices=("sa", "sst", "both"), default="sa")
    parser.add_argument("--alpha", type=float, default=8.0, help="Angle of attack in degrees (default: 8.0).")
    parser.add_argument("--re", type=float, default=1.0e6, help="Chord Reynolds number (default: 1e6).")
    parser.add_argument("--max-iter", type=int, default=16, help="Max segregated iterations per model.")
    parser.add_argument("--warm-start", type=Path, default=None, help="Optional VTU file for mesh-to-mesh warm-start.")
    parser.add_argument("--mesh-only", action="store_true", help="Export mesh preview VTU files without solving.")
    args = parser.parse_args()

    if args.mesh_only:
        export_airplane_mesh_preview(resolution=args.resolution)
    else:
        run_airplane_rans(
            resolution=args.resolution,
            model=args.model,
            alpha_deg=args.alpha,
            re_chord=args.re,
            max_iter=args.max_iter,
            warm_start=args.warm_start,
        )
