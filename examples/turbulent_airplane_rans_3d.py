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

"""3D steady turbulent RANS flow over an idealized airplane (SA & k-omega SST + wall law).

Demonstrates:
- Conformal 3D all-hex O-grid mesh with hemispherical nose, cylindrical fuselage,
  cosine-clustered straight constant-chord wing, funnel aft taper, and empennage
  (supports ``--resolution coarse`` and ``--resolution fine``).
- High-Reynolds incompressible cruise regime (``Re_c = 1e6``, far below transonic)
  solved **directly at target Re** (no low-Re continuation) using Reichardt's
  smooth law of the wall (``TurbulentWallLawBCForm``) with weak impermeability.
- Symmetry boundary condition on ``y = 0`` (``v_y = 0`` + natural zero shear/flux).
- Freestream tilted at angle of attack ``alpha = 7 deg`` to generate lift and a
  trailing 3D wingtip vortex without skewing the structured hex mesh.
- Two-model comparison on the same geometry and Reynolds number:
    1. Steady Spalart-Allmaras (``RANSNavierStokesForm`` + ``SpalartAllmarasForm``)
    2. Steady Menter k-omega SST (``RANSNavierStokesForm`` + ``KOmegaSSTForm``),
       initialized directly from the converged SA ``(v, p)`` solution.
- Exports volume & surface VTU files with ``Cp``, ``eddy_viscosity_ratio``,
  3D vorticity ``omega = curl(v)``, streamwise vorticity ``vorticity_x``, and
  ``Q_criterion`` for ParaView wingtip-vortex visualization.

Usage:
    python examples/turbulent_airplane_rans_3d.py                        # coarse, SA then SST
    python examples/turbulent_airplane_rans_3d.py --model sa             # SA only
    python examples/turbulent_airplane_rans_3d.py --resolution fine      # fine mesh (~116k hex8)
    python examples/turbulent_airplane_rans_3d.py --mesh-only            # preview mesh only
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, Optional, Tuple
import numpy as np
from numpy.typing import NDArray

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
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
)
from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
from awkt.io.vtk_writer import write_vtu
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element
from examples.airplane_mesh import build_airplane_ogrid_mesh, export_airplane_mesh_preview


def compute_potential_flow_init(
    geometry: Geometry,
    u_vec: NDArray[np.float64],
    rho: float = 1.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute inviscid potential-flow ``(v_pot, p_pot)`` via one 3D Laplace solve (Hybrid Init).

    Solves ``lap(phi) = 0`` with ``phi = u_vec . x`` on farfield/inlet/outlet and natural
    impermeability ``dphi/dn = 0`` on ``aircraft_wall`` and ``symmetry``. Gives a smooth,
    divergence-free initial velocity tangent to the entire airplane in ~2 seconds.
    """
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


def compute_vorticity_and_q_criterion(
    geometry: Geometry,
    velocity: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project 3D vorticity ``omega = curl(v)`` and ``Q = 0.5*(||Omega||^2 - ||S||^2)`` to nodes."""
    n_nodes = geometry.n_nodes
    omega_num = np.zeros((n_nodes, 3), dtype=np.float64)
    q_num = np.zeros(n_nodes, dtype=np.float64)
    vol_w = np.zeros(n_nodes, dtype=np.float64)

    for blk in geometry.blocks:
        if blk.ref_dim != 3:
            continue
        ref = get_reference_element(blk.cell_type)
        qr = get_quadrature(blk.cell_type, 2)
        N_mat = ref.shape_functions(qr.points)  # (Q, N)
        dN_ref = ref.shape_gradients(qr.points)  # (Q, N, 3)
        conn = blk.connectivity  # (E, N)
        grad_N, jxw, _ = compute_volume_kinematics_numba(geometry.coords, conn, N_mat, dN_ref, qr.weights)

        v_elem = velocity[conn]  # (E, N, 3)
        grad_v = np.einsum("eqaj,eai->eqij", grad_N, v_elem)

        wx = grad_v[..., 2, 1] - grad_v[..., 1, 2]
        wy = grad_v[..., 0, 2] - grad_v[..., 2, 0]
        wz = grad_v[..., 1, 0] - grad_v[..., 0, 1]
        omega_qp = np.stack((wx, wy, wz), axis=-1)

        S = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        Om = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
        q_qp = 0.5 * (np.sum(Om * Om, axis=(-2, -1)) - np.sum(S * S, axis=(-2, -1)))

        w_ea = np.einsum("qa,eq->ea", N_mat, jxw)
        om_ea = np.einsum("qa,eqi,eq->eai", N_mat, omega_qp, jxw)
        q_ea = np.einsum("qa,eq,eq->ea", N_mat, q_qp, jxw)

        flat = conn.ravel()
        np.add.at(vol_w, flat, w_ea.ravel())
        for c in range(3):
            np.add.at(omega_num[:, c], flat, om_ea[:, :, c].ravel())
        np.add.at(q_num, flat, q_ea.ravel())

    inv_w = 1.0 / np.maximum(vol_w, 1e-30)
    return omega_num * inv_w[:, None], q_num * inv_w


def _configure_petsc_backend() -> PETScBackend:
    """Configure PETSc GMRES(120) + ILU(1) with RCM ordering for 3D saddle-point RANS."""
    try:
        from petsc4py import PETSc
    except ImportError as exc:
        raise RuntimeError(
            "3D airplane RANS requires PETSc (petsc4py). Install it with `pip install -e .[petsc]`."
        ) from exc

    opts = PETSc.Options()
    opts["ksp_gmres_restart"] = 150
    opts["pc_factor_levels"] = 1
    opts["pc_factor_mat_ordering_type"] = "rcm"
    opts["pc_factor_shift_type"] = "nonzero"
    opts["pc_factor_shift_amount"] = 1e-10
    return PETScBackend(ksp_type="gmres", pc_type="ilu", rtol=1e-4, atol=1e-8, max_it=1200)


def _export_solution_vtu(
    out_path: Path,
    tag: str,
    resolution: str,
    geom: Geometry,
    v_sol: NDArray[np.float64],
    p_sol: NDArray[np.float64],
    mut_ratio: NDArray[np.float64],
    d_w_nodes: NDArray[np.float64],
    rho: float,
    u_inf: float,
    extra_point_data: Dict[str, NDArray[np.float64]],
) -> Tuple[Path, Path, Dict[str, float]]:
    """Compute Cp, vorticity, and Q-criterion and export volume + surface VTU files."""
    cp = p_sol / (0.5 * rho * u_inf * u_inf)
    omega, q_crit = compute_vorticity_and_q_criterion(geom, v_sol)
    omega_mag = np.linalg.norm(omega, axis=1)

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
            "eddy_viscosity_ratio": mut_ratio,
            "vorticity_mag": omega_mag,
        },
        min_dim=2,
    )
    metrics = {
        "max_omega_x": float(np.max(np.abs(omega[:, 0]))),
        "max_q": float(np.max(q_crit)),
        "max_mut_ratio": float(np.max(mut_ratio)),
        "cp_min": float(np.min(cp)),
        "cp_max": float(np.max(cp)),
    }
    return vol_vtu, surf_vtu, metrics


def _write_notes(
    out_dir: Path,
    resolution: str,
    stats: Dict[str, float],
    alpha_deg: float,
    re_chord: float,
    results: Dict[str, Dict[str, float]],
) -> Path:
    """Write ``NOTES.md`` comparing SA and k-omega SST outputs and ParaView steps."""
    rows = []
    for tag, m in results.items():
        rows.append(
            f"| `{tag.upper()}` | `{m['elapsed_s']:.1f} s` | `{m['cp_min']:.2f}` to `{m['cp_max']:.2f}` "
            f"| `{m['max_omega_x']:.2f}` | `{m['max_q']:.2f}` | `{m['max_mut_ratio']:.1f}` |"
        )
    table = "\n".join(rows)
    notes = f"""# 3D Airplane High-Reynolds RANS Results (`resolution={resolution}`)

## Setup
- **Mesh:** `{int(stats['n_hex']):,}` conformal `hex8` cells (`{int(stats['n_nodes']):,}` nodes), half-aircraft (`y >= 0`) with 3D O-grid boundary-layer shell (`median scaled_jacobian = {stats['median_scaled_j']:.3f}`).
- **Cruise flow:** Incompressible (`M ~ 0.30`), `U_inf = 1.0`, `alpha = {alpha_deg:.1f} deg`, wing chord `c = 1.6`, `Re_c = {re_chord:.2e}`.
- **Wall treatment:** Reichardt smooth law of the wall (`TurbulentWallLawBCForm`) with weak impermeability (`v . n = 0`) — solved directly at target `Re_c` without low-Re continuation.

## Model Comparison

| Model | Wall Time | `Cp` Range | Peak `|omega_x|` | Peak `Q_criterion` | Peak `mu_t / mu` |
| :--- | :---: | :---: | :---: | :---: | :---: |
{table}

## Output Files
- `airplane_sa_{resolution}.vtu` / `airplane_sa_surface_{resolution}.vtu` — Spalart-Allmaras volume & surface fields.
- `airplane_sst_{resolution}.vtu` / `airplane_sst_surface_{resolution}.vtu` — Menter k-omega SST volume & surface fields (warm-started from the SA `(v, p)` solution).

## ParaView Wingtip-Vortex Workflow
1. Open `airplane_sa_surface_{resolution}.vtu` (or `sst`), color by **`Cp`** (Cool to Warm), and apply **Filters → Alphabetical → Reflect** (`Plane: Y Min`) to view the full aircraft.
2. Open `airplane_sa_{resolution}.vtu` (or `sst`):
   - **Wingtip vortex tube:** Apply **Contour** on **`Q_criterion`** (try `0.02` to `0.15`), color by **`vorticity_x`**, and **Reflect** (`Y Min`) to see both counter-rotating wingtip vortices.
   - **3D rolling streamlines:** Apply **Stream Tracer** with a **Point Cloud** seed at `(4.6, 7.2, 0.0)`, radius `0.45`, `40` points; color by **`vorticity_x`** or **`velocity`** magnitude.
   - **Wake slices:** Add **Slice** filters at `x = 6.0`, `x = 10.0`, and `x = 16.0` colored by **`vorticity_x`** or **`eddy_viscosity_ratio`**.
"""
    p = out_dir / "NOTES.md"
    p.write_text(notes, encoding="utf-8")
    return p


def solve_sa(
    geom: Geometry,
    wall_dist,
    d_w_nodes: NDArray[np.float64],
    backend: PETScBackend,
    u_vec: NDArray[np.float64],
    rho: float,
    mu: float,
    y_wall: float,
    max_iter: int,
    v_init: Optional[NDArray[np.float64]] = None,
    p_init: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve 3D steady Spalart-Allmaras directly at target Re with Reichardt wall law."""
    nu = mu / rho
    nu_tilde_inf = 5.0 * nu
    dm = DOFManager(geom, [Field("v", 3), Field("p", 1), Field("nu_tilde", 1)])
    print(f"\n=== Spalart-Allmaras + Wall Law (DOFs: {dm.n_dofs:,}, nu={nu:.3e}, y_wall={y_wall}) ===")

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
    # Wall-law offset: with TurbulentWallLawBCForm(y_wall), the computational wall sits at
    # distance y_wall from the physical no-slip wall (avoids 1/d_w^2 = 1e16 singularity at d_w=0)
    def wall_dist_eff(c: NDArray[np.float64]) -> NDArray[np.float64]:
        return wall_dist(c) + y_wall

    u_tau_est = 0.035 * float(np.linalg.norm(u_vec))
    nt_wall = 0.41 * u_tau_est * y_wall
    wf_sa = SpalartAllmarasForm(
        vel_field="v",
        nu_tilde_field="nu_tilde",
        wall_distance=wall_dist_eff,
        domains=("fluid",),
        rho=rho,
        mu=mu,
    )
    mdb.assign("fluid", wf_mom, "air")
    mdb.assign("aircraft_wall", wf_wall, "air")
    mdb.assign("fluid", wf_sa, "air")

    bcs = [
        DirichletBC("v", boundaries=("inlet", "farfield"), value=u_vec),
        DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("nu_tilde", boundaries=("inlet", "farfield"), value=nu_tilde_inf),
        DirichletBC("nu_tilde", boundaries=("aircraft_wall",), value=nt_wall),
    ]

    u = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u, "v", v_init.copy() if v_init is not None else np.broadcast_to(u_vec, (geom.n_nodes, 3)).copy())
    dm.insert_field(u, "p", p_init.copy() if p_init is not None else np.zeros(geom.n_nodes, dtype=np.float64))
    dm.insert_field(u, "nu_tilde", np.full(geom.n_nodes, nu_tilde_inf, dtype=np.float64))

    asm = Assembler(geom, dm, mdb, [wf_mom, wf_wall, wf_sa])
    solver = SegregatedCoupledSolver(
        asm,
        field_groups=[("v", "p"), ("nu_tilde",)],
        backend=backend,
        max_iter=max_iter,
        rtol=3e-2,
        atol=1e-7,
        relaxations=(0.45, 0.55),
        pseudo_dts=(2.0, 2.0),
        inner_iters=(1, 1),
        field_bounds={"nu_tilde": (0.0, 2000.0 * nu)},
        verbose=True,
    )
    u = solver.solve(bcs=bcs, u0=u)

    v_sol = dm.extract_field(u, "v")
    p_sol = dm.extract_field(u, "p")
    nt_sol = dm.extract_field(u, "nu_tilde")
    turb_post = evaluate_turbulence_eddy_viscosity("spalart_allmaras", geom, dm, u, rho=rho, mu=mu)
    return v_sol, p_sol, nt_sol, turb_post["viscosity_ratio"]


def solve_sst(
    geom: Geometry,
    wall_dist,
    d_w_nodes: NDArray[np.float64],
    backend: PETScBackend,
    u_vec: NDArray[np.float64],
    rho: float,
    mu: float,
    chord: float,
    y_wall: float,
    max_iter: int,
    v_init: Optional[NDArray[np.float64]] = None,
    p_init: Optional[NDArray[np.float64]] = None,
    mut_ratio_init: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve 3D steady Menter k-omega SST at target Re with Reichardt wall law."""
    u_inf = float(np.linalg.norm(u_vec))
    # Standard external-aero freestream turbulence (I = 1%, mu_t/mu ~ 20)
    k_inf = 1.5 * (0.01 * u_inf) ** 2
    omega_inf = max(5.0 * u_inf / chord, rho * k_inf / (20.0 * mu))
    # Wall-law omega at first cell y_wall: u_tau / (sqrt(beta*) * kappa * y_wall)
    u_tau_est = 0.035 * u_inf
    omega_wall = u_tau_est / (np.sqrt(0.09) * 0.41 * y_wall)

    dm = DOFManager(geom, [Field("v", 3), Field("p", 1), Field("k", 1), Field("omega", 1)])
    print(
        f"\n=== Menter k-omega SST + Wall Law (DOFs: {dm.n_dofs:,}, "
        f"k_inf={k_inf:.2e}, omega_inf={omega_inf:.2f}, omega_wall={omega_wall:.2f}) ==="
    )

    def wall_dist_eff(c: NDArray[np.float64]) -> NDArray[np.float64]:
        return wall_dist(c) + y_wall

    mdb = MaterialDB()
    mdb.define_material("air", rho=rho, mu=mu)
    wf_mom = RANSNavierStokesForm(
        vel_field="v",
        pres_field="p",
        k_field="k",
        omega_field="omega",
        turb_model="k_omega_sst",
        wall_distance=wall_dist_eff,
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
    wf_sst = KOmegaSSTForm(
        vel_field="v",
        k_field="k",
        omega_field="omega",
        wall_distance=wall_dist_eff,
        domains=("fluid",),
        rho=rho,
        mu=mu,
    )
    mdb.assign("fluid", wf_mom, "air")
    mdb.assign("aircraft_wall", wf_wall, "air")
    mdb.assign("fluid", wf_sst, "air")

    bcs = [
        DirichletBC("v", boundaries=("inlet", "farfield"), value=u_vec),
        DirichletBC("v", boundaries=("symmetry",), components=(1,), value=0.0),
        DirichletBC("p", boundaries=("outlet",), value=0.0),
        DirichletBC("k", boundaries=("inlet", "farfield"), value=k_inf),
        DirichletBC("omega", boundaries=("inlet", "farfield"), value=omega_inf),
        DirichletBC("omega", boundaries=("aircraft_wall",), value=omega_wall),
    ]

    # Warm-start (k, omega) smoothly from SA eddy viscosity so mu_t_SST matches mu_t_SA at iter 0
    w_init = omega_inf + (omega_wall - omega_inf) * np.exp(-d_w_nodes / (4.0 * y_wall))
    if mut_ratio_init is not None:
        k_init = np.clip((mut_ratio_init * mu) * w_init / rho, k_inf, 0.05 * u_inf * u_inf)
    else:
        k_init = np.full(geom.n_nodes, k_inf, dtype=np.float64)

    u = np.zeros(dm.n_dofs, dtype=np.float64)
    dm.insert_field(u, "v", v_init.copy() if v_init is not None else np.broadcast_to(u_vec, (geom.n_nodes, 3)).copy())
    dm.insert_field(u, "p", p_init.copy() if p_init is not None else np.zeros(geom.n_nodes, dtype=np.float64))
    dm.insert_field(u, "k", k_init)
    dm.insert_field(u, "omega", w_init)

    asm = Assembler(geom, dm, mdb, [wf_mom, wf_wall, wf_sst])
    # Step 1: Equilibrate (k, omega) implicitly on the frozen SA velocity field (3 fast scalar sweeps)
    print("  [SST] Pre-equilibrating (k, omega) on frozen velocity field...")
    kw_warmup = SegregatedCoupledSolver(
        asm,
        field_groups=[("k", "omega")],
        backend=backend,
        max_iter=4,
        rtol=5e-2,
        atol=1e-7,
        relaxations=(0.60,),
        pseudo_dts=(0.50,),
        inner_iters=(1,),
        field_bounds={"k": (1e-8, 0.25 * u_inf * u_inf), "omega": (1e-2, 500.0 * omega_wall)},
        verbose=True,
    )
    last_u = [u]
    try:
        u = kw_warmup.solve(bcs=bcs, u0=u, callback=lambda _i, _r, uc: last_u.__setitem__(0, uc))
    except RuntimeError:
        u = last_u[0]

    # Step 2: Coupled segregated Newton over [("v", "p"), ("k", "omega")]
    print("  [SST] Running coupled (v, p) <-> (k, omega) sweeps...")
    solver = SegregatedCoupledSolver(
        asm,
        field_groups=[("v", "p"), ("k", "omega")],
        backend=backend,
        max_iter=max_iter,
        rtol=5e-2,
        atol=1e-7,
        relaxations=(0.50, 0.55),
        pseudo_dts=(2.0, 0.50),
        inner_iters=(1, 1),
        field_bounds={"k": (1e-8, 0.25 * u_inf * u_inf), "omega": (1e-2, 500.0 * omega_wall)},
        verbose=True,
    )
    u = solver.solve(bcs=bcs, u0=u)

    v_sol = dm.extract_field(u, "v")
    p_sol = dm.extract_field(u, "p")
    k_sol = dm.extract_field(u, "k")
    w_sol = dm.extract_field(u, "omega")
    turb_post = evaluate_turbulence_eddy_viscosity(
        "k_omega_sst", geom, dm, u, rho=rho, mu=mu, wall_distance=d_w_nodes
    )
    return v_sol, p_sol, k_sol, w_sol, turb_post["viscosity_ratio"]


def run_airplane_rans(
    resolution: str = "coarse",
    model: str = "both",
    alpha_deg: float = 7.0,
    re_chord: float = 1.0e6,
    max_iter: int = 16,
    out_dir: Path | str = "examples/results/airplane_rans_3d",
) -> None:
    """Build the 3D airplane O-grid mesh and run SA and/or k-omega SST at cruise Re."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Building 3D all-hex O-grid airplane mesh (resolution={resolution!r})...")
    geom, stats = build_airplane_ogrid_mesh(resolution=resolution)
    quality = geom.check_quality()
    if not quality.is_valid:
        raise RuntimeError(f"Mesh invalid: {len(quality.inverted_elements)} inverted elements.")
    print(
        f"  Nodes: {int(stats['n_nodes']):,} | Hex8: {int(stats['n_hex']):,} | "
        f"Scaled Jacobian median={stats['median_scaled_j']:.3f}, p05={stats['p05_scaled_j']:.3f}"
    )

    t0 = time.perf_counter()
    wall_dist = make_wall_distance_callable(geom, wall_boundaries=("aircraft_wall",))
    d_w_nodes = wall_dist(geom.coords)
    print(f"  Exact 3D wall distance precomputed in {time.perf_counter() - t0:.2f} s.")

    rho = 1.0
    u_inf = 1.0
    chord = 1.6
    alpha = np.deg2rad(alpha_deg)
    u_vec = np.array([u_inf * np.cos(alpha), 0.0, u_inf * np.sin(alpha)], dtype=np.float64)
    mu = rho * u_inf * chord / re_chord
    y_wall = 0.015 if resolution == "coarse" else 0.008
    print(f"  Cruise flow: U_inf={u_inf:.2f}, alpha={alpha_deg:.1f} deg, Re_c={re_chord:.2e}, mu={mu:.3e}")

    t_pot = time.perf_counter()
    v_pot, p_pot = compute_potential_flow_init(geom, u_vec, rho=rho)
    print(
        f"  Potential-flow init in {time.perf_counter() - t_pot:.2f} s: "
        f"|v| in [{np.min(np.linalg.norm(v_pot, axis=1)):.3f}, {np.max(np.linalg.norm(v_pot, axis=1)):.3f}]"
    )

    backend = _configure_petsc_backend()
    results: Dict[str, Dict[str, float]] = {}
    v_sa: Optional[NDArray[np.float64]] = None
    p_sa: Optional[NDArray[np.float64]] = None
    mut_sa: Optional[NDArray[np.float64]] = None

    if model in ("sa", "both"):
        t_sa = time.perf_counter()
        v_sa, p_sa, nt_sa, mut_sa = solve_sa(
            geom, wall_dist, d_w_nodes, backend, u_vec, rho, mu, y_wall, max_iter,
            v_init=v_pot, p_init=p_pot,
        )
        elapsed_sa = time.perf_counter() - t_sa
        vol_vtu, surf_vtu, metrics_sa = _export_solution_vtu(
            out_path, "sa", resolution, geom, v_sa, p_sa, mut_sa, d_w_nodes, rho, u_inf, {"nu_tilde": nt_sa}
        )
        metrics_sa["elapsed_s"] = elapsed_sa
        results["sa"] = metrics_sa
        print(
            f"  [SA] Done in {elapsed_sa:.1f} s | Cp=[{metrics_sa['cp_min']:.2f}, {metrics_sa['cp_max']:.2f}] | "
            f"Peak |omega_x|={metrics_sa['max_omega_x']:.2f}, Q={metrics_sa['max_q']:.2f}, mu_t/mu={metrics_sa['max_mut_ratio']:.1f}"
        )
        print(f"  [SA] Exported: {vol_vtu}, {surf_vtu}")

    if model in ("sst", "both"):
        # If running --model sst standalone, warm-start from existing SA VTU if available
        sa_vtu_path = out_path / f"airplane_sa_{resolution}.vtu"
        if v_sa is None and sa_vtu_path.exists():
            import meshio

            m_sa = meshio.read(sa_vtu_path)
            if m_sa.points.shape[0] == geom.n_nodes:
                v_sa = np.asarray(m_sa.point_data["velocity"], dtype=np.float64)
                p_sa = np.asarray(m_sa.point_data["pressure"], dtype=np.float64).ravel()
                mut_sa = np.asarray(m_sa.point_data["eddy_viscosity_ratio"], dtype=np.float64).ravel()
                print(f"  Loaded SA (v, p, mu_t/mu) warm-start from {sa_vtu_path}")
        t_sst = time.perf_counter()
        v_sst, p_sst, k_sst, w_sst, mut_sst = solve_sst(
            geom, wall_dist, d_w_nodes, backend, u_vec, rho, mu, chord, y_wall, max_iter,
            v_init=v_sa if v_sa is not None else v_pot,
            p_init=p_sa if p_sa is not None else p_pot,
            mut_ratio_init=mut_sa,
        )
        elapsed_sst = time.perf_counter() - t_sst
        vol_vtu, surf_vtu, metrics_sst = _export_solution_vtu(
            out_path, "sst", resolution, geom, v_sst, p_sst, mut_sst, d_w_nodes, rho, u_inf,
            {"k": k_sst, "omega": w_sst},
        )
        metrics_sst["elapsed_s"] = elapsed_sst
        results["sst"] = metrics_sst
        print(
            f"  [SST] Done in {elapsed_sst:.1f} s | Cp=[{metrics_sst['cp_min']:.2f}, {metrics_sst['cp_max']:.2f}] | "
            f"Peak |omega_x|={metrics_sst['max_omega_x']:.2f}, Q={metrics_sst['max_q']:.2f}, mu_t/mu={metrics_sst['max_mut_ratio']:.1f}"
        )
        print(f"  [SST] Exported: {vol_vtu}, {surf_vtu}")

    notes_path = _write_notes(out_path, resolution, stats, alpha_deg, re_chord, results)
    print(f"\nParaView guide written to: {notes_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D steady turbulent RANS (SA & SST + wall law) over an airplane.")
    parser.add_argument("--resolution", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--model", choices=("sa", "sst", "both"), default="both")
    parser.add_argument("--alpha", type=float, default=7.0, help="Angle of attack in degrees (default: 7.0).")
    parser.add_argument("--re", type=float, default=1.0e6, help="Chord Reynolds number (default: 1e6).")
    parser.add_argument("--max-iter", type=int, default=16, help="Max segregated iterations per model.")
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
        )
