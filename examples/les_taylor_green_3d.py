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

"""Example: 3D Taylor-Green vortex decay with WALE Large Eddy Simulation (LES).

Problem setup
-------------
Domain:
    3D symmetric box ``[0, pi]^3`` discretized with structured ``hex8`` elements
    (``nx = ny = nz = 8`` -> 512 hexahedra, 729 nodes).
Initial condition (Taylor-Green vortex at ``U_0 = 1.0`` m/s):
    - ``v_x =  U_0 * sin(x) * cos(y) * cos(z)``
    - ``v_y = -U_0 * cos(x) * sin(y) * cos(z)``
    - ``v_z = 0``
    - ``p   = (rho * U_0^2 / 16) * (cos(2x) + cos(2y)) * (cos(2z) + 2)``
Fluid & turbulence model:
    ``rho = 1.0`` kg/m^3, molecular viscosity ``mu = 1e-3`` Pa*s (``Re = rho * U_0 * L / mu = 1000``
    for ``L = 1`` m), modeled with :class:`awkt.LESNavierStokesForm` using the
    **WALE** (Wall-Adapting Local Eddy-viscosity) subgrid-scale closure (``C_w = 0.325``).
Boundary conditions:
    Free-slip symmetry conditions on all six faces (``v . n = 0``) plus a single
    pressure reference pin ``p = 0`` Pa at the corner ``(0, 0, 0)``.

Exports transient ``.vtu`` snapshots, a ``les_taylor_green_3d.pvd`` collection,
and ``NOTES.md`` inside ``examples/results/les_taylor_green_3d/``.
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
    LESNavierStokesForm,
    MaterialDB,
    SciPyBackend,
    TransientSolver,
    write_pvd,
    write_vtu,
)


def build_tgv_cube_mesh(n: int = 8, length: float = float(np.pi)) -> Geometry:
    """Build a structured ``hex8`` mesh on ``[0, length]^3`` with face & pin tags."""
    lin = np.linspace(0.0, length, n + 1)
    X, Y, Z = np.meshgrid(lin, lin, lin, indexing="ij")
    coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))

    def idx(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return i * (n + 1) * (n + 1) + j * (n + 1) + k

    ii, jj, kk = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    n0 = idx(ii, jj, kk).ravel()
    n1 = idx(ii + 1, jj, kk).ravel()
    n2 = idx(ii + 1, jj + 1, kk).ravel()
    n3 = idx(ii, jj + 1, kk).ravel()
    n4 = idx(ii, jj, kk + 1).ravel()
    n5 = idx(ii + 1, jj, kk + 1).ravel()
    n6 = idx(ii + 1, jj + 1, kk + 1).ravel()
    n7 = idx(ii, jj + 1, kk + 1).ravel()
    hexes = np.column_stack((n0, n1, n2, n3, n4, n5, n6, n7)).astype(np.int64)

    quad_blocks: list[np.ndarray] = []
    q_tags: list[np.ndarray] = []

    def add_face(i_arr, j_arr, k_arr, o1, o2, o3, tag_id: int) -> None:
        a, b = np.meshgrid(o1, o2, indexing="ij")
        _ = o3
        if isinstance(i_arr, int):
            p0 = idx(np.full_like(a, i_arr), a, b).ravel()
            p1 = idx(np.full_like(a, i_arr), a + 1, b).ravel()
            p2 = idx(np.full_like(a, i_arr), a + 1, b + 1).ravel()
            p3 = idx(np.full_like(a, i_arr), a, b + 1).ravel()
        elif isinstance(j_arr, int):
            p0 = idx(a, np.full_like(a, j_arr), b).ravel()
            p1 = idx(a + 1, np.full_like(a, j_arr), b).ravel()
            p2 = idx(a + 1, np.full_like(a, j_arr), b + 1).ravel()
            p3 = idx(a, np.full_like(a, j_arr), b + 1).ravel()
        else:
            p0 = idx(a, b, np.full_like(a, k_arr)).ravel()
            p1 = idx(a + 1, b, np.full_like(a, k_arr)).ravel()
            p2 = idx(a + 1, b + 1, np.full_like(a, k_arr)).ravel()
            p3 = idx(a, b + 1, np.full_like(a, k_arr)).ravel()
        quad_blocks.append(np.column_stack((p0, p1, p2, p3)).astype(np.int64))
        q_tags.append(np.full(p0.size, tag_id, dtype=np.int64))

    rng = np.arange(n)
    add_face(0, rng, rng, rng, rng, rng, 10)  # x0
    add_face(n, rng, rng, rng, rng, rng, 11)  # x1
    add_face(rng, 0, rng, rng, rng, rng, 12)  # y0
    add_face(rng, n, rng, rng, rng, rng, 13)  # y1
    add_face(rng, rng, 0, rng, rng, rng, 14)  # z0
    add_face(rng, rng, n, rng, rng, rng, 15)  # z1

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("hex8", hexes, np.ones(hexes.shape[0], dtype=np.int64)),
            ElementBlock("quad4", np.vstack(quad_blocks), np.concatenate(q_tags)),
            ElementBlock("point", np.array([[0]], dtype=np.int64), np.array([20], dtype=np.int64)),
        ],
        physical_names={
            "fluid": (1, 3),
            "x0": (10, 2),
            "x1": (11, 2),
            "y0": (12, 2),
            "y1": (13, 2),
            "z0": (14, 2),
            "z1": (15, 2),
            "p_pin": (20, 0),
        },
    )


def _nodal_wale_sgs_viscosity(
    v_nodal: np.ndarray, n: int, length: float, rho: float, cw: float = 0.325
) -> np.ndarray:
    """Compute nodal WALE eddy viscosity ``mu_sgs`` on the uniform ``(n+1)^3`` grid."""
    h = length / n
    delta = h
    V = v_nodal.reshape(n + 1, n + 1, n + 1, 3)
    # Central finite differences inside, one-sided at boundaries via np.gradient
    g = np.zeros((n + 1, n + 1, n + 1, 3, 3), dtype=np.float64)
    for comp in range(3):
        gx, gy, gz = np.gradient(V[..., comp], h, axis=(0, 1, 2), edge_order=2)
        g[..., comp, 0] = gx
        g[..., comp, 1] = gy
        g[..., comp, 2] = gz

    S = 0.5 * (g + np.swapaxes(g, -1, -2))
    S2 = np.sum(S * S, axis=(-2, -1))
    g2 = g @ g
    tr_g2 = np.trace(g2, axis1=-2, axis2=-1)
    Sd = 0.5 * (g2 + np.swapaxes(g2, -1, -2))
    eye = np.eye(3, dtype=np.float64)
    Sd -= (tr_g2[..., None, None] / 3.0) * eye
    Sd2 = np.sum(Sd * Sd, axis=(-2, -1))
    num = np.power(np.maximum(Sd2, 0.0), 1.5)
    den = np.power(np.maximum(S2, 0.0), 2.5) + np.power(np.maximum(Sd2, 0.0), 1.25) + 1e-16
    mu_sgs = rho * (cw * delta) ** 2 * num / den
    return mu_sgs.ravel()


def main() -> None:
    """Run 3D WALE LES simulation of Taylor-Green vortex breakdown."""
    n = 8
    length = float(np.pi)
    rho = 1.0
    mu = 1.0e-3
    cw = 0.325

    geom = build_tgv_cube_mesh(n=n, length=length)
    mdb = MaterialDB()
    mdb.define_material("fluid", rho=rho, mu=mu)

    les = LESNavierStokesForm(
        "v",
        "p",
        domains=("fluid",),
        model="wale",
        cw=cw,
        stabilization=True,
        lsic_scale=0.1,
    )
    mdb.assign("fluid", les, "fluid")

    dof_mgr = DOFManager(geom, [Field("v", n_components=3), Field("p", n_components=1)])
    asm = Assembler(geom, dof_mgr, mdb, [les])

    bcs = [
        DirichletBC("v", boundaries=("x0", "x1"), value=0.0, components=(0,)),
        DirichletBC("v", boundaries=("y0", "y1"), value=0.0, components=(1,)),
        DirichletBC("v", boundaries=("z0", "z1"), value=0.0, components=(2,)),
        DirichletBC("p", boundaries=("p_pin",), value=0.0),
    ]

    # Initial condition: 3D Taylor-Green vortex
    x, y, z = geom.coords[:, 0], geom.coords[:, 1], geom.coords[:, 2]
    v0 = np.column_stack(
        (
            np.sin(x) * np.cos(y) * np.cos(z),
            -np.cos(x) * np.sin(y) * np.cos(z),
            np.zeros_like(x),
        )
    )
    p0 = (rho / 16.0) * (np.cos(2.0 * x) + np.cos(2.0 * y)) * (np.cos(2.0 * z) + 2.0)
    u0 = np.zeros(dof_mgr.n_dofs, dtype=np.float64)
    dof_mgr.insert_field(u0, "v", v0)
    u0[dof_mgr.field_slices["p"]] = p0 - p0[0]

    out_dir = Path("examples/results/les_taylor_green_3d")
    out_dir.mkdir(parents=True, exist_ok=True)
    pvd_entries: list[tuple[float, Path]] = []
    ke_history: list[tuple[float, float, float, float]] = []

    def record_snapshot(step: int, t_val: float, u_vec: np.ndarray) -> None:
        v_n = dof_mgr.extract_field(u_vec, "v")
        p_n = dof_mgr.extract_field(u_vec, "p")
        mu_sgs = _nodal_wale_sgs_viscosity(v_n, n=n, length=length, rho=rho, cw=cw)
        ratio = mu_sgs / mu
        ke = 0.5 * float(np.mean(np.sum(v_n * v_n, axis=1)))
        vz_rms = float(np.sqrt(np.mean(v_n[:, 2] ** 2)))
        ke_history.append((float(t_val), ke, vz_rms, float(np.max(ratio))))

        vtu_path = out_dir / f"les_tgv_t{step:03d}.vtu"
        write_vtu(
            vtu_path,
            geom,
            point_data={
                "velocity": v_n,
                "pressure": p_n,
                "speed": np.linalg.norm(v_n, axis=1),
                "sgs_viscosity": mu_sgs,
                "sgs_viscosity_ratio": ratio,
            },
        )
        pvd_entries.append((float(t_val), vtu_path))

    t_end = 2.4
    dt = 0.2
    solver = TransientSolver(
        asm,
        backend=SciPyBackend("splu"),
        theta=1.0,
        nonlinear=True,
        max_newton_iter=20,
        rtol=1e-7,
        atol=1e-9,
        verbose=False,
    )

    print(f"Solving 3D Taylor-Green vortex LES (WALE, C_w={cw}, Re=1000, grid={n}x{n}x{n})...")
    times, snaps = solver.solve(u0, t_end=t_end, dt=dt, bcs=bcs)
    for step_idx, (t_val, u_snap) in enumerate(zip(times, snaps)):
        if step_idx % 2 == 0 or step_idx == len(snaps) - 1:
            record_snapshot(len(pvd_entries), float(t_val), u_snap)

    pvd_path = write_pvd(out_dir / "les_taylor_green_3d.pvd", pvd_entries)

    for t_val, ke, vz_rms, r_max in ke_history:
        print(
            f"  t = {t_val:4.2f} s | mean KE = {ke:.5f} J/kg | "
            f"v_z_rms = {vz_rms:.5f} m/s | max(mu_sgs/mu) = {r_max:.2f}"
        )

    notes_path = out_dir / "NOTES.md"
    notes_path.write_text(
        "# Results: 3D WALE LES Taylor-Green Vortex (`les_taylor_green_3d.py`)\n\n"
        f"- `les_taylor_green_3d.pvd` + `les_tgv_t000..{len(snaps) - 1:03d}.vtu`: "
        f"Transient 3D WALE LES trajectory (`t = 0.0 -> {t_end:.1f} s`, `dt = {dt:.1f} s`, "
        f"grid `{n}x{n}x{n}` `hex8`, `Re = 1000`, `C_w = {cw}`).\n"
        "- Exported point fields: `velocity`, `pressure`, `speed`, `sgs_viscosity`, and "
        "`sgs_viscosity_ratio` (`mu_sgs / mu`).\n"
        "- Open `les_taylor_green_3d.pvd` in ParaView and step through time while slicing "
        "or contouring `speed` or `sgs_viscosity_ratio` to inspect 3D vortex stretching and "
        "subgrid dissipation.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(pvd_entries)} snapshots, {pvd_path}, and {notes_path}")


if __name__ == "__main__":
    main()
