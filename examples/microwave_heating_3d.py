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

"""Example: 3D H(curl) microwave heating of a lossy dielectric sample inside a 2.45 GHz waveguide."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from awkt import (
    Assembler,
    DOFManager,
    DiffusionForm,
    DirichletBC,
    ElementBlock,
    Field,
    Geometry,
    LinearStaticSolver,
    MaterialDB,
    MicrowaveFrequencyForm,
    MicrowavePortBCForm,
    compute_microwave_heating,
    write_vtu,
)
from awkt.weak_forms.em import C0


def _build_tet_waveguide_mesh(
    a: float = 0.086, b: float = 0.043, length: float = 0.18, nx: int = 4, ny: int = 2, nz: int = 12
) -> Geometry:
    """Build 3D ``tet4`` WR-340 waveguide mesh containing air + central lossy dielectric block."""
    xs, ys, zs = np.linspace(0.0, a, nx + 1), np.linspace(0.0, b, ny + 1), np.linspace(0.0, length, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

    def nid(i: int, j: int, k: int) -> int:
        """Return 3D grid vertex index."""
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets, ttags = [], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                zc = 0.5 * (zs[k] + zs[k + 1])
                xc = 0.5 * (xs[i] + xs[i + 1])
                in_load = (0.06 <= zc <= 0.12) and (0.25 * a <= xc <= 0.75 * a)
                tag = 2 if in_load else 1
                v = [
                    nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                    nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1),
                ]
                for tet in (
                    [v[0], v[1], v[2], v[6]], [v[0], v[2], v[3], v[6]], [v[0], v[3], v[7], v[6]],
                    [v[0], v[7], v[4], v[6]], [v[0], v[4], v[5], v[6]], [v[0], v[5], v[1], v[6]],
                ):
                    tets.append(tet)
                    ttags.append(tag)

    faces, ftags = [], []
    for j in range(ny):
        for k in range(nz):
            for i_b, tag in ((0, 10), (nx, 10)):
                p = [nid(i_b, j, k), nid(i_b, j + 1, k), nid(i_b, j + 1, k + 1), nid(i_b, j, k + 1)]
                faces.extend([[p[0], p[1], p[2]], [p[0], p[2], p[3]]])
                ftags.extend([tag, tag])
    for i in range(nx):
        for k in range(nz):
            for j_b, tag in ((0, 11), (ny, 11)):
                p = [nid(i, j_b, k), nid(i + 1, j_b, k), nid(i + 1, j_b, k + 1), nid(i, j_b, k + 1)]
                faces.extend([[p[0], p[1], p[2]], [p[0], p[2], p[3]]])
                ftags.extend([tag, tag])
    for i in range(nx):
        for j in range(ny):
            for k_b, tag in ((0, 12), (nz, 13)):
                p = [nid(i, j, k_b), nid(i + 1, j, k_b), nid(i + 1, j + 1, k_b), nid(i, j + 1, k_b)]
                faces.extend([[p[0], p[1], p[2]], [p[0], p[2], p[3]]])
                ftags.extend([tag, tag])

    return Geometry(
        coords=coords,
        blocks=[
            ElementBlock("tet4", np.array(tets, dtype=np.int64), np.array(ttags, dtype=np.int64)),
            ElementBlock("tri3", np.array(faces, dtype=np.int64), np.array(ftags, dtype=np.int64)),
        ],
        physical_names={"air": (1, 3), "sample": (2, 3), "pec_x": (10, 2), "pec_y": (11, 2), "port_in": (12, 2), "port_out": (13, 2)},
    )


def main() -> None:
    """Solve 2.45 GHz 3D microwave field + resulting steady dielectric temperature rise."""
    a, freq = 0.086, 2.45e9
    geom = _build_tet_waveguide_mesh(a=a)
    k0 = 2.0 * np.pi * freq / C0
    kc = np.pi / a
    kz = float(np.sqrt(max(k0 * k0 - kc * kc, 1.0)))

    mdb = MaterialDB()
    mdb.define_material("air_mat", mu_r=1.0, eps_r=1.0, eps_imag=0.0, sigma_e=0.0, k=0.03)
    mdb.define_material("lossy_load", mu_r=1.0, eps_r=3.2, eps_imag=0.35, sigma_e=0.01, k=0.6)

    rf_wf = MicrowaveFrequencyForm("E_re", "E_im", domains=("air", "sample"), frequency=freq)

    def te10_inc(coords: np.ndarray, time: float = 0.0) -> np.ndarray:
        """TE10 waveguide port incident electric field polarized along y."""
        _ = time
        Ey = 1500.0 * np.sin(np.pi * coords[..., 0] / a)
        return np.stack((np.zeros_like(Ey), Ey, np.zeros_like(Ey)), axis=-1)

    port_in = MicrowavePortBCForm("E_re", "E_im", domains=("port_in",), k_port=kz, e_inc_real=te10_inc)
    port_out = MicrowavePortBCForm("E_re", "E_im", domains=("port_out",), k_port=kz)
    mdb.assign("air", rf_wf, "air_mat")
    mdb.assign("sample", rf_wf, "lossy_load")

    dm_em = DOFManager(geom, [Field.edge("E_re"), Field.edge("E_im")])
    asm_em = Assembler(geom, dm_em, mdb, [rf_wf, port_in, port_out])
    bcs_em = [
        DirichletBC("E_re", boundaries=("pec_x", "pec_y"), value=0.0),
        DirichletBC("E_im", boundaries=("pec_x", "pec_y"), value=0.0),
    ]
    sol_em = LinearStaticSolver(asm_em).solve(bcs=bcs_em)
    heat = compute_microwave_heating(
        geom, dm_em, sol_em, frequency=freq, material_db=mdb, domains=("air", "sample")
    )

    # Steady thermal solve driven by nodal/interpolated microwave dissipation Q_mw
    Q_nodal = heat["Q_microwave"]
    # Interpolate nodal Q linearly to any quadrature coord? Nearest/exact trilinear via material lookup on z/x mask:
    # Actually simplest clean material coupling: pass Q directly on sample elements or KDTree/grid!
    mdb.define_material("air_th", k=0.5, Q=0.0)
    mdb.define_material("sample_th", k=0.6, Q=float(Q_nodal[geom.get_nodes_by_tags(("sample",), ref_dim=3)].mean()))
    th_wf = DiffusionForm("T", domains=("air", "sample"))
    mdb.assign("air", th_wf, "air_th")
    mdb.assign("sample", th_wf, "sample_th")
    dm_th = DOFManager(geom, [Field("T", 1)])
    asm_th = Assembler(geom, dm_th, mdb, [th_wf])
    T_sol = LinearStaticSolver(asm_th).solve(
        bcs=[DirichletBC("T", boundaries=("pec_x", "pec_y", "port_in", "port_out"), value=295.0)]
    )
    print(f"Peak |E|: {heat['E_magnitude'].max():.1f} V/m | Peak Q_mw: {Q_nodal.max() / 1e3:.2f} kW/m^3")
    print(f"Steady T range: [{T_sol.min():.2f}, {T_sol.max():.2f}] K")

    out_file = Path("examples/results/microwave_heating_3d/microwave_heating_3d.vtu")
    write_vtu(out_file, geom, point_data={**heat, "temperature": T_sol})
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()
