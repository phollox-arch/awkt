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

"""Vortex and coherent-eddy identification criteria (Q, lambda2, Delta, lambda_ci).

Provides element-consistent L2 nodal velocity-gradient projection (supporting
all linear and quadratic 2D/3D AWKT elements) and evaluates standard local
Galilean-invariant vortex criteria ready for VTU export to ParaView:

- **Q-criterion** (Hunt, Wray, & Moin, 1988):
  :math:`Q = \\frac{1}{2}(\\|\\Omega\\|_F^2 - \\|S\\|_F^2)` (vortex core: :math:`Q > 0`).
- **lambda2-criterion** (Jeong & Hussain, 1995):
  middle eigenvalue :math:`\\lambda_2` of :math:`S^2 + \\Omega^2` (vortex core: :math:`\\lambda_2 < 0`).
- **Delta-criterion** (Chong, Perry, & Cantwell, 1990):
  discriminant :math:`\\Delta = (Q_{\\mathrm{inv}}/3)^3 + (R_{\\mathrm{inv}}/2)^2` of the
  deviatoric velocity gradient :math:`\\tilde{J} = \\nabla v - \\frac{1}{3}(\\nabla\\cdot v)I`
  (vortex core: :math:`\\Delta > 0`).
- **Swirling strength** :math:`\\lambda_{ci}` (Zhou et al., 1999):
  imaginary part of the complex conjugate eigenvalue pair of :math:`\\tilde{J}`
  when :math:`\\Delta > 0`, zero otherwise.
- **Vorticity** :math:`\\omega = \\nabla \\times v`, its magnitude :math:`|\\omega|`,
  and **helicity** :math:`v \\cdot \\omega`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
from awkt.dof.dof_manager import DOFManager
from awkt.io.vtk_writer import append_vtu_fields, read_vtu_geometry
from awkt.mesh.geometry import Geometry
from awkt.mesh.quadrature import get_quadrature
from awkt.mesh.reference_elements import get_reference_element
from awkt.weak_forms.base import project_element_qp_to_nodes


def vortex_criteria_from_gradient(
    grad_v: NDArray[np.float64],
    velocity: Optional[NDArray[np.float64]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Compute Q, lambda2, Delta, swirling strength, vorticity, and helicity from ``grad_v``.

    Parameters
    ----------
    grad_v : ndarray of shape ``(..., d, d)`` with ``d in (2, 3)``
        Velocity gradient tensor ``grad_v[..., i, j] = dv_i / dx_j``.
    velocity : ndarray of shape ``(..., d)``, optional
        Velocity vector at the same locations (used only to compute 3D helicity
        ``v . omega``).

    Returns
    -------
    dict[str, ndarray]
        Dictionary containing ``"Q"``, ``"lambda2"``, ``"delta"``,
        ``"swirling_strength"``, ``"vorticity"``, ``"vorticity_magnitude"``,
        and (if ``velocity`` is provided in 3D) ``"helicity"``.
    """
    J = np.asarray(grad_v, dtype=np.float64)
    if J.ndim < 2 or J.shape[-1] != J.shape[-2] or J.shape[-1] not in (2, 3):
        raise ValueError(
            f"grad_v must have shape (..., d, d) with d in (2, 3); got {J.shape}."
        )

    lead_shape = J.shape[:-2]
    dim = J.shape[-1]

    # Embed 2D velocity gradient into 3D (z-derivatives and v_z = 0) so Q, lambda2,
    # Delta, and lambda_ci share one exact, unified 3D algebraic formulation.
    if dim == 2:
        J3 = np.zeros(lead_shape + (3, 3), dtype=np.float64)
        J3[..., :2, :2] = J
    else:
        J3 = J

    JT = np.swapaxes(J3, -1, -2)
    S = 0.5 * (J3 + JT)
    Omega = 0.5 * (J3 - JT)

    # Frobenius norms squared: ||S||_F^2 and ||Omega||_F^2
    S_norm2 = np.einsum("...ij,...ij->...", S, S)
    O_norm2 = np.einsum("...ij,...ij->...", Omega, Omega)

    # 1. Q-criterion (Hunt, Wray, & Moin, 1988): Q = 0.5 * (||Omega||_F^2 - ||S||_F^2)
    Q = 0.5 * (O_norm2 - S_norm2)

    # 2. lambda2-criterion (Jeong & Hussain, 1995): middle eigenvalue of S^2 + Omega^2
    M = np.einsum("...ik,...kj->...ij", S, S) + np.einsum("...ik,...kj->...ij", Omega, Omega)
    M = 0.5 * (M + np.swapaxes(M, -1, -2))  # enforce exact numerical symmetry
    eigvals = np.linalg.eigvalsh(M)  # ascending: (..., 3)
    lambda2 = eigvals[..., 1]

    # 3. Delta-criterion (Chong, Perry, & Cantwell, 1990) on deviatoric J_tilde
    tr_J = J3[..., 0, 0] + J3[..., 1, 1] + J3[..., 2, 2]
    J_tilde = J3.copy()
    third_tr = tr_J / 3.0
    J_tilde[..., 0, 0] -= third_tr
    J_tilde[..., 1, 1] -= third_tr
    J_tilde[..., 2, 2] -= third_tr

    # Q_inv = -0.5 * tr(J_tilde^2), R_inv = -det(J_tilde)
    Q_inv = -0.5 * np.einsum("...ij,...ji->...", J_tilde, J_tilde)
    R_inv = -np.linalg.det(J_tilde)
    delta = (Q_inv / 3.0) ** 3 + (0.5 * R_inv) ** 2

    # 4. Swirling strength lambda_ci (Zhou et al., 1999) via Cardano when delta > 0
    swirling_strength = np.zeros(lead_shape, dtype=np.float64)
    pos = delta > 0.0
    if np.any(pos):
        sqrt_d = np.sqrt(delta[pos])
        half_neg_R = -0.5 * R_inv[pos]
        u_cbrt = np.cbrt(half_neg_R + sqrt_d)
        v_cbrt = np.cbrt(half_neg_R - sqrt_d)
        swirling_strength[pos] = (0.5 * np.sqrt(3.0)) * np.abs(u_cbrt - v_cbrt)

    # 5. Vorticity omega = curl(v)
    if dim == 2:
        vorticity = J[..., 1, 0] - J[..., 0, 1]
        vort_mag = np.abs(vorticity)
    else:
        wx = J3[..., 2, 1] - J3[..., 1, 2]
        wy = J3[..., 0, 2] - J3[..., 2, 0]
        wz = J3[..., 1, 0] - J3[..., 0, 1]
        vorticity = np.stack((wx, wy, wz), axis=-1)
        vort_mag = np.linalg.norm(vorticity, axis=-1)

    out: Dict[str, NDArray[np.float64]] = {
        "Q": Q,
        "lambda2": lambda2,
        "delta": delta,
        "swirling_strength": swirling_strength,
        "vorticity": vorticity,
        "vorticity_magnitude": vort_mag,
    }

    if velocity is not None:
        v_arr = np.asarray(velocity, dtype=np.float64)
        if v_arr.shape != lead_shape + (dim,):
            raise ValueError(
                f"velocity must have shape {lead_shape + (dim,)}; got {v_arr.shape}."
            )
        if dim == 3:
            out["helicity"] = np.einsum("...i,...i->...", v_arr, vorticity)
        else:
            out["helicity"] = np.zeros(lead_shape, dtype=np.float64)

    return out


def compute_vortex_criteria(
    geometry: Geometry,
    velocity: NDArray[np.float64],
    *,
    dof_manager: Optional[DOFManager] = None,
    vel_field: str = "v",
    domains: Optional[Sequence[Union[int, str]]] = None,
    quadrature_order: Optional[int] = None,
    include_gradient: bool = False,
) -> Dict[str, NDArray[np.float64]]:
    """Compute nodal vortex/eddy criteria on a 2D or 3D AWKT mesh.

    Projects the quadrature-point velocity gradient tensor
    :math:`J_{ij} = \\partial v_i / \\partial x_j` to mesh nodes using AWKT's
    element-consistent positive-weight :math:`L^2` projection (safe for all
    linear and quadratic elements: ``tri3``, ``tri6``, ``quad4``, ``quad8``,
    ``quad9``, ``tet4``, ``tet10``, ``hex8``, ``hex20``, ``hex27``), and
    evaluates ``Q``, ``lambda2``, ``delta``, ``swirling_strength``,
    ``vorticity``, ``vorticity_magnitude``, and ``helicity``.

    Parameters
    ----------
    geometry : Geometry
        2D or 3D mesh geometry.
    velocity : ndarray
        Either a nodal velocity array of shape ``(n_nodes, dim)``, or a global
        solution vector ``u`` of length ``dof_manager.n_dofs`` when
        ``dof_manager`` is provided.
    dof_manager : DOFManager, optional
        If provided and ``velocity`` is a 1D global DOF vector, extracts
        ``vel_field`` automatically via ``dof_manager.extract_field``.
    vel_field : str, default="v"
        Name of the velocity field in ``dof_manager`` when passing a global vector.
    domains : sequence of int or str, optional
        Restrict projection to specific volume physical tags/names. If omitted,
        all volume blocks of ``geometry.topological_dim`` are included.
    quadrature_order : int, optional
        Override volume quadrature order (defaults to ``max(default, 2*p)``).
    include_gradient : bool, default=False
        If True, also include ``"velocity_gradient"`` of shape
        ``(n_nodes, dim, dim)`` in the returned dictionary.

    Returns
    -------
    dict[str, ndarray]
        Nodal fields ready to pass directly into ``write_vtu(..., point_data=...)``.
    """
    dim = geometry.topological_dim
    if dim not in (2, 3):
        raise ValueError(
            f"compute_vortex_criteria requires a 2D or 3D mesh; got topological_dim={dim}."
        )

    v_in = np.asarray(velocity, dtype=np.float64)
    if v_in.ndim == 1:
        if dof_manager is None:
            raise ValueError(
                "When passing a 1D global solution vector, dof_manager must be provided."
            )
        v_nodal = np.asarray(dof_manager.extract_field(v_in, vel_field), dtype=np.float64)
    else:
        v_nodal = v_in

    if v_nodal.ndim != 2 or v_nodal.shape[0] != geometry.n_nodes or v_nodal.shape[1] < dim:
        raise ValueError(
            f"Nodal velocity must have shape ({geometry.n_nodes}, {dim}); got {v_nodal.shape}."
        )
    # Trim trailing zero z-component if a 2D mesh received 3-component VTU vectors
    v_nodal = np.ascontiguousarray(v_nodal[:, :dim], dtype=np.float64)

    vol_blocks = geometry.get_blocks_by_dim(dim)
    if not vol_blocks:
        raise ValueError("Geometry contains no volume element blocks.")

    tag_filter = set(geometry.resolve_tags(domains, dim=dim)) if domains else None

    lump_mass = np.zeros(geometry.n_nodes, dtype=np.float64)
    grad_acc = np.zeros((geometry.n_nodes, dim * dim), dtype=np.float64)

    for _blk_idx, blk in vol_blocks:
        ref = get_reference_element(blk.cell_type)
        order = (
            quadrature_order
            if quadrature_order is not None
            else max(ref.default_quadrature_order, 2 * ref.polynomial_order)
        )
        quad = get_quadrature(blk.cell_type, order)
        N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
        dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
        w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

        for tag_id in np.unique(blk.physical_tags):
            tid = int(tag_id)
            if tag_filter is not None and tid not in tag_filter:
                continue
            elem_ids = np.flatnonzero(blk.physical_tags == tid)
            if elem_ids.size == 0:
                continue

            conn = np.ascontiguousarray(blk.connectivity[elem_ids], dtype=np.int64)
            grad_N, jxw, _qp_coords = compute_volume_kinematics_numba(
                geometry.coords, conn, N_ref, dN_ref, w_ref
            )
            v_el = v_nodal[conn]  # (E, N, dim)
            # grad_v[e, q, i, j] = dv_i / dx_j
            grad_v_qp = np.einsum("eai,eqaj->eqij", v_el, grad_N)
            grad_flat_qp = grad_v_qp.reshape(conn.shape[0], N_ref.shape[0], dim * dim)

            w_ea, (grad_ea,) = project_element_qp_to_nodes(N_ref, jxw, grad_flat_qp)
            np.add.at(lump_mass, conn, w_ea)
            np.add.at(grad_acc, conn, grad_ea * w_ea[..., None])

    active = lump_mass > 0.0
    grad_nodal = np.zeros((geometry.n_nodes, dim, dim), dtype=np.float64)
    grad_nodal[active] = (grad_acc[active] / lump_mass[active, None]).reshape(-1, dim, dim)

    out = vortex_criteria_from_gradient(grad_nodal, velocity=v_nodal)
    if include_gradient:
        out["velocity_gradient"] = grad_nodal
    return out


def compute_vortex_criteria_from_vtu(
    vtu_path: Union[str, Path],
    *,
    velocity_field: str = "velocity",
    quadrature_order: Optional[int] = None,
    append_to_vtu: bool = True,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Compute Q, lambda2, Delta, swirling strength, vorticity, and helicity from an existing ``.vtu``.

    When ``append_to_vtu=True`` (default), appends the computed fields directly
    into ``vtu_path`` (or ``output_path``) without re-running the solver.
    """
    geom, pdata = read_vtu_geometry(vtu_path)
    if velocity_field not in pdata:
        raise KeyError(
            f"Velocity field '{velocity_field}' not found in '{vtu_path}'. "
            f"Available: {list(pdata.keys())}"
        )
    res = compute_vortex_criteria(
        geom,
        pdata[velocity_field],
        quadrature_order=quadrature_order,
    )
    if append_to_vtu:
        append_vtu_fields(vtu_path, point_data=res, output_path=output_path)
    return res
