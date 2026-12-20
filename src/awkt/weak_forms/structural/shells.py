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

"""2D embedded Mindlin-Reissner shell weak form & outer-fiber stress recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm, project_element_qp_to_nodes

if TYPE_CHECKING:
    from awkt.dof.dof_manager import DOFManager
    from awkt.materials.material_db import MaterialDB
    from awkt.mesh.geometry import Geometry

class MindlinShellForm(WeakForm):
    """Shear-deformable Mindlin-Reissner 3D shell weak form on 2D surface manifolds in 3D.

    Field components per node (6 DOFs/node):
        ``[u_x, u_y, u_z, theta_x, theta_y, theta_z]``.

    Combines membrane plane-stress, Kirchhoff/Mindlin bending, selective 1-point
    reduced transverse shear (preventing shear locking), and weak drilling-rotation
    stabilization in local orthonormal surface frames ``(e_1, e_2, n)``.

    Material properties (constructor or ``MaterialDB``):
        - ``E`` (Young's modulus), ``nu`` (Poisson's ratio), ``thickness`` (shell thickness ``t``)
        - ``kappa_s`` (default 5/6), ``drilling_scale`` (default 1e-3)
        - ``pressure`` (normal surface load along ``+n``) or ``surface_load`` (vector ``(3,)``)
    """

    def __init__(
        self,
        field_name: str = "u",
        domains: Sequence[TagIdentifier] = (),
        thickness: Optional[float] = None,
        E: Optional[float] = None,
        nu: Optional[float] = None,
        kappa_s: float = 5.0 / 6.0,
        drilling_scale: float = 1e-3,
        name: str = "mindlin_shell",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize 3D Mindlin-Reissner shell weak form on 2D surface manifolds."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(E is None or nu is None or thickness is None),
            manifold_dim=2,
        )
        self.field_name = field_name
        self.thickness = float(thickness) if thickness is not None else None
        self.E = float(E) if E is not None else None
        self.nu = float(nu) if nu is not None else None
        self.kappa_s = float(kappa_s)
        self.drilling_scale = float(drilling_scale)

    def _eval_shell_props(
        self, ctx: ElementEvalContext
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Evaluate ``(E, nu, t, surface_load_vec, rho)`` per quadrature point."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        E_mod = (
            np.full((ctx.n_elem, ctx.n_qp), self.E, dtype=np.float64)
            if self.E is not None
            else ctx.material.evaluate("E", **kw)
        )
        nu = (
            np.full((ctx.n_elem, ctx.n_qp), self.nu, dtype=np.float64)
            if self.nu is not None
            else ctx.material.evaluate("nu", **kw)
        )
        t_h = (
            np.full((ctx.n_elem, ctx.n_qp), self.thickness, dtype=np.float64)
            if self.thickness is not None
            else ctx.material.evaluate("thickness", **kw)
        )
        rho = ctx.material.evaluate("rho", **kw, default=1.0)

        if ctx.material.has("surface_load"):
            load = ctx.material.evaluate("surface_load", **kw)
        elif ctx.material.has("pressure"):
            p_n = ctx.material.evaluate("pressure", **kw)
            assert ctx.normals is not None
            load = p_n[..., None] * ctx.normals
        elif ctx.material.has("body_force"):
            load = ctx.material.evaluate("body_force", **kw) * t_h[..., None]
        else:
            load = np.zeros((ctx.n_elem, ctx.n_qp, 3), dtype=np.float64)
        return E_mod, nu, t_h, load, rho

    def _build_shell_B(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Build ``(B_mem, B_bend, B_shear_1pt, B_drill)`` in global 6-DOF node order."""
        if ctx.grad_N is None or ctx.tangents is None or ctx.normals is None:
            raise ValueError("MindlinShellForm requires 2D surface manifold kinematics in 3D.")
        if ctx.spatial_dim != 3:
            raise ValueError(f"MindlinShellForm requires 3D spatial geometry, got spatial_dim={ctx.spatial_dim}.")

        E, Q, N, _ = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        dN1 = ctx.grad_N[:, :, :, 0]  # (E, Q, N)
        dN2 = ctx.grad_N[:, :, :, 1]  # (E, Q, N)
        e1 = ctx.tangents[:, :, 0, :]  # (E, Q, 3)
        e2 = ctx.tangents[:, :, 1, :]  # (E, Q, 3)
        n3 = ctx.normals  # (E, Q, 3)

        B_mem = np.zeros((E, Q, 3, N * 6), dtype=np.float64)
        B_bend = np.zeros((E, Q, 3, N * 6), dtype=np.float64)
        B_drill = np.zeros((E, Q, N * 6), dtype=np.float64)

        for c in range(3):
            B_mem[:, :, 0, c::6] = e1[:, :, c : c + 1] * dN1
            B_mem[:, :, 1, c::6] = e2[:, :, c : c + 1] * dN2
            B_mem[:, :, 2, c::6] = e2[:, :, c : c + 1] * dN1 + e1[:, :, c : c + 1] * dN2

            # Bending curvatures from u_alpha(z) = u_alpha + z*(theta_2, -theta_1)
            B_bend[:, :, 0, (3 + c) :: 6] = e2[:, :, c : c + 1] * dN1
            B_bend[:, :, 1, (3 + c) :: 6] = -e1[:, :, c : c + 1] * dN2
            B_bend[:, :, 2, (3 + c) :: 6] = -e1[:, :, c : c + 1] * dN1 + e2[:, :, c : c + 1] * dN2
            B_drill[:, :, (3 + c) :: 6] = n3[:, :, c : c + 1] * ctx.N[None, :, :]

        if N == 4 and Q == 4:
            # Bathe-Dvorkin MITC4 assumed transverse shear strain (eliminates quad4 w-hourglass mode)
            # Recover reference coordinates (xi_q, eta_q) at the 4 Gauss points from quad4 N
            xi_nodes = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
            eta_nodes = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
            xi_q = ctx.N @ xi_nodes  # (Q,)
            eta_q = ctx.N @ eta_nodes  # (Q,)

            # Local inverse Jacobian J_inv[e, q] = [[dxi/ds1, dxi/ds2], [deta/ds1, deta/ds2]]
            J_inv = np.empty((E, Q, 2, 2), dtype=np.float64)
            J_inv[:, :, 0, 0] = np.einsum("a,eqa->eq", xi_nodes, dN1)
            J_inv[:, :, 0, 1] = np.einsum("a,eqa->eq", xi_nodes, dN2)
            J_inv[:, :, 1, 0] = np.einsum("a,eqa->eq", eta_nodes, dN1)
            J_inv[:, :, 1, 1] = np.einsum("a,eqa->eq", eta_nodes, dN2)
            J_fwd = np.linalg.inv(J_inv)  # [[ds1/dxi, ds1/deta], [ds2/dxi, ds2/deta]]

            # Extrapolate covariant tangent vectors to the 4 edge-midpoint tying points
            # Edge A (0-1, eta=-1), C (3-2, eta=+1), D (0-3, xi=-1), B (1-2, xi=+1)
            g_xi = J_fwd[:, :, 0:1, 0] * e1 + J_fwd[:, :, 1:2, 0] * e2  # (E, Q, 3)
            g_eta = J_fwd[:, :, 0:1, 1] * e1 + J_fwd[:, :, 1:2, 1] * e2  # (E, Q, 3)

            # Linear least-squares extrapolation from (xi_q, eta_q) to tying points:
            # For bilinear quad4, g_xi(eta) = g_xi_0 + eta * g_xi_1 and g_eta(xi) = g_eta_0 + xi * g_eta_1
            w_eta_m = 0.25 * (1.0 - 3.0 * eta_q)  # exact at eta=-1 for 2x2 Gauss (eta_q = +/- 1/sqrt(3))
            w_eta_p = 0.25 * (1.0 + 3.0 * eta_q)  # exact at eta=+1
            w_xi_m = 0.25 * (1.0 - 3.0 * xi_q)    # exact at xi=-1
            w_xi_p = 0.25 * (1.0 + 3.0 * xi_q)    # exact at xi=+1

            g_xi_A = np.einsum("q,eqd->ed", w_eta_m, g_xi)
            g_xi_C = np.einsum("q,eqd->ed", w_eta_p, g_xi)
            g_eta_D = np.einsum("q,eqd->ed", w_xi_m, g_eta)
            g_eta_B = np.einsum("q,eqd->ed", w_xi_p, g_eta)

            # Unit normals at tying points (extrapolated & renormalized)
            n_A = np.einsum("q,eqd->ed", w_eta_m, n3)
            n_A /= np.maximum(np.linalg.norm(n_A, axis=-1, keepdims=True), 1e-30)
            n_C = np.einsum("q,eqd->ed", w_eta_p, n3)
            n_C /= np.maximum(np.linalg.norm(n_C, axis=-1, keepdims=True), 1e-30)
            n_D = np.einsum("q,eqd->ed", w_xi_m, n3)
            n_D /= np.maximum(np.linalg.norm(n_D, axis=-1, keepdims=True), 1e-30)
            n_B = np.einsum("q,eqd->ed", w_xi_p, n3)
            n_B /= np.maximum(np.linalg.norm(n_B, axis=-1, keepdims=True), 1e-30)

            # Covariant shear operator B_cov at tying points: gamma_g = 0.5*n.(u_b - u_a) + 0.5*(n x g).(theta_a + theta_b)
            B_cov = np.zeros((E, 4, 24), dtype=np.float64)  # [A, C, D, B]
            tying_defs = (
                (0, 0, 1, n_A, np.cross(n_A, g_xi_A)),
                (1, 3, 2, n_C, np.cross(n_C, g_xi_C)),
                (2, 0, 3, n_D, np.cross(n_D, g_eta_D)),
                (3, 1, 2, n_B, np.cross(n_B, g_eta_B)),
            )
            for row_t, na_i, nb_i, nt, rvec in tying_defs:
                for c in range(3):
                    B_cov[:, row_t, na_i * 6 + c] = -0.5 * nt[:, c]
                    B_cov[:, row_t, nb_i * 6 + c] = +0.5 * nt[:, c]
                    B_cov[:, row_t, na_i * 6 + 3 + c] = +0.5 * rvec[:, c]
                    B_cov[:, row_t, nb_i * 6 + 3 + c] = +0.5 * rvec[:, c]

            # Interpolate covariant shears to each Gauss point and push forward by J_inv^T
            B_shear_mitc = np.zeros((E, Q, 2, 24), dtype=np.float64)
            for q in range(Q):
                b_xi = 0.5 * (1.0 - eta_q[q]) * B_cov[:, 0, :] + 0.5 * (1.0 + eta_q[q]) * B_cov[:, 1, :]
                b_eta = 0.5 * (1.0 - xi_q[q]) * B_cov[:, 2, :] + 0.5 * (1.0 + xi_q[q]) * B_cov[:, 3, :]
                B_shear_mitc[:, q, 0, :] = J_inv[:, q, 0:1, 0] * b_xi + J_inv[:, q, 1:2, 0] * b_eta
                B_shear_mitc[:, q, 1, :] = J_inv[:, q, 0:1, 1] * b_xi + J_inv[:, q, 1:2, 1] * b_eta
            return B_mem, B_bend, B_shear_mitc, B_drill

        # Reduced 1-point integration for transverse shear on triangles / other topologies
        w_sum = np.sum(ctx.jxw, axis=1, keepdims=True)
        wt = ctx.jxw / np.maximum(w_sum, 1e-30)
        e1_m = np.einsum("eq,eqd->ed", wt, e1)
        e1_m /= np.maximum(np.linalg.norm(e1_m, axis=-1, keepdims=True), 1e-30)
        e2_m = np.einsum("eq,eqd->ed", wt, e2)
        e2_m /= np.maximum(np.linalg.norm(e2_m, axis=-1, keepdims=True), 1e-30)
        n3_m = np.einsum("eq,eqd->ed", wt, n3)
        n3_m /= np.maximum(np.linalg.norm(n3_m, axis=-1, keepdims=True), 1e-30)
        dN1_m = np.einsum("eq,eqa->ea", wt, dN1)
        dN2_m = np.einsum("eq,eqa->ea", wt, dN2)
        N_m = np.einsum("eq,qa->ea", wt, ctx.N)

        B_shear = np.zeros((E, 2, N * 6), dtype=np.float64)
        for c in range(3):
            B_shear[:, 0, c::6] = n3_m[:, c : c + 1] * dN1_m
            B_shear[:, 0, (3 + c) :: 6] = +e2_m[:, c : c + 1] * N_m
            B_shear[:, 1, c::6] = n3_m[:, c : c + 1] * dN2_m
            B_shear[:, 1, (3 + c) :: 6] = -e1_m[:, c : c + 1] * N_m

        return B_mem, B_bend, B_shear, B_drill

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Mindlin-Reissner shell stiffness matrix."""
        E_mod, nu, t_h, _load, _rho = self._eval_shell_props(ctx)
        B_mem, B_bend, B_shear, B_drill = self._build_shell_B(ctx)

        D_ps = np.zeros((ctx.n_elem, ctx.n_qp, 3, 3), dtype=np.float64)
        c_ps = E_mod / (1.0 - nu * nu)
        D_ps[:, :, 0, 0] = c_ps
        D_ps[:, :, 1, 1] = c_ps
        D_ps[:, :, 0, 1] = D_ps[:, :, 1, 0] = c_ps * nu
        D_ps[:, :, 2, 2] = c_ps * 0.5 * (1.0 - nu)

        D_mem = t_h[..., None, None] * D_ps
        D_bend = ((t_h ** 3) / 12.0)[..., None, None] * D_ps

        Ke = np.einsum("eqia,eqij,eqjb,eq->eab", B_mem, D_mem, B_mem, ctx.jxw)
        Ke += np.einsum("eqia,eqij,eqjb,eq->eab", B_bend, D_bend, B_bend, ctx.jxw)

        G_mod = E_mod / (2.0 * (1.0 + nu))
        if B_shear.ndim == 4:
            Gs_qp = self.kappa_s * G_mod * t_h
            Ke += np.einsum("eq,eqia,eqib,eq->eab", Gs_qp, B_shear, B_shear, ctx.jxw)
        else:
            A_e = np.sum(ctx.jxw, axis=1)
            Gs_e = self.kappa_s * np.mean(G_mod * t_h, axis=1) * A_e
            Ke += np.einsum("e,eia,eib->eab", Gs_e, B_shear, B_shear)

        if self.drilling_scale > 0.0:
            k_drill = self.drilling_scale * G_mod * t_h
            Ke += np.einsum("eq,eqa,eqb,eq->eab", k_drill, B_drill, B_drill, ctx.jxw)
        return Ke

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute shell internal stress residual minus external surface load."""
        E_mod, nu, t_h, load, _rho = self._eval_shell_props(ctx)
        B_mem, B_bend, B_shear, B_drill = self._build_shell_B(ctx)

        vals = ctx.field_values[self.field_name]  # (E, Q, 6)
        grads = ctx.field_gradients[self.field_name]  # (E, Q, 6, 2)
        e1 = ctx.tangents[:, :, 0, :]
        e2 = ctx.tangents[:, :, 1, :]
        n3 = ctx.normals
        assert n3 is not None

        du1 = grads[:, :, :3, 0]
        du2 = grads[:, :, :3, 1]
        dt1 = grads[:, :, 3:6, 0]
        dt2 = grads[:, :, 3:6, 1]

        eps_m = np.stack(
            (
                np.einsum("eqc,eqc->eq", e1, du1),
                np.einsum("eqc,eqc->eq", e2, du2),
                np.einsum("eqc,eqc->eq", e2, du1) + np.einsum("eqc,eqc->eq", e1, du2),
            ),
            axis=-1,
        )
        kappa = np.stack(
            (
                np.einsum("eqc,eqc->eq", e2, dt1),
                -np.einsum("eqc,eqc->eq", e1, dt2),
                -np.einsum("eqc,eqc->eq", e1, dt1) + np.einsum("eqc,eqc->eq", e2, dt2),
            ),
            axis=-1,
        )

        D_ps = np.zeros((ctx.n_elem, ctx.n_qp, 3, 3), dtype=np.float64)
        c_ps = E_mod / (1.0 - nu * nu)
        D_ps[:, :, 0, 0] = D_ps[:, :, 1, 1] = c_ps
        D_ps[:, :, 0, 1] = D_ps[:, :, 1, 0] = c_ps * nu
        D_ps[:, :, 2, 2] = c_ps * 0.5 * (1.0 - nu)

        n_mem = t_h[..., None] * np.einsum("eqij,eqj->eqi", D_ps, eps_m)
        m_bend = ((t_h ** 3) / 12.0)[..., None] * np.einsum("eqij,eqj->eqi", D_ps, kappa)
        r_int = np.einsum("eqia,eqi,eq->ea", B_mem, n_mem, ctx.jxw)
        r_int += np.einsum("eqia,eqi,eq->ea", B_bend, m_bend, ctx.jxw)

        G_mod = E_mod / (2.0 * (1.0 + nu))
        if B_shear.ndim == 4:
            N_inv = np.linalg.inv(ctx.N)  # exact 4x4 inversion for quad4 2x2 Gauss
            u_e = np.einsum("aq,eqc->eac", N_inv, vals).reshape(ctx.n_elem, ctx.n_nodes * 6)
            gam_mitc = np.einsum("eqia,ea->eqi", B_shear, u_e)
            Gs_qp = self.kappa_s * G_mod * t_h
            r_int += np.einsum("eq,eqi,eqia,eq->ea", Gs_qp, gam_mitc, B_shear, ctx.jxw)
        else:
            w_sum = np.sum(ctx.jxw, axis=1, keepdims=True)
            wt = ctx.jxw / np.maximum(w_sum, 1e-30)
            e1_m = np.einsum("eq,eqd->ed", wt, e1)
            e1_m /= np.maximum(np.linalg.norm(e1_m, axis=-1, keepdims=True), 1e-30)
            e2_m = np.einsum("eq,eqd->ed", wt, e2)
            e2_m /= np.maximum(np.linalg.norm(e2_m, axis=-1, keepdims=True), 1e-30)
            n3_m = np.einsum("eq,eqd->ed", wt, n3)
            n3_m /= np.maximum(np.linalg.norm(n3_m, axis=-1, keepdims=True), 1e-30)
            du1_m = np.einsum("eq,eqd->ed", wt, du1)
            du2_m = np.einsum("eq,eqd->ed", wt, du2)
            th_m = np.einsum("eq,eqd->ed", wt, vals[:, :, 3:6])

            gam1 = np.sum(n3_m * du1_m, axis=-1) + np.sum(e2_m * th_m, axis=-1)
            gam2 = np.sum(n3_m * du2_m, axis=-1) - np.sum(e1_m * th_m, axis=-1)
            Gs_e = self.kappa_s * np.mean(G_mod * t_h, axis=1) * w_sum[:, 0]
            r_int += np.einsum("e,ea->ea", Gs_e * gam1, B_shear[:, 0, :])
            r_int += np.einsum("e,ea->ea", Gs_e * gam2, B_shear[:, 1, :])

        if self.drilling_scale > 0.0:
            th_n = np.einsum("eqc,eqc->eq", n3, vals[:, :, 3:6])
            k_drill = self.drilling_scale * G_mod * t_h
            r_int += np.einsum("eq,eq,eqa,eq->ea", k_drill, th_n, B_drill, ctx.jxw)

        f_ext_nodal = np.zeros((ctx.n_elem, ctx.n_nodes, 6), dtype=np.float64)
        f_ext_nodal[:, :, :3] = np.einsum("qa,eqd,eq->ead", ctx.N, load, ctx.jxw)
        return r_int - f_ext_nodal.reshape(ctx.n_elem, ctx.n_nodes * 6)

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent translational and shell rotary inertia mass matrix."""
        _E, _nu, t_h, _load, rho = self._eval_shell_props(ctx)
        M = np.zeros((ctx.n_elem, ctx.n_nodes * 6, ctx.n_nodes * 6), dtype=np.float64)
        m_trans = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho * t_h, ctx.jxw)
        m_rot = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho * (t_h ** 3) / 12.0, ctx.jxw)
        for c in range(3):
            M[:, c::6, c::6] = m_trans
        for c in range(3, 6):
            M[:, c::6, c::6] = m_rot
        return M


def compute_shell_stress(
    geometry: "Geometry",
    dof_manager: "DOFManager",
    solution: NDArray[np.float64],
    material_db: "MaterialDB",
    shell_form: Optional[MindlinShellForm] = None,
    field_name: str = "u",
    domains: Optional[Sequence[TagIdentifier]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Recover L2-projected nodal shell membrane stress, outer-fiber stress, and von Mises stress.

    Evaluates top and bottom outer-surface plane stress
    ``sigma_{top/bot} = D_ps * (eps_m +/- 0.5 * t * kappa)`` in local surface
    coordinates ``(e1, e2)`` and returns the envelope maximum von Mises stress.
    """
    from awkt.assembly.numba_kernels import compute_manifold_kinematics_numba
    from awkt.mesh.quadrature import get_quadrature
    from awkt.mesh.reference_elements import get_reference_element
    from awkt.weak_forms.elasticity import _stress_invariants

    if geometry.spatial_dim != 3:
        raise ValueError("compute_shell_stress requires 3D shell geometry.")
    u_nodal = dof_manager.extract_field(solution, field_name)
    wf_ref = shell_form if shell_form is not None else MindlinShellForm(field_name=field_name, domains=domains or ())

    lump = np.zeros(geometry.n_nodes, dtype=np.float64)
    mem_acc = np.zeros((geometry.n_nodes, 3), dtype=np.float64)
    vm_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    tag_filter = set(geometry.resolve_tags(domains, dim=2)) if domains else None

    for _bidx, blk in geometry.get_blocks_by_dim(2):
        ref = get_reference_element(blk.cell_type)
        quad = get_quadrature(blk.cell_type, ref.default_quadrature_order)
        N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
        dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
        w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

        for tag_id in np.unique(blk.physical_tags):
            tid = int(tag_id)
            if tag_filter is not None and tid not in tag_filter:
                continue
            eids = np.flatnonzero(blk.physical_tags == tid)
            if eids.size == 0:
                continue
            conn = np.ascontiguousarray(blk.connectivity[eids], dtype=np.int64)
            grad_N, jxw, qp_coords, _normals, tangents = compute_manifold_kinematics_numba(
                geometry.coords, conn, N_ref, dN_ref, w_ref
            )
            u_el = u_nodal[conn]  # (E, N, 6)
            grads = np.einsum("eac,eqar->eqcr", u_el, grad_N)
            e1 = tangents[:, :, 0, :]
            e2 = tangents[:, :, 1, :]
            du1, du2 = grads[:, :, :3, 0], grads[:, :, :3, 1]
            dt1, dt2 = grads[:, :, 3:6, 0], grads[:, :, 3:6, 1]

            eps_m = np.stack(
                (
                    np.einsum("eqc,eqc->eq", e1, du1),
                    np.einsum("eqc,eqc->eq", e2, du2),
                    np.einsum("eqc,eqc->eq", e2, du1) + np.einsum("eqc,eqc->eq", e1, du2),
                ),
                axis=-1,
            )
            kappa = np.stack(
                (
                    np.einsum("eqc,eqc->eq", e2, dt1),
                    -np.einsum("eqc,eqc->eq", e1, dt2),
                    -np.einsum("eqc,eqc->eq", e1, dt1) + np.einsum("eqc,eqc->eq", e2, dt2),
                ),
                axis=-1,
            )

            mat = material_db.resolve(tid, wf_ref, geometry=geometry)
            kw = dict(n_elem=conn.shape[0], n_qp=N_ref.shape[0], coords=qp_coords)
            E_mod = (
                np.full((conn.shape[0], N_ref.shape[0]), wf_ref.E, dtype=np.float64)
                if wf_ref.E is not None
                else mat.evaluate("E", **kw)
            )
            nu = (
                np.full((conn.shape[0], N_ref.shape[0]), wf_ref.nu, dtype=np.float64)
                if wf_ref.nu is not None
                else mat.evaluate("nu", **kw)
            )
            t_h = (
                np.full((conn.shape[0], N_ref.shape[0]), wf_ref.thickness, dtype=np.float64)
                if wf_ref.thickness is not None
                else mat.evaluate("thickness", **kw)
            )

            D_ps = np.zeros((conn.shape[0], N_ref.shape[0], 3, 3), dtype=np.float64)
            c_ps = E_mod / (1.0 - nu * nu)
            D_ps[:, :, 0, 0] = D_ps[:, :, 1, 1] = c_ps
            D_ps[:, :, 0, 1] = D_ps[:, :, 1, 0] = c_ps * nu
            D_ps[:, :, 2, 2] = c_ps * 0.5 * (1.0 - nu)

            sig_mem = np.einsum("eqij,eqj->eqi", D_ps, eps_m)
            sig_top = np.einsum("eqij,eqj->eqi", D_ps, eps_m + 0.5 * t_h[..., None] * kappa)
            sig_bot = np.einsum("eqij,eqj->eqi", D_ps, eps_m - 0.5 * t_h[..., None] * kappa)
            vm_top, _ = _stress_invariants(sig_top, dim=2)
            vm_bot, _ = _stress_invariants(sig_bot, dim=2)
            vm_max = np.maximum(vm_top, vm_bot)

            w_ea, (mem_ea, vm_ea) = project_element_qp_to_nodes(N_ref, jxw, sig_mem, vm_max)
            np.add.at(lump, conn, w_ea)
            np.add.at(mem_acc, conn, mem_ea * w_ea[..., None])
            np.add.at(vm_acc, conn, vm_ea * w_ea)

    active = lump > 0.0
    sig_m_nodal = np.zeros_like(mem_acc)
    vm_nodal = np.zeros_like(vm_acc)
    sig_m_nodal[active] = mem_acc[active] / lump[active, None]
    vm_nodal[active] = vm_acc[active] / lump[active]
    return {"membrane_stress": sig_m_nodal, "von_mises": vm_nodal}


