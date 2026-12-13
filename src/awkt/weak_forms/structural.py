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

"""Structural manifold weak forms: Timoshenko beams, pipes, and Mindlin-Reissner shells."""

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


class TimoshenkoBeamForm(WeakForm):
    """Shear-deformable Timoshenko beam weak form on 1D curves in 2D or 3D.

    Field components per node:
        - **2D** (3 DOFs/node): ``[u_x, u_y, theta_z]``
        - **3D** (6 DOFs/node): ``[u_x, u_y, u_z, theta_x, theta_y, theta_z]``

    Uses 1-point element-midpoint reduced integration on the transverse shear
    strain to eliminate shear locking on ``line2`` elements.

    Cross-section & material parameters (resolved from constructor or ``MaterialDB``):
        - ``E`` (Young's modulus), ``nu`` (Poisson's ratio), ``rho`` (density, default 1.0)
        - ``area`` (cross-sectional area ``A``)
        - ``I_z`` (in-plane / primary second moment ``I``), ``I_y`` (3D secondary bending)
        - ``J`` (torsional constant, 3D only), ``kappa_s`` (shear correction factor, default 5/6)
        - ``distributed_load`` (optional force/length vector ``(d,)``)
    """

    def __init__(
        self,
        field_name: str = "u",
        domains: Sequence[TagIdentifier] = (),
        area: Optional[float] = None,
        I_z: Optional[float] = None,
        I_y: Optional[float] = None,
        J: Optional[float] = None,
        kappa_s: float = 5.0 / 6.0,
        E: Optional[float] = None,
        nu: Optional[float] = None,
        ref_vec: Optional[Sequence[float]] = None,
        name: str = "timoshenko_beam",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize 2D/3D Timoshenko beam weak form on 1D curve manifolds."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(E is None or nu is None or area is None or I_z is None),
            manifold_dim=1,
        )
        self.field_name = field_name
        self.area = float(area) if area is not None else None
        self.I_z = float(I_z) if I_z is not None else None
        self.I_y = float(I_y) if I_y is not None else (float(I_z) if I_z is not None else None)
        self.J = float(J) if J is not None else (2.0 * float(I_z) if I_z is not None else None)
        self.kappa_s = float(kappa_s)
        self.E = float(E) if E is not None else None
        self.nu = float(nu) if nu is not None else None
        if ref_vec is not None:
            rv = np.asarray(ref_vec, dtype=np.float64).ravel()
            if rv.size != 3 or float(np.linalg.norm(rv)) <= 1e-14:
                raise ValueError("TimoshenkoBeamForm ref_vec must be a nonzero 3D vector.")
            self.ref_vec: Optional[NDArray[np.float64]] = rv / float(np.linalg.norm(rv))
        else:
            self.ref_vec = None

    def _resolve_3d_frame(
        self, t_vec: NDArray[np.float64], n_vec: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Build right-handed orthonormal 3D beam frame ``(e1, e2, e3)`` honoring optional ``ref_vec``."""
        e1 = t_vec
        if self.ref_vec is None:
            e2 = n_vec
        else:
            rv = self.ref_vec[None, None, :]
            proj = rv - np.einsum("eqi,eqi->eq", rv, e1)[..., None] * e1
            pnorm = np.linalg.norm(proj, axis=-1, keepdims=True)
            e2 = np.where(pnorm > 1e-8, proj / np.maximum(pnorm, 1e-30), n_vec)
        e3 = np.cross(e1, e2)
        return e1, e2, e3

    def _eval_beam_params(
        self, ctx: ElementEvalContext
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Evaluate ``(EA, GAs, EI_z, EI_y, GJ, distributed_load, rho)`` per quadrature point."""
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
        G_mod = E_mod / (2.0 * (1.0 + nu))
        A = (
            np.full((ctx.n_elem, ctx.n_qp), self.area, dtype=np.float64)
            if self.area is not None
            else ctx.material.evaluate("area", **kw)
        )
        Iz = (
            np.full((ctx.n_elem, ctx.n_qp), self.I_z, dtype=np.float64)
            if self.I_z is not None
            else ctx.material.evaluate("I_z", **kw)
        )
        Iy = (
            np.full((ctx.n_elem, ctx.n_qp), self.I_y, dtype=np.float64)
            if self.I_y is not None
            else ctx.material.evaluate("I_y", **kw, default=Iz)
        )
        J_tor = (
            np.full((ctx.n_elem, ctx.n_qp), self.J, dtype=np.float64)
            if self.J is not None
            else ctx.material.evaluate("J", **kw, default=2.0 * Iz)
        )
        kap = ctx.material.evaluate("kappa_s", **kw, default=self.kappa_s)
        rho = ctx.material.evaluate("rho", **kw, default=1.0)

        if ctx.material.has("distributed_load"):
            q_load = ctx.material.evaluate("distributed_load", **kw)
        elif ctx.material.has("body_force"):
            q_load = ctx.material.evaluate("body_force", **kw) * A[..., None]
        else:
            q_load = np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)

        return E_mod * A, kap * G_mod * A, E_mod * Iz, E_mod * Iy, G_mod * J_tor, q_load, rho

    def _build_local_B(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], int]:
        """Build full-integration ``B_ab`` (axial/bending/torsion) and reduced 1-pt ``B_s`` (shear)."""
        if ctx.grad_N is None or ctx.tangents is None or ctx.normals is None:
            raise ValueError("TimoshenkoBeamForm requires 1D manifold kinematics (grad_N, tangents, normals).")
        E, Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        dN_ds = ctx.grad_N[:, :, :, 0]  # (E, Q, N)
        t_vec = ctx.tangents[:, :, 0, :]  # (E, Q, d)
        n_vec = ctx.normals  # (E, Q, d)

        if d == 2:
            n_comp = 3
            B_ab = np.zeros((E, Q, 2, N * n_comp), dtype=np.float64)
            # Axial du_s/ds and bending d(theta_z)/ds
            B_ab[:, :, 0, 0::3] = t_vec[:, :, 0:1] * dN_ds
            B_ab[:, :, 0, 1::3] = t_vec[:, :, 1:2] * dN_ds
            B_ab[:, :, 1, 2::3] = dN_ds

            if N >= 3:
                # Quadratic line3+: evaluate shear at element Gauss points (2-pt reduced shear, no spurious mode)
                B_s = np.zeros((E, Q, 1, N * n_comp), dtype=np.float64)
                B_s[:, :, 0, 0::3] = n_vec[:, :, 0:1] * dN_ds
                B_s[:, :, 0, 1::3] = n_vec[:, :, 1:2] * dN_ds
                B_s[:, :, 0, 2::3] = -ctx.N[None, :, :]
                return B_ab, B_s, n_comp

            # Linear line2: midpoint 1-point reduced shear gamma = dw_n/ds - theta_z
            B_s = np.zeros((E, 1, N * n_comp), dtype=np.float64)
            w_sum = np.sum(ctx.jxw, axis=1, keepdims=True)
            wt = ctx.jxw / np.maximum(w_sum, 1e-30)  # (E, Q)
            n_mid = np.einsum("eq,eqd->ed", wt, n_vec)
            n_mid /= np.maximum(np.linalg.norm(n_mid, axis=-1, keepdims=True), 1e-30)
            dN_mid = np.einsum("eq,eqa->ea", wt, dN_ds)
            N_mid = np.einsum("eq,qa->ea", wt, ctx.N)
            B_s[:, 0, 0::3] = n_mid[:, 0:1] * dN_mid
            B_s[:, 0, 1::3] = n_mid[:, 1:2] * dN_mid
            B_s[:, 0, 2::3] = -N_mid
            return B_ab, B_s, n_comp

        if d == 3:
            n_comp = 6
            e1, e2, e3 = self._resolve_3d_frame(t_vec, n_vec)
            B_ab = np.zeros((E, Q, 4, N * n_comp), dtype=np.float64)
            # [axial e1.du/ds, torsion e1.dtheta/ds, bend_e2 e2.dtheta/ds, bend_e3 e3.dtheta/ds]
            for c in range(3):
                B_ab[:, :, 0, c::6] = e1[:, :, c : c + 1] * dN_ds
                B_ab[:, :, 1, (3 + c) :: 6] = e1[:, :, c : c + 1] * dN_ds
                B_ab[:, :, 2, (3 + c) :: 6] = e2[:, :, c : c + 1] * dN_ds
                B_ab[:, :, 3, (3 + c) :: 6] = e3[:, :, c : c + 1] * dN_ds

            if N >= 3:
                B_s = np.zeros((E, Q, 2, N * n_comp), dtype=np.float64)
                for c in range(3):
                    B_s[:, :, 0, c::6] = e2[:, :, c : c + 1] * dN_ds
                    B_s[:, :, 0, (3 + c) :: 6] = -e3[:, :, c : c + 1] * ctx.N[None, :, :]
                    B_s[:, :, 1, c::6] = e3[:, :, c : c + 1] * dN_ds
                    B_s[:, :, 1, (3 + c) :: 6] = +e2[:, :, c : c + 1] * ctx.N[None, :, :]
                return B_ab, B_s, n_comp

            w_sum = np.sum(ctx.jxw, axis=1, keepdims=True)
            wt = ctx.jxw / np.maximum(w_sum, 1e-30)
            e2_m = np.einsum("eq,eqd->ed", wt, e2)
            e2_m /= np.maximum(np.linalg.norm(e2_m, axis=-1, keepdims=True), 1e-30)
            e3_m = np.einsum("eq,eqd->ed", wt, e3)
            e3_m /= np.maximum(np.linalg.norm(e3_m, axis=-1, keepdims=True), 1e-30)
            dN_mid = np.einsum("eq,eqa->ea", wt, dN_ds)
            N_mid = np.einsum("eq,qa->ea", wt, ctx.N)

            # Shear 1 (in e2 direction): gamma_2 = e2 . du/ds - e3 . theta
            # Shear 2 (in e3 direction): gamma_3 = e3 . du/ds + e2 . theta
            B_s = np.zeros((E, 2, N * n_comp), dtype=np.float64)
            for c in range(3):
                B_s[:, 0, c::6] = e2_m[:, c : c + 1] * dN_mid
                B_s[:, 0, (3 + c) :: 6] = -e3_m[:, c : c + 1] * N_mid
                B_s[:, 1, c::6] = e3_m[:, c : c + 1] * dN_mid
                B_s[:, 1, (3 + c) :: 6] = +e2_m[:, c : c + 1] * N_mid
            return B_ab, B_s, n_comp

        raise ValueError(f"TimoshenkoBeamForm supports 2D and 3D only, got spatial_dim={d}.")

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Timoshenko beam element stiffness matrix."""
        EA, GAs, EI_z, EI_y, GJ, _q, _rho = self._eval_beam_params(ctx)
        B_ab, B_s, _n_comp = self._build_local_B(ctx)
        d = ctx.spatial_dim

        if d == 2:
            D_ab = np.zeros((ctx.n_elem, ctx.n_qp, 2), dtype=np.float64)
            D_ab[:, :, 0] = EA
            D_ab[:, :, 1] = EI_z
            Ke = np.einsum("eqia,eqi,eqib,eq->eab", B_ab, D_ab, B_ab, ctx.jxw)
        else:
            D_ab = np.zeros((ctx.n_elem, ctx.n_qp, 4), dtype=np.float64)
            D_ab[:, :, 0] = EA
            D_ab[:, :, 1] = GJ
            D_ab[:, :, 2] = EI_y
            D_ab[:, :, 3] = EI_z
            Ke = np.einsum("eqia,eqi,eqib,eq->eab", B_ab, D_ab, B_ab, ctx.jxw)

        if B_s.ndim == 4:
            Ke += np.einsum("eq,eqia,eqib,eq->eab", GAs, B_s, B_s, ctx.jxw)
        else:
            L_e = np.sum(ctx.jxw, axis=1)
            GAs_e = np.mean(GAs, axis=1)
            Ke += np.einsum("e,eia,eib->eab", GAs_e * L_e, B_s, B_s)
        return Ke

    def _eval_thermal_strain(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate axial thermal expansion strain ``alpha * delta_T`` (zeros if omitted)."""
        if not ctx.material.has("alpha"):
            return np.zeros((ctx.n_elem, ctx.n_qp), dtype=np.float64)
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        alpha = ctx.material.evaluate("alpha", **kw)
        if ctx.material.has("delta_T"):
            dT = ctx.material.evaluate("delta_T", **kw)
        elif ctx.material.has("T"):
            T_val = ctx.material.evaluate("T", **kw)
            T_ref = ctx.material.evaluate("T_ref", **kw, default=0.0)
            dT = T_val - T_ref
        else:
            dT = np.zeros((ctx.n_elem, ctx.n_qp), dtype=np.float64)
        return alpha * dT

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute residual ``R_int(u) - f_ext``."""
        params = self._eval_beam_params(ctx)
        d = ctx.spatial_dim
        n_comp = 3 if d == 2 else 6
        return self._compute_residual_from_ctx(ctx, params, n_comp)

    def _compute_residual_from_ctx(
        self,
        ctx: ElementEvalContext,
        params: Tuple[
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        n_comp: int,
    ) -> NDArray[np.float64]:
        """Assemble internal beam force residual directly from interpolated fields and gradients."""
        EA, GAs, EI_z, EI_y, GJ, q_load, _rho = params
        eps_th = self._eval_thermal_strain(ctx)
        B_ab, B_s, _ = self._build_local_B(ctx)
        d = ctx.spatial_dim
        vals = ctx.field_values[self.field_name]  # (E, Q, n_comp)
        grads = ctx.field_gradients[self.field_name][:, :, :, 0]  # (E, Q, n_comp): du_c/ds
        t_vec = ctx.tangents[:, :, 0, :]
        n_vec = ctx.normals

        w_sum = np.sum(ctx.jxw, axis=1, keepdims=True)
        wt = ctx.jxw / np.maximum(w_sum, 1e-30)

        if d == 2:
            eps_a = np.einsum("eqi,eqi->eq", t_vec, grads[:, :, :2]) - eps_th
            kap_z = grads[:, :, 2]
            stress_ab = np.stack((EA * eps_a, EI_z * kap_z), axis=-1)
            r_int = np.einsum("eqia,eqi,eq->ea", B_ab, stress_ab, ctx.jxw)

            if B_s.ndim == 4:
                gamma_q = np.einsum("eqi,eqi->eq", n_vec, grads[:, :, :2]) - vals[:, :, 2]
                r_int += np.einsum("eq,eqa,eq->ea", GAs * gamma_q, B_s[:, :, 0, :], ctx.jxw)
            else:
                n_mid = np.einsum("eq,eqd->ed", wt, n_vec)
                n_mid /= np.maximum(np.linalg.norm(n_mid, axis=-1, keepdims=True), 1e-30)
                g_mid = np.einsum("eq,eqd->ed", wt, grads[:, :, :2])
                th_mid = np.einsum("eq,eq->e", wt, vals[:, :, 2])
                gamma = np.sum(n_mid * g_mid, axis=-1) - th_mid  # (E,)
                GAs_e = np.mean(GAs, axis=1)
                L_e = w_sum[:, 0]
                r_int += np.einsum("e,ea->ea", GAs_e * L_e * gamma, B_s[:, 0, :])
        else:
            e1, e2, e3 = self._resolve_3d_frame(t_vec, n_vec)
            eps_a = np.einsum("eqi,eqi->eq", e1, grads[:, :, :3]) - eps_th
            phi_p = np.einsum("eqi,eqi->eq", e1, grads[:, :, 3:6])
            kap_2 = np.einsum("eqi,eqi->eq", e2, grads[:, :, 3:6])
            kap_3 = np.einsum("eqi,eqi->eq", e3, grads[:, :, 3:6])
            stress_ab = np.stack((EA * eps_a, GJ * phi_p, EI_y * kap_2, EI_z * kap_3), axis=-1)
            r_int = np.einsum("eqia,eqi,eq->ea", B_ab, stress_ab, ctx.jxw)

            if B_s.ndim == 4:
                gamma_2q = np.einsum("eqi,eqi->eq", e2, grads[:, :, :3]) - np.einsum("eqi,eqi->eq", e3, vals[:, :, 3:6])
                gamma_3q = np.einsum("eqi,eqi->eq", e3, grads[:, :, :3]) + np.einsum("eqi,eqi->eq", e2, vals[:, :, 3:6])
                r_int += np.einsum("eq,eqa,eq->ea", GAs * gamma_2q, B_s[:, :, 0, :], ctx.jxw)
                r_int += np.einsum("eq,eqa,eq->ea", GAs * gamma_3q, B_s[:, :, 1, :], ctx.jxw)
            else:
                e2_m = np.einsum("eq,eqd->ed", wt, e2)
                e2_m /= np.maximum(np.linalg.norm(e2_m, axis=-1, keepdims=True), 1e-30)
                e3_m = np.einsum("eq,eqd->ed", wt, e3)
                e3_m /= np.maximum(np.linalg.norm(e3_m, axis=-1, keepdims=True), 1e-30)
                du_m = np.einsum("eq,eqd->ed", wt, grads[:, :, :3])
                th_m = np.einsum("eq,eqd->ed", wt, vals[:, :, 3:6])
                gamma_2 = np.sum(e2_m * du_m, axis=-1) - np.sum(e3_m * th_m, axis=-1)
                gamma_3 = np.sum(e3_m * du_m, axis=-1) + np.sum(e2_m * th_m, axis=-1)
                GAs_e = np.mean(GAs, axis=1)
                L_e = w_sum[:, 0]
                r_int += np.einsum("e,ea->ea", GAs_e * L_e * gamma_2, B_s[:, 0, :])
                r_int += np.einsum("e,ea->ea", GAs_e * L_e * gamma_3, B_s[:, 1, :])

        f_ext_nodal = np.zeros((ctx.n_elem, ctx.n_nodes, n_comp), dtype=np.float64)
        f_ext_nodal[:, :, :d] = np.einsum("qa,eqd,eq->ead", ctx.N, q_load, ctx.jxw)
        return r_int - f_ext_nodal.reshape(ctx.n_elem, ctx.n_nodes * n_comp)

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent translational + rotary-inertia mass matrix."""
        _EA, _GAs, _EIz, _EIy, _GJ, _q, rho = self._eval_beam_params(ctx)
        A = (
            np.full((ctx.n_elem, ctx.n_qp), self.area, dtype=np.float64)
            if self.area is not None
            else ctx.material.evaluate(
                "area", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
        )
        Iz = (
            np.full((ctx.n_elem, ctx.n_qp), self.I_z, dtype=np.float64)
            if self.I_z is not None
            else ctx.material.evaluate(
                "I_z", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
        )
        d = ctx.spatial_dim
        n_comp = 3 if d == 2 else 6
        M = np.zeros((ctx.n_elem, ctx.n_nodes * n_comp, ctx.n_nodes * n_comp), dtype=np.float64)
        m_trans = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho * A, ctx.jxw)
        for c in range(d):
            M[:, c::n_comp, c::n_comp] = m_trans
        if d == 2:
            m_rot = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho * Iz, ctx.jxw)
            M[:, 2::3, 2::3] = m_rot
        else:
            Iy = (
                np.full((ctx.n_elem, ctx.n_qp), self.I_y, dtype=np.float64)
                if self.I_y is not None
                else ctx.material.evaluate(
                    "I_y", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=float(np.mean(Iz))
                )
            )
            J_val = (
                np.full((ctx.n_elem, ctx.n_qp), self.J, dtype=np.float64)
                if self.J is not None
                else ctx.material.evaluate(
                    "J", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=float(np.mean(Iz + Iy))
                )
            )
            t_vec = ctx.tangents[:, :, 0, :]  # type: ignore[index]
            e1, e2, e3 = self._resolve_3d_frame(t_vec, ctx.normals)
            # Global rotational inertia tensor: rho * (J e1 e1^T + Iy e2 e2^T + Iz e3 e3^T)
            I_glob = (
                (rho * J_val)[..., None, None] * (e1[..., :, None] * e1[..., None, :])
                + (rho * Iy)[..., None, None] * (e2[..., :, None] * e2[..., None, :])
                + (rho * Iz)[..., None, None] * (e3[..., :, None] * e3[..., None, :])
            )
            M_rot_glob = np.einsum("qa,qb,eqij,eq->eaibj", ctx.N, ctx.N, I_glob, ctx.jxw)
            for i in range(3):
                for j in range(3):
                    M[:, (3 + i)::6, (3 + j)::6] = M_rot_glob[:, :, i, :, j]
        return M


class PipeStructuralForm(TimoshenkoBeamForm):
    """Hollow circular pipe Timoshenko beam element with optional internal-pressure axial tension.

    Derives cross-sectional area ``A``, second moment ``I``, polar moment ``J``,
    and Cowper hollow-circular shear factor ``kappa_s`` directly from ``outer_diameter``
    and ``wall_thickness``.
    """

    def __init__(
        self,
        field_name: str = "u",
        domains: Sequence[TagIdentifier] = (),
        outer_diameter: float = 0.1,
        wall_thickness: float = 0.005,
        internal_pressure: float = 0.0,
        E: Optional[float] = None,
        nu: Optional[float] = None,
        name: str = "pipe_structural",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize structural pipe beam weak form from hollow-cylinder geometry."""
        ro = 0.5 * float(outer_diameter)
        ri = ro - float(wall_thickness)
        if ri < 0.0 or wall_thickness <= 0.0:
            raise ValueError("Pipe requires 0 < wall_thickness <= 0.5 * outer_diameter.")
        area = float(np.pi * (ro * ro - ri * ri))
        I_sec = float(0.25 * np.pi * (ro ** 4 - ri ** 4))
        J_sec = 2.0 * I_sec
        # Cowper shear correction factor for hollow circular cylinder (nu_nom = 0.3)
        m_ratio = ri / ro
        nu_ref = float(nu) if nu is not None else 0.3
        m2 = m_ratio * m_ratio
        kappa = (6.0 * (1.0 + nu_ref) * (1.0 + m2) ** 2) / (
            (7.0 + 6.0 * nu_ref) * (1.0 + m2) ** 2 + (20.0 + 12.0 * nu_ref) * m2
        )
        super().__init__(
            field_name=field_name,
            domains=domains,
            area=area,
            I_z=I_sec,
            I_y=I_sec,
            J=J_sec,
            kappa_s=float(kappa),
            E=E,
            nu=nu,
            name=name,
            quadrature_order=quadrature_order,
        )
        self.outer_diameter = float(outer_diameter)
        self.wall_thickness = float(wall_thickness)
        self.inner_radius = ri
        self.internal_pressure = float(internal_pressure)

    def hoop_stress(self, pressure: Optional[float] = None) -> float:
        """Return thin/Lame inner-wall hoop stress [Pa] for internal pressure."""
        p = self.internal_pressure if pressure is None else float(pressure)
        ro = 0.5 * self.outer_diameter
        ri = self.inner_radius
        return p * (ro * ro + ri * ri) / max(ro * ro - ri * ri, 1e-30)

    def longitudinal_pressure_stress(self, pressure: Optional[float] = None) -> float:
        """Return closed-end Lame longitudinal pressure stress ``p * r_i^2 / (r_o^2 - r_i^2)`` [Pa]."""
        p = self.internal_pressure if pressure is None else float(pressure)
        ro = 0.5 * self.outer_diameter
        ri = self.inner_radius
        return p * (ri * ri) / max(ro * ro - ri * ri, 1e-30)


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


def compute_beam_stresses(
    geometry: "Geometry",
    dof_manager: "DOFManager",
    solution: NDArray[np.float64],
    material_db: "MaterialDB",
    beam_form: Optional[TimoshenkoBeamForm] = None,
    field_name: str = "u",
    domains: Optional[Sequence[TagIdentifier]] = None,
    outer_fiber_dist: Optional[float] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Recover L2-projected nodal axial force, bending moment, axial/bending stress, and von Mises stress.

    For ``PipeStructuralForm``, automatically uses ``c = outer_diameter / 2``, includes
    Lame internal-pressure hoop stress ``sigma_h``, and evaluates the combined wall-surface
    von Mises envelope across tensile and compressive bending fibers.
    """
    from awkt.assembly.numba_kernels import compute_manifold_kinematics_numba
    from awkt.mesh.quadrature import get_quadrature
    from awkt.mesh.reference_elements import get_reference_element

    wf_ref = beam_form if beam_form is not None else TimoshenkoBeamForm(field_name=field_name, domains=domains or ())
    u_nodal = dof_manager.extract_field(solution, field_name)
    d = geometry.spatial_dim

    if outer_fiber_dist is not None:
        c_fiber = float(outer_fiber_dist)
        if c_fiber <= 0.0:
            raise ValueError(f"outer_fiber_dist must be strictly positive, got {c_fiber}.")
    elif isinstance(wf_ref, PipeStructuralForm):
        c_fiber = 0.5 * wf_ref.outer_diameter
    else:
        raise ValueError(
            "compute_beam_stresses requires explicit outer_fiber_dist (> 0) for non-pipe beams "
            "(defaulting to radius of gyration sqrt(I/A) underestimates bending stress)."
        )

    sig_hoop_val = wf_ref.hoop_stress() if isinstance(wf_ref, PipeStructuralForm) else 0.0
    sig_lp_val = wf_ref.longitudinal_pressure_stress() if isinstance(wf_ref, PipeStructuralForm) else 0.0

    lump = np.zeros(geometry.n_nodes, dtype=np.float64)
    N_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    M_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    sig_ax_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    sig_b_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    vm_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    tag_filter = set(geometry.resolve_tags(domains, dim=1)) if domains else None

    for _bidx, blk in geometry.get_blocks_by_dim(1):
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
            grad_N, jxw, qp_coords, normals, tangents = compute_manifold_kinematics_numba(
                geometry.coords, conn, N_ref, dN_ref, w_ref
            )
            u_el = u_nodal[conn]
            grads = np.einsum("eac,eqar->eqcr", u_el, grad_N)[:, :, :, 0]
            vals = np.einsum("qa,eac->eqc", N_ref, u_el)

            mat = material_db.resolve(tid, wf_ref, geometry=geometry)
            ctx = ElementEvalContext(
                n_elem=conn.shape[0],
                n_qp=N_ref.shape[0],
                n_nodes=N_ref.shape[1],
                spatial_dim=d,
                ref_dim=1,
                N=N_ref,
                grad_N=grad_N,
                jxw=jxw,
                coords=qp_coords,
                normals=normals,
                field_values={field_name: vals},
                field_gradients={field_name: grads[..., None]},
                material=mat,
                tangents=tangents,
            )
            EA, _GAs, EI_z, EI_y, GJ, _q, _rho = wf_ref._eval_beam_params(ctx)
            eps_th = wf_ref._eval_thermal_strain(ctx)
            kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, coords=qp_coords)
            A = np.full_like(EA, wf_ref.area) if wf_ref.area is not None else mat.evaluate("area", **kw)
            Iz = np.full_like(EA, wf_ref.I_z) if wf_ref.I_z is not None else mat.evaluate("I_z", **kw)
            Iy = (
                np.full_like(EA, wf_ref.I_y)
                if wf_ref.I_y is not None
                else mat.evaluate("I_y", **kw, default=float(np.mean(Iz)))
            )
            J_val = (
                np.full_like(EA, wf_ref.J)
                if wf_ref.J is not None
                else mat.evaluate("J", **kw, default=float(np.mean(Iz + Iy)))
            )

            t_vec = tangents[:, :, 0, :]
            eps_a = np.einsum("eqi,eqi->eq", t_vec, grads[:, :, :d]) - eps_th
            N_ax = EA * eps_a
            sig_ax = N_ax / np.maximum(A, 1e-30)

            if d == 2:
                M_mag = np.abs(EI_z * grads[:, :, 2])
                sig_bend = M_mag * c_fiber / np.maximum(Iz, 1e-30)
                tau_tors = np.zeros_like(sig_ax)
            else:
                e1, e2, e3 = wf_ref._resolve_3d_frame(t_vec, normals)
                M2 = EI_y * np.einsum("eqi,eqi->eq", e2, grads[:, :, 3:6])
                M3 = EI_z * np.einsum("eqi,eqi->eq", e3, grads[:, :, 3:6])
                M_mag = np.sqrt(M2 * M2 + M3 * M3)
                sig_bend = c_fiber * np.sqrt(
                    (M2 / np.maximum(Iy, 1e-30)) ** 2 + (M3 / np.maximum(Iz, 1e-30)) ** 2
                )
                T_torq = GJ * np.einsum("eqi,eqi->eq", e1, grads[:, :, 3:6])
                tau_tors = np.abs(T_torq) * c_fiber / np.maximum(J_val, 1e-30)

            # Envelope von Mises combining axial + closed-end pressure +/- bending + hoop + torsion
            sig_l_plus = sig_ax + sig_lp_val + sig_bend
            sig_l_minus = sig_ax + sig_lp_val - sig_bend
            sh = sig_hoop_val
            vm_plus = np.sqrt(
                np.maximum(sig_l_plus ** 2 - sig_l_plus * sh + sh * sh + 3.0 * tau_tors ** 2, 0.0)
            )
            vm_minus = np.sqrt(
                np.maximum(sig_l_minus ** 2 - sig_l_minus * sh + sh * sh + 3.0 * tau_tors ** 2, 0.0)
            )
            vm_qp = np.maximum(vm_plus, vm_minus)

            w_ea, (N_ea, M_ea, sa_ea, sb_ea, vm_ea) = project_element_qp_to_nodes(
                N_ref, jxw, N_ax, M_mag, sig_ax, sig_bend, vm_qp
            )
            np.add.at(lump, conn, w_ea)
            np.add.at(N_acc, conn, N_ea * w_ea)
            np.add.at(M_acc, conn, M_ea * w_ea)
            np.add.at(sig_ax_acc, conn, sa_ea * w_ea)
            np.add.at(sig_b_acc, conn, sb_ea * w_ea)
            np.add.at(vm_acc, conn, vm_ea * w_ea)

    active = lump > 0.0
    out_N = np.zeros_like(N_acc)
    out_M = np.zeros_like(M_acc)
    out_sa = np.zeros_like(sig_ax_acc)
    out_sb = np.zeros_like(sig_b_acc)
    out_vm = np.zeros_like(vm_acc)
    out_N[active] = N_acc[active] / lump[active]
    out_M[active] = M_acc[active] / lump[active]
    out_sa[active] = sig_ax_acc[active] / lump[active]
    out_sb[active] = sig_b_acc[active] / lump[active]
    out_vm[active] = vm_acc[active] / lump[active]
    return {
        "axial_force": out_N,
        "axial_stress": out_sa,
        "bending_moment": out_M,
        "bending_stress": out_sb,
        "hoop_stress": np.full(geometry.n_nodes, sig_hoop_val, dtype=np.float64),
        "von_mises": out_vm,
    }
