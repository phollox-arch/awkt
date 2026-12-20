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

"""Two-equation Menter k-omega SST (with log_omega & Smirnov-Menter SST-CC) and postprocessing."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import Geometry, TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.turbulence.common import (
    WallDistanceSource,
    _decode_omega,
    _eval_molecular_rho_mu,
    _eval_wall_distance_from_ctx,
    _sa_eddy_viscosity,
    _smooth_max,
    _smooth_pos,
    _sst_eddy_viscosity_and_blend,
)

def _project_strain_material_derivative(
    ctx: ElementEvalContext,
    v: NDArray[np.float64],
    eps: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute steady ``DS_ij/Dt = (v . grad) S_ij`` via lumped L2 nodal projection.

    Projects Gauss-point strain-rate tensors ``eps`` of shape ``(E, Q, d, d)`` onto
    mesh nodes with strictly positive lumped weights (standard row-sum on linear
    elements, normalized ``N^2`` weights on higher-order elements so constant strain
    tensors are reproduced exactly on every element type), then differentiates via
    ``grad_N`` and contracts with ``v``.
    """
    if ctx.grad_N is None or ctx.connectivity is None or ctx.n_mesh_nodes <= 0:
        return np.zeros_like(eps)
    d = ctx.spatial_dim
    # Positive partition-of-unity projection weights (exact for constant tensors)
    if float(np.min(ctx.N)) >= -1e-12:
        w_q = ctx.N  # (Q, N)
    else:
        n_sq = ctx.N * ctx.N
        w_q = n_sq / np.sum(n_sq, axis=1, keepdims=True)

    m_e = np.einsum("qa,eq->ea", w_q, ctx.jxw)  # (E, N)
    rhs_e = np.einsum("qa,eqij,eq->eaij", w_q, eps, ctx.jxw)  # (E, N, d, d)

    m_lumped = np.zeros(ctx.n_mesh_nodes, dtype=np.float64)
    s_nodal = np.zeros((ctx.n_mesh_nodes, d, d), dtype=np.float64)
    np.add.at(m_lumped, ctx.connectivity, m_e)
    np.add.at(s_nodal, ctx.connectivity, rhs_e)
    s_nodal /= np.maximum(m_lumped[:, None, None], 1e-30)

    s_elem = s_nodal[ctx.connectivity]  # (E, N, d, d)
    v_dot_gN = np.einsum("eqk,eqak->eqa", v, ctx.grad_N)  # (E, Q, N)
    return np.einsum("eqa,eaij->eqij", v_dot_gN, s_elem)  # (E, Q, d, d)


def _smirnov_menter_curvature_factor(
    grad_v: NDArray[np.float64],
    eps: NDArray[np.float64],
    ds_dt: NDArray[np.float64],
    w_pos: NDArray[np.float64],
    frame_omega: Optional[NDArray[np.float64]] = None,
    c_r1: float = 1.0,
    c_r2: float = 2.0,
    c_r3: float = 1.0,
    max_factor: float = 1.25,
) -> NDArray[np.float64]:
    """Compute Smirnov & Menter (2009) SST-CC rotation/curvature multiplier ``f_r1``.

    Returns ``f_r1 = max(0, min(f_rotation, max_factor))`` of shape ``(E, Q)``:
        - ``f_r1 = 1`` in pure shear / straight-streamline flow (``DS/Dt = 0``, ``S = Omega``).
        - ``f_r1 > 1`` (up to ``max_factor = 1.25``) in centrifugally unstable curvature/rotation.
        - ``f_r1 < 1`` (down to ``0.0``) in stabilizing convex curvature / solid-body rotation.
    """
    d = grad_v.shape[-1]
    omega_t = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
    if frame_omega is not None:
        # Absolute vorticity tensor: Omega_abs_ij = Omega_rel_ij - eps_ijk * frame_omega_k
        rot_t = np.zeros((d, d), dtype=np.float64)
        if d == 2:
            wz = float(frame_omega[-1])
            rot_t[0, 1] = -wz
            rot_t[1, 0] = wz
        elif d == 3:
            wx, wy, wz = float(frame_omega[0]), float(frame_omega[1]), float(frame_omega[2])
            rot_t[0, 1], rot_t[1, 0] = -wz, wz
            rot_t[0, 2], rot_t[2, 0] = wy, -wy
            rot_t[1, 2], rot_t[2, 1] = -wx, wx
        omega_t = omega_t + rot_t[None, None, :, :]

    s_sq = 2.0 * np.sum(eps * eps, axis=(-2, -1))
    om_sq = 2.0 * np.sum(omega_t * omega_t, axis=(-2, -1))
    s_mag = np.sqrt(np.maximum(s_sq, 0.0))
    om_mag = np.sqrt(np.maximum(om_sq, 0.0))

    d_sq = np.maximum(s_sq, 0.09 * w_pos * w_pos)
    d_mag = np.sqrt(np.maximum(d_sq, 1e-30))

    # r* = S / Omega, r_tilde = 2 * Omega_ik * S_jk * (DS_ij/Dt) / (Omega * D^3)
    om_safe = np.maximum(om_mag, 1e-12)
    r_star = s_mag / om_safe
    num = 2.0 * np.einsum("eqik,eqjk,eqij->eq", omega_t, eps, ds_dt)
    denom = om_safe * np.maximum(d_mag * d_sq, 1e-30)
    r_tilde = num / denom

    f_rot = (1.0 + c_r1) * (2.0 * r_star / (1.0 + r_star)) * (1.0 - c_r3 * np.arctan(c_r2 * r_tilde)) - c_r1
    f_r1 = np.clip(f_rot, 0.0, max_factor)
    # In quiescent regions (both S and Omega ~ 0), recover neutral f_r1 = 1.0
    quiescent = (s_mag < 1e-10) & (om_mag < 1e-10)
    return np.where(quiescent, 1.0, f_r1)


class KOmegaSSTForm(WeakForm):
    """Menter (2003) two-equation SST k-omega turbulence transport form.

    Assembles stabilized ``(k, omega)`` transport equations on ``(vel_field, k_field, omega_field)``
    with smooth positivity bounds, ``F1`` inner/outer blending, bounded shear production,
    and ``compute_element_mass`` for transient/pseudo-time stepping. Composes additively with
    :class:`RANSNavierStokesForm`.
    """

    def __init__(
        self,
        vel_field: str = "v",
        k_field: str = "k",
        omega_field: str = "omega",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        k_reg: float = 1e-10,
        omega_min: float = 1e-3,
        supg: bool = True,
        supg_scale: float = 1.0,
        quadrature_order: Optional[int] = None,
        name: str = "k_omega_sst",
        log_omega: bool = False,
        curvature_correction: bool = False,
        frame_omega: Optional[Sequence[float]] = None,
        cc_max_factor: float = 1.25,
    ) -> None:
        """Initialize Menter SST k-omega transport weak form.

        Args:
            log_omega: When ``True``, ``omega_field`` stores ``tilde_omega = ln(omega)``
                so ``omega = exp(tilde_omega) > 0`` identically without positivity clipping,
                and the transformed log-omega transport equation is assembled.
            curvature_correction: When ``True``, enables the Smirnov & Menter (2009)
                ``SST-CC`` rotation/curvature correction (multiplying ``P_k`` and
                ``P_omega`` by ``f_r1`` computed via lumped L2 nodal projection of the
                strain-rate material derivative ``DS_ij/Dt``).
            frame_omega: Optional system rotation angular velocity vector ``(rad/s)``
                for rotating-frame / MRF simulations when ``curvature_correction=True``.
            cc_max_factor: Upper cap on ``f_r1`` (default ``1.25`` per Smirnov & Menter 2009).
        """
        super().__init__(
            name=name,
            fields=(vel_field, k_field, omega_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.k_field = k_field
        self.omega_field = omega_field
        self.row_fields = (k_field, omega_field)
        self.wall_distance = wall_distance
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.k_reg = float(k_reg)
        self.omega_min = float(omega_min)
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)
        self.log_omega = bool(log_omega)
        self.curvature_correction = bool(curvature_correction)
        self.frame_omega = (
            np.asarray(frame_omega, dtype=np.float64) if frame_omega is not None else None
        )
        self.cc_max_factor = float(cc_max_factor)
        self._use_earsm = False
        self.c_tau = 6.0

    def _sst_residual_blocks(
        self,
        ctx: ElementEvalContext,
        v: NDArray[np.float64],
        grad_v: NDArray[np.float64],
        k_val: NDArray[np.float64],
        grad_k: NDArray[np.float64],
        w_val: NDArray[np.float64],
        grad_w: NDArray[np.float64],
        d_w: NDArray[np.float64],
        rho: NDArray[np.float64],
        mu_mol: NDArray[np.float64],
        ds_dt: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(Re_k, Re_w)`` of shapes ``(E, N)`` for Menter SST 2003 (raw or log-omega)."""
        nu_mol = mu_mol / np.maximum(rho, 1e-16)
        w_phys = _decode_omega(w_val, self.log_omega)
        beta_star = 0.09
        sig_w2 = 0.856

        if self._use_earsm:
            from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

            mu_t, _a_ex, pk_raw, k_pos, w_pos, _c_mu_eff = _earsm_wallin_johansson(
                k_val, w_phys, grad_v, rho, mu_mol, frame_omega=self.frame_omega, c_tau=self.c_tau
            )
        else:
            mu_t, k_pos, w_pos, _f2 = _sst_eddy_viscosity_and_blend(
                k_val, w_phys, grad_v, d_w, rho, mu_mol, k_reg=self.k_reg, omega_min=self.omega_min
            )

        gk_gw_dof = np.sum(grad_k * grad_w, axis=-1)
        # In log_omega mode: grad(omega) / omega = grad(ln omega), so w cancels cleanly
        gk_gw_over_w = gk_gw_dof if self.log_omega else (gk_gw_dof / w_pos)
        cd_kw = np.maximum(2.0 * rho * sig_w2 * gk_gw_over_w, 1e-10)
        arg1 = np.minimum(
            np.maximum(np.sqrt(k_pos) / (beta_star * w_pos * d_w), 500.0 * nu_mol / (d_w * d_w * w_pos)),
            4.0 * rho * sig_w2 * k_pos / (cd_kw * d_w * d_w),
        )
        f1 = np.tanh(np.power(np.minimum(arg1, 20.0), 4))

        if self._use_earsm:
            # Menter Baseline (BSL) constants (inner sigma_k1 = 0.50)
            sig_k = 0.50 * f1 + 1.0 * (1.0 - f1)
            sig_w = 0.50 * f1 + 0.856 * (1.0 - f1)
            beta = 0.075 * f1 + 0.0828 * (1.0 - f1)
            gamma = 0.5532 * f1 + 0.4404 * (1.0 - f1)
        else:
            sig_k = 0.85 * f1 + 1.0 * (1.0 - f1)
            sig_w = 0.50 * f1 + 0.856 * (1.0 - f1)
            beta = 0.075 * f1 + 0.0828 * (1.0 - f1)
            gamma = (5.0 / 9.0) * f1 + 0.44 * (1.0 - f1)

        diff_k = mu_mol + sig_k * mu_t
        diff_w = mu_mol + sig_w * mu_t

        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        pk_cap = 10.0 * beta_star * rho * k_pos * w_pos
        if self._use_earsm:
            p_k = np.minimum(pk_raw, pk_cap)
            prod_w = gamma * (w_pos / np.maximum(k_pos, self.k_reg)) * p_k
        else:
            s_sq = 2.0 * np.sum(eps * eps, axis=(-2, -1))
            pk_raw = mu_t * s_sq
            p_k = np.minimum(pk_raw, pk_cap)
            # Algebraically cancel mu_t in omega production to avoid 0/0 spikes near k=0 walls
            nu_t = np.maximum(mu_t / np.maximum(rho, 1e-16), 1e-16)
            prod_w = gamma * rho * np.minimum(s_sq, pk_cap / (rho * nu_t))

        if self.curvature_correction:
            ds_dt_eff = (
                ds_dt
                if ds_dt is not None
                else _project_strain_material_derivative(ctx, v, eps)
            )
            f_r1 = _smirnov_menter_curvature_factor(
                grad_v,
                eps,
                ds_dt_eff,
                w_pos,
                frame_omega=self.frame_omega,
                max_factor=self.cc_max_factor,
            )
            p_k = f_r1 * p_k
            prod_w = f_r1 * prod_w

        adv_k = rho * np.einsum("eqd,eqd->eq", v, grad_k)
        adv_w = rho * np.einsum("eqd,eqd->eq", v, grad_w)
        r_k_spatial = adv_k - p_k + beta_star * rho * w_pos * k_pos
        if self.log_omega:
            # Transformed equation for tilde_w = ln(omega) (divided by omega = exp(tilde_w))
            grad_w_sq = np.sum(grad_w * grad_w, axis=-1)
            cross_w_log = 2.0 * (1.0 - f1) * rho * sig_w2 * gk_gw_dof / w_pos
            r_w_spatial = adv_w - diff_w * grad_w_sq - (prod_w / w_pos) + beta * rho * w_pos - cross_w_log
        else:
            cross_w = 2.0 * (1.0 - f1) * rho * sig_w2 * gk_gw_over_w
            r_w_spatial = adv_w - prod_w + beta * rho * w_pos * w_pos - cross_w

        # Galerkin residuals exclude M*(u - u_prev)/dt because TransientSolver adds it via assemble_mass()
        Re_k = np.einsum("qa,eq,eq->ea", ctx.N, r_k_spatial, ctx.jxw) + np.einsum(
            "eq,eqad,eqd,eq->ea", diff_k, ctx.grad_N, grad_k, ctx.jxw
        )
        Re_w = np.einsum("qa,eq,eq->ea", ctx.N, r_w_spatial, ctx.jxw) + np.einsum(
            "eq,eqad,eqd,eq->ea", diff_w, ctx.grad_N, grad_w, ctx.jxw
        )

        if self.supg:
            r_k_strong = r_k_spatial
            r_w_strong = r_w_spatial
            inv_dt = 1.0 / ctx.dt if (ctx.dt is not None and ctx.dt > 0.0) else 0.0
            if inv_dt > 0.0:
                if self.k_field in ctx.field_values_prev:
                    r_k_strong = r_k_strong + rho * inv_dt * (k_val - ctx.field_values_prev[self.k_field])
                if self.omega_field in ctx.field_values_prev:
                    r_w_strong = r_w_strong + rho * inv_dt * (w_val - ctx.field_values_prev[self.omega_field])
            vol = np.sum(ctx.jxw, axis=1)
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None]
            v_sq = np.sum(v * v, axis=-1)
            v_dot_gN = np.einsum("eqd,eqad->eqa", v, ctx.grad_N)
            d_time_k = (2.0 * inv_dt) ** 2 if (inv_dt > 0.0 and self.k_field in ctx.field_values_prev) else 0.0
            d_time_w = (2.0 * inv_dt) ** 2 if (inv_dt > 0.0 and self.omega_field in ctx.field_values_prev) else 0.0
            tau_k = self.supg_scale / np.sqrt(
                (2.0 / h_e) ** 2 * v_sq + (4.0 * (diff_k / rho) / (h_e * h_e)) ** 2 + d_time_k + 1e-24
            )
            tau_w = self.supg_scale / np.sqrt(
                (2.0 / h_e) ** 2 * v_sq + (4.0 * (diff_w / rho) / (h_e * h_e)) ** 2 + d_time_w + 1e-24
            )
            Re_k += np.einsum("eq,eqa,eq,eq->ea", tau_k, v_dot_gN, r_k_strong, ctx.jxw)
            Re_w += np.einsum("eq,eqa,eq,eq->ea", tau_w, v_dot_gN, r_w_strong, ctx.jxw)

        return Re_k, Re_w

    def _assemble_sst(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble SST k-omega residuals and element-local central-FD Jacobians."""
        if ctx.grad_N is None:
            raise ValueError("KOmegaSSTForm requires volume gradients grad_N.")

        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + 2 * N
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        k_val = ctx.field_values[self.k_field]
        grad_k = ctx.field_gradients[self.k_field]
        w_val = ctx.field_values[self.omega_field]
        grad_w = ctx.field_gradients[self.omega_field]
        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)

        ds_dt = None
        if self.curvature_correction:
            eps_base = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
            ds_dt = _project_strain_material_derivative(ctx, v, eps_base)

        Re = np.zeros((E, n_edof), dtype=np.float64)
        Re_k, Re_w = self._sst_residual_blocks(
            ctx, v, grad_v, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
        )
        Re[:, n_v : n_v + N] = Re_k
        Re[:, n_v + N :] = Re_w
        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)

        def _write_col(col_idx: int, rk_p, rw_p, rk_m, rw_m, eps_step: NDArray[np.float64]) -> None:
            inv_2e = 0.5 / eps_step
            Ke[:, n_v : n_v + N, col_idx] = (rk_p - rk_m) * inv_2e
            Ke[:, n_v + N :, col_idx] = (rw_p - rw_m) * inv_2e

        active = set(ctx.active_fields) if ctx.active_fields is not None else None
        if active is None or self.vel_field in active:
            eps_v = 1e-7 * np.maximum(np.max(np.abs(v), axis=(1, 2)), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                na = ctx.N[:, a][None, :]
                gna = ctx.grad_N[:, :, a, :]
                for comp in range(d):
                    dv = np.zeros_like(v)
                    dv[..., comp] = na * eps_v
                    dgv = np.zeros_like(grad_v)
                    dgv[:, :, comp, :] = gna * eps_v[..., None]
                    rkp, rwp = self._sst_residual_blocks(
                        ctx, v + dv, grad_v + dgv, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                    )
                    rkm, rwm = self._sst_residual_blocks(
                        ctx, v - dv, grad_v - dgv, k_val, grad_k, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                    )
                    _write_col(a * d + comp, rkp, rwp, rkm, rwm, eps_v)

        if active is None or self.k_field in active:
            eps_k = 1e-7 * np.maximum(np.max(np.abs(k_val), axis=1), 1e-4)[:, None]  # (E, 1)
            for a in range(N):
                dk = ctx.N[:, a][None, :] * eps_k
                dgk = ctx.grad_N[:, :, a, :] * eps_k[..., None]
                rkp, rwp = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val + dk, grad_k + dgk, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                rkm, rwm = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val - dk, grad_k - dgk, w_val, grad_w, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                _write_col(n_v + a, rkp, rwp, rkm, rwm, eps_k)

        if active is None or self.omega_field in active:
            eps_w = 1e-7 * np.maximum(np.max(np.abs(w_val), axis=1), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                dw = ctx.N[:, a][None, :] * eps_w
                dgw = ctx.grad_N[:, :, a, :] * eps_w[..., None]
                rkp, rwp = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val, grad_k, w_val + dw, grad_w + dgw, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                rkm, rwm = self._sst_residual_blocks(
                    ctx, v, grad_v, k_val, grad_k, w_val - dw, grad_w - dgw, d_w, rho, mu_mol, ds_dt=ds_dt
                )
                _write_col(n_v + N + a, rkp, rwp, rkm, rwm, eps_w)

        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Consistent ``rho * N_a N_b`` mass matrix on ``(k, omega)`` (zero on ``v`` rows)."""
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + 2 * N
        rho, _ = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        m_blk = np.einsum("eq,qa,qb,eq->eab", rho, ctx.N, ctx.N, ctx.jxw)
        Me = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        Me[:, n_v : n_v + N, n_v : n_v + N] = m_blk
        Me[:, n_v + N :, n_v + N :] = m_blk
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for SST k-omega transport."""
        Ke, Re = self._assemble_sst(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return residual for SST k-omega transport."""
        _, Re = self._assemble_sst(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Jacobian for SST k-omega transport."""
        Ke, _ = self._assemble_sst(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


def evaluate_turbulence_eddy_viscosity(
    model: str,
    geometry: Geometry,
    dof_manager,
    solution: NDArray[np.float64],
    rho: float = 1.0,
    mu: float = 1e-4,
    wall_distance: Optional[Union[NDArray[np.float64], WallDistanceSource]] = None,
    vel_field: str = "v",
    nu_tilde_field: str = "nu_tilde",
    k_field: str = "k",
    omega_field: str = "omega",
    log_omega: bool = False,
) -> Dict[str, NDArray[np.float64]]:
    """Evaluate nodal turbulent eddy viscosity ``mu_t`` and ``mu_t / mu`` ratio for ParaView export."""
    rho_arr = np.full((1, geometry.n_nodes), float(rho), dtype=np.float64)
    mu_arr = np.full((1, geometry.n_nodes), float(mu), dtype=np.float64)
    tm = model.lower()
    if tm == "spalart_allmaras":
        nt = dof_manager.extract_field(solution, nu_tilde_field)[None, :]
        mu_t, _ = _sa_eddy_viscosity(nt, rho_arr, mu_arr)
        mu_t_n = mu_t[0]
        return {"eddy_viscosity": mu_t_n, "viscosity_ratio": mu_t_n / max(float(mu), 1e-16)}

    if tm in ("k_omega_sst", "wj_bsl_earsm"):
        k_val = _smooth_pos(dof_manager.extract_field(solution, k_field), eps=1e-12)
        w_raw = dof_manager.extract_field(solution, omega_field)
        w_val = _decode_omega(w_raw, log_omega) if log_omega else _smooth_max(w_raw, 1e-3, eps=1e-4)
        if (tm == "wj_bsl_earsm" or wall_distance is not None) and vel_field in dof_manager.fields:
            from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
            from awkt.mesh.quadrature import get_quadrature
            from awkt.mesh.reference_elements import get_reference_element

            v_nodal = dof_manager.extract_field(solution, vel_field)
            d = geometry.spatial_dim
            lump = np.zeros(geometry.n_nodes, dtype=np.float64)
            grad_acc = np.zeros((geometry.n_nodes, d, d), dtype=np.float64)
            for _blk_idx, blk in geometry.get_blocks_by_dim(geometry.topological_dim):
                ref = get_reference_element(blk.cell_type)
                quad = get_quadrature(blk.cell_type, ref.default_quadrature_order)
                N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
                dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
                w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)
                grad_N, jxw, _qp = compute_volume_kinematics_numba(
                    geometry.coords, blk.connectivity, N_ref, dN_ref, w_ref
                )
                v_elem = v_nodal[blk.connectivity]  # (E, N, d)
                gv_qp = np.einsum("eqad,eac->eqcd", grad_N, v_elem)  # (E, Q, d, d)
                np.add.at(lump, blk.connectivity, np.einsum("qa,eq->ea", N_ref, jxw))
                np.add.at(grad_acc, blk.connectivity, np.einsum("qa,eqcd,eq->eacd", N_ref, gv_qp, jxw))
            active = lump > 0.0
            grad_nodal = np.zeros_like(grad_acc)
            grad_nodal[active] = grad_acc[active] / lump[active, None, None]

            if tm == "wj_bsl_earsm":
                from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

                mu_t, _a_ex, _pk, _kp, _wp, c_mu_eff = _earsm_wallin_johansson(
                    k_val[None, :],
                    w_val[None, :],
                    grad_nodal[None, :, :, :],
                    rho_arr,
                    mu_arr,
                )
                mu_t_n = mu_t[0]
                return {
                    "eddy_viscosity": mu_t_n,
                    "viscosity_ratio": mu_t_n / max(float(mu), 1e-16),
                    "c_mu_eff": c_mu_eff[0],
                }

            if callable(wall_distance):
                try:
                    d_w_nodal = np.asarray(wall_distance(geometry.coords, 0.0), dtype=np.float64)
                except TypeError:
                    d_w_nodal = np.asarray(wall_distance(geometry.coords), dtype=np.float64)
            else:
                d_w_nodal = np.broadcast_to(np.asarray(wall_distance, dtype=np.float64), (geometry.n_nodes,)).copy()
            d_w_nodal = np.maximum(d_w_nodal, 1e-8)

            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(
                k_val[None, :],
                w_val[None, :],
                grad_nodal[None, :, :, :],
                d_w_nodal[None, :],
                rho_arr,
                mu_arr,
            )
            mu_t_n = mu_t[0]
        else:
            mu_t_n = float(rho) * k_val / w_val
        return {"eddy_viscosity": mu_t_n, "viscosity_ratio": mu_t_n / max(float(mu), 1e-16)}

    raise ValueError(
        f"Unsupported RANS model {model!r}; expected 'spalart_allmaras', 'k_omega_sst', or 'wj_bsl_earsm'."
    )
