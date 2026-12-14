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

"""Steady incompressible Euler weak form for nonlinear velocity-pressure flow."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm


def _project_element_scalar_gradient(
    ctx: ElementEvalContext,
    scalar_qp: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute element-local L2-projected gradient of a quadrature-point scalar field.

    Solves ``M_e @ s_nodal = int N * s dOmega`` locally per element and evaluates
    ``grad_s = sum_a s_nodal_a * grad_N_a``. Vanishes to machine precision when
    ``scalar_qp`` is constant within an element.

    Returns:
        ``(grad_s, proj_op)`` with shapes ``(E, Q, d)`` and ``(E, N, Q)``, where
        ``proj_op = M_e^{-1} (N^T diag(jxw))`` is linear in ``scalar_qp``.
    """
    assert ctx.grad_N is not None
    N_jxw = ctx.N.T[None, :, :] * ctx.jxw[:, None, :]  # (E, N, Q)
    M_e = np.einsum("eaq,qb->eab", N_jxw, ctx.N)  # (E, N, N)
    proj_op = np.linalg.solve(M_e, N_jxw)  # (E, N, Q)
    s_nodal = np.einsum("eaq,eq->ea", proj_op, scalar_qp)  # (E, N)
    grad_s = np.einsum("ea,eqaj->eqj", s_nodal, ctx.grad_N)  # (E, Q, d)
    return grad_s, proj_op


class IncompressibleEulerForm(WeakForm):
    """Monolithic steady incompressible Euler weak form on ``(vel_field, pres_field)``.

    Solves the steady inviscid incompressible momentum and continuity equations:

        rho * (v . grad) v + grad(p) = f
        div(v) = 0

    using equal-order interpolation with optional SUPG (streamline upwind),
    PSPG (pressure-stabilized Petrov-Galerkin), and LSIC (grad-div) stabilization,
    and provides the exact analytical Newton tangent matrix.

    Material properties queried from ``MaterialDB``:
        - ``rho`` (optional, default 1.0): fluid mass density.
        - ``body_force`` or ``f`` (optional, default 0): volumetric force vector ``(d,)``.

    Note:
        Because the inviscid momentum linearization vanishes where ``v == 0``,
        ``NewtonRaphsonSolver.solve`` should be seeded with a nonzero initial
        velocity field ``u0`` in the interior.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        name: str = "incompressible_euler",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-3,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        variable_viscosity_stabilization: bool = False,
    ) -> None:
        """Initialize steady incompressible Euler weak form with stabilization settings."""
        super().__init__(
            name=name,
            fields=(vel_field, pres_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.vel_field = vel_field
        self.pres_field = pres_field
        self.stabilization = bool(stabilization)
        self.supg_scale = float(supg_scale)
        self.pspg_scale = float(pspg_scale)
        self.lsic_scale = float(lsic_scale)
        self.v_ref = float(v_ref)
        self.pressure_penalty = float(pressure_penalty)
        self.variable_viscosity_stabilization = bool(variable_viscosity_stabilization)

    def _eval_rho_and_force(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate scalar density ``rho`` and body force vector ``f`` at quadrature points."""
        rho = ctx.material.evaluate(
            "rho",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )
        if ctx.material.has("body_force"):
            bf = ctx.material.evaluate(
                "body_force",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
        elif ctx.material.has("f"):
            bf = ctx.material.evaluate(
                "f",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
        else:
            bf = np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)
        if bf.ndim == 2:
            raise ValueError("Euler body_force / f must be a vector of length spatial_dim.")
        return rho, bf

    def _eval_mu(self, ctx: ElementEvalContext) -> Optional[NDArray[np.float64]]:
        """Return dynamic viscosity ``mu`` of shape ``(E, Q)``, or ``None`` for inviscid Euler."""
        return None

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Internal hook returning ``(mu, dmu_dgdot_over_gdot, eps)`` for generalized Newtonian fluids."""
        _ = grad_v
        return self._eval_mu(ctx), None, None

    def _eval_frame_kinematics(
        self, ctx: ElementEvalContext
    ) -> Optional[Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]]:
        """Internal hook for rotating/moving-frame (MRF/ALE) kinematics.

        Subclasses (such as Steady MRF now or future Transient ALE) may override
        this to return ``(u_frame, omega_tensor)`` where:
        - ``u_frame`` has shape ``(E, Q, d)``: local frame/mesh velocity so
          convective transport uses relative velocity ``v - u_frame``.
        - ``omega_tensor`` (optional) has shape ``(d, d)`` or ``(E, Q, d, d)``:
          skew-symmetric frame spin tensor ``W`` satisfying ``(W @ v)_i = (Omega x v)_i``.
          Pass ``None`` for pure translational / non-rotating frame motion.
        """
        return None

    def _stabilization_params(
        self,
        ctx: ElementEvalContext,
        v: NDArray[np.float64],
        rho: NDArray[np.float64],
        mu: Optional[NDArray[np.float64]],
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Compute ``(tau_supg, dtau_supg_dv, tau_pspg, dtau_pspg_dv, tau_lsic, dtau_lsic_dv)``."""
        vol = np.sum(ctx.jxw, axis=1)  # (E,)
        p_ord = float(max(ctx.polynomial_order, 1))
        h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None] / p_ord  # (E, 1)
        v_sq = np.sum(v * v, axis=-1)  # (E, Q)
        s = v_sq + self.v_ref * self.v_ref
        v_reg = np.sqrt(s)

        a_inv = (2.0 / h_e) ** 2  # (E, 1)
        if mu is not None:
            nu_kin = mu / rho
            d_visc = (4.0 * nu_kin / (h_e * h_e)) ** 2
        else:
            d_visc = 0.0
        d_time = (
            (2.0 / ctx.dt) ** 2
            if (ctx.dt is not None and ctx.dt > 0.0 and self.vel_field in ctx.field_values_prev)
            else 0.0
        )

        denom_sq = a_inv * s + d_visc + d_time
        tau_base = 1.0 / np.sqrt(denom_sq)
        tau_supg = self.supg_scale * tau_base
        tau_pspg = self.pspg_scale * tau_base
        tau_lsic = self.lsic_scale * rho * h_e * v_reg
        self._last_denom_sq = denom_sq

        # d(denom_sq^{-1/2})/dv_j = -a_inv * tau_base^3 * v_j = -tau_base * (a_inv * v_j / denom_sq)
        factor = -(a_inv[..., None] * v) / denom_sq[..., None]  # (E, Q, d)
        dtau_supg = tau_supg[..., None] * factor
        dtau_pspg = tau_pspg[..., None] * factor
        dtau_lsic = (tau_lsic / s)[..., None] * v
        return tau_supg, dtau_supg, tau_pspg, dtau_pspg, tau_lsic, dtau_lsic

    def _assemble_blocks(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble Euler/Navier-Stokes element residual and optionally exact Newton tangent."""
        if ctx.grad_N is None:
            raise ValueError(f"{type(self).__name__} requires volume gradients grad_N.")

        E, _Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        grad_N_p = ctx.field_grad_N.get(self.pres_field, ctx.grad_N)
        assert grad_N_p is not None
        n_v = N * d
        n_p = N_p.shape[1]
        n_edof = n_v + n_p

        v = ctx.field_values[self.vel_field]  # (E, Q, d)
        grad_v = ctx.field_gradients[self.vel_field]  # (E, Q, d, d): dv_i/dx_j
        p = ctx.field_values[self.pres_field]  # (E, Q)
        grad_p = ctx.field_gradients[self.pres_field]  # (E, Q, d)

        frame = self._eval_frame_kinematics(ctx)
        if frame is not None:
            u_frame, omega_raw = frame
            v_conv = v - np.asarray(u_frame, dtype=np.float64)
            W_omega = (
                np.broadcast_to(np.asarray(omega_raw, dtype=np.float64), (E, _Q, d, d))
                if omega_raw is not None
                else None
            )
        else:
            v_conv = v
            W_omega = None

        rho, bf = self._eval_rho_and_force(ctx)
        mu, dmu_over_gdot, eps_visc = self._eval_mu_and_tangent(ctx, grad_v)
        conv = np.einsum("eqj,eqij->eqi", v_conv, grad_v)  # (E, Q, d)
        div_v = np.einsum("eqii->eq", grad_v)  # (E, Q)
        r_m = rho[..., None] * conv + grad_p - bf
        two_eps: Optional[NDArray[np.float64]] = None
        if mu is not None:
            two_eps = grad_v + np.swapaxes(grad_v, -1, -2)
        lap_N: Optional[NDArray[np.float64]] = None
        lap_plus_gdv: Optional[NDArray[np.float64]] = None
        if mu is not None and ctx.hess_N is not None and self.vel_field in ctx.field_hessians:
            H_v = ctx.field_hessians[self.vel_field]  # (E, Q, d, d, d): d^2 v_i / (dx_j dx_k)
            lap_v = np.einsum("eqikk->eqi", H_v)
            grad_div_v = np.einsum("eqkik->eqi", H_v)
            lap_plus_gdv = lap_v + grad_div_v
            r_m = r_m - mu[..., None] * lap_plus_gdv
            lap_N = np.einsum("eqakk->eqa", ctx.hess_N)
        grad_mu: Optional[NDArray[np.float64]] = None
        mu_proj_op: Optional[NDArray[np.float64]] = None
        if (
            self.variable_viscosity_stabilization
            and self.stabilization
            and mu is not None
            and two_eps is not None
        ):
            # Variable intra-element viscosity strong residual: -2 * eps(v) . grad(mu_hat)
            grad_mu, mu_proj_op = _project_element_scalar_gradient(ctx, mu)
            r_m = r_m - np.einsum("eqij,eqj->eqi", two_eps, grad_mu)
        coriolis: Optional[NDArray[np.float64]] = None
        if W_omega is not None:
            coriolis = np.einsum("eqij,eqj->eqi", W_omega, v)
            r_m = r_m + rho[..., None] * coriolis
        inv_dt = (
            1.0 / ctx.dt
            if (ctx.dt is not None and ctx.dt > 0.0 and self.vel_field in ctx.field_values_prev)
            else 0.0
        )
        if inv_dt > 0.0:
            v_prev = ctx.field_values_prev[self.vel_field]
            r_m = r_m + (rho * inv_dt)[..., None] * (v - v_prev)

        # Cache strong-residual ingredients for coupled subclasses (e.g. RANS d(r_m)/d(turb))
        self._last_r_m = r_m
        self._last_lap_plus_gdv = lap_plus_gdv
        self._last_mu_proj_op = mu_proj_op
        self._last_two_eps = two_eps

        Re_v = np.einsum("qa,eq,eqi,eq->eai", ctx.N, rho, conv, ctx.jxw)
        if coriolis is not None:
            Re_v += np.einsum("qa,eq,eqi,eq->eai", ctx.N, rho, coriolis, ctx.jxw)
        Re_v -= np.einsum("qa,eqi,eq->eai", ctx.N, bf, ctx.jxw)
        Re_v -= np.einsum("eqai,eq,eq->eai", ctx.grad_N, p, ctx.jxw)
        if mu is not None and two_eps is not None:
            Re_v += np.einsum("eq,eqij,eqaj,eq->eai", mu, two_eps, ctx.grad_N, ctx.jxw)

        Re_p = np.einsum("qa,eq,eq->ea", N_p, div_v, ctx.jxw)
        if self.pressure_penalty != 0.0:
            Re_p += self.pressure_penalty * np.einsum("qa,eq,eq->ea", N_p, p, ctx.jxw)

        K_vv = np.zeros((E, N, d, N, d), dtype=np.float64) if compute_jacobian else None
        K_vp = np.zeros((E, N, d, n_p), dtype=np.float64) if compute_jacobian else None
        K_pv = np.zeros((E, n_p, N, d), dtype=np.float64) if compute_jacobian else None
        K_pp = np.zeros((E, n_p, n_p), dtype=np.float64) if compute_jacobian else None

        v_dot_gN = np.einsum("eqk,eqbk->eqb", v_conv, ctx.grad_N)
        if compute_jacobian:
            assert K_vv is not None and K_vp is not None and K_pv is not None and K_pp is not None
            k_adv_diag = np.einsum("qa,eq,eqb,eq->eab", ctx.N, rho, v_dot_gN, ctx.jxw)
            for i in range(d):
                K_vv[:, :, i, :, i] += k_adv_diag
            K_vv += np.einsum("qa,eq,eqij,qb,eq->eaibj", ctx.N, rho, grad_v, ctx.N, ctx.jxw)
            if W_omega is not None:
                K_vv += np.einsum("qa,eq,eqij,qb,eq->eaibj", ctx.N, rho, W_omega, ctx.N, ctx.jxw)
            if mu is not None:
                k_visc_diag = np.einsum("eq,eqaj,eqbj,eq->eab", mu, ctx.grad_N, ctx.grad_N, ctx.jxw)
                for i in range(d):
                    K_vv[:, :, i, :, i] += k_visc_diag
                K_vv += np.einsum("eq,eqak,eqbi,eq->eaibk", mu, ctx.grad_N, ctx.grad_N, ctx.jxw)
                if dmu_over_gdot is not None and eps_visc is not None:
                    e_gN = np.einsum("eqij,eqaj->eqai", eps_visc, ctx.grad_N)
                    K_vv += np.einsum("eq,eqai,eqbk,eq->eaibk", 4.0 * dmu_over_gdot, e_gN, e_gN, ctx.jxw)
            K_vp -= np.einsum("eqai,qb,eq->eaib", ctx.grad_N, N_p, ctx.jxw)
            K_pv += np.einsum("qa,eqbj,eq->eabj", N_p, ctx.grad_N, ctx.jxw)
            if self.pressure_penalty != 0.0:
                K_pp += self.pressure_penalty * np.einsum("qa,qb,eq->eab", N_p, N_p, ctx.jxw)

        if self.stabilization:
            tau_supg, dtau_supg, tau_pspg, dtau_pspg, tau_lsic, dtau_lsic = self._stabilization_params(
                ctx, v_conv, rho, mu
            )

            if self.supg_scale != 0.0:
                Re_v += np.einsum("eq,eqa,eqi,eq->eai", tau_supg, v_dot_gN, r_m, ctx.jxw)
                if compute_jacobian:
                    assert K_vv is not None and K_vp is not None
                    K_vv += np.einsum(
                        "eqj,qb,eqa,eqi,eq->eaibj", dtau_supg, ctx.N, v_dot_gN, r_m, ctx.jxw
                    )
                    K_vv += np.einsum(
                        "eq,eqaj,qb,eqi,eq->eaibj", tau_supg, ctx.grad_N, ctx.N, r_m, ctx.jxw
                    )
                    k_supg_diag = np.einsum(
                        "eq,eq,eqa,eqb,eq->eab", tau_supg, rho, v_dot_gN, v_dot_gN, ctx.jxw
                    )
                    if inv_dt > 0.0:
                        k_supg_diag = k_supg_diag + inv_dt * np.einsum(
                            "eq,eq,eqa,qb,eq->eab", tau_supg, rho, v_dot_gN, ctx.N, ctx.jxw
                        )
                    for i in range(d):
                        K_vv[:, :, i, :, i] += k_supg_diag
                    K_vv += np.einsum(
                        "eq,eq,eqa,eqij,qb,eq->eaibj", tau_supg, rho, v_dot_gN, grad_v, ctx.N, ctx.jxw
                    )
                    if W_omega is not None:
                        K_vv += np.einsum(
                            "eq,eq,eqa,eqij,qb,eq->eaibj", tau_supg, rho, v_dot_gN, W_omega, ctx.N, ctx.jxw
                        )
                    if mu is not None and lap_N is not None and ctx.hess_N is not None:
                        k_supg_v_diag = np.einsum(
                            "eq,eq,eqa,eqb,eq->eab", tau_supg, mu, v_dot_gN, lap_N, ctx.jxw
                        )
                        for i in range(d):
                            K_vv[:, :, i, :, i] -= k_supg_v_diag
                        K_vv -= np.einsum(
                            "eq,eq,eqa,eqbij,eq->eaibj", tau_supg, mu, v_dot_gN, ctx.hess_N, ctx.jxw
                        )
                    if grad_mu is not None:
                        gN_dot_gmu = np.einsum("eqbj,eqj->eqb", ctx.grad_N, grad_mu)
                        k_supg_gmu_diag = np.einsum(
                            "eq,eqa,eqb,eq->eab", tau_supg, v_dot_gN, gN_dot_gmu, ctx.jxw
                        )
                        for i in range(d):
                            K_vv[:, :, i, :, i] -= k_supg_gmu_diag
                        K_vv -= np.einsum(
                            "eq,eqa,eqbi,eqk,eq->eaibk",
                            tau_supg,
                            v_dot_gN,
                            ctx.grad_N,
                            grad_mu,
                            ctx.jxw,
                        )
                    if dmu_over_gdot is not None and eps_visc is not None and mu is not None:
                        vol_s = np.sum(ctx.jxw, axis=1)
                        p_ord = float(max(ctx.polynomial_order, 1))
                        h_s = np.power(np.maximum(vol_s, 1e-30), 1.0 / d)[:, None] / p_ord
                        c_visc = 32.0 * mu / ((rho * h_s * h_s) ** 2)
                        dtau_supg_dg = -0.5 * tau_supg * c_visc / self._last_denom_sq * (2.0 * dmu_over_gdot)
                        e_gN = np.einsum("eqij,eqaj->eqai", eps_visc, ctx.grad_N)
                        K_vv += np.einsum("eq,eqa,eqi,eqbk,eq->eaibk", dtau_supg_dg, v_dot_gN, r_m, e_gN, ctx.jxw)
                        if lap_plus_gdv is not None:
                            K_vv -= np.einsum(
                                "eq,eq,eqa,eqi,eqbk,eq->eaibk",
                                tau_supg,
                                2.0 * dmu_over_gdot,
                                v_dot_gN,
                                lap_plus_gdv,
                                e_gN,
                                ctx.jxw,
                            )
                        if mu_proj_op is not None and two_eps is not None:
                            two_eps_gN = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                            W_supg = np.einsum("eq,eqa,eqic,eq->eaic", tau_supg, v_dot_gN, two_eps_gN, ctx.jxw)
                            U_supg = np.einsum("eaic,ecr->eair", W_supg, mu_proj_op)
                            K_vv -= np.einsum("eair,er,erbk->eaibk", U_supg, 2.0 * dmu_over_gdot, e_gN)
                    K_vp += np.einsum("eq,eqa,eqbi,eq->eaib", tau_supg, v_dot_gN, grad_N_p, ctx.jxw)

            if self.pspg_scale != 0.0:
                inv_rho = 1.0 / rho
                gN_dot_rm = np.einsum("eqai,eqi->eqa", grad_N_p, r_m)
                Re_p += np.einsum("eq,eq,eqa,eq->ea", tau_pspg, inv_rho, gN_dot_rm, ctx.jxw)
                if compute_jacobian:
                    assert K_pv is not None and K_pp is not None
                    K_pv += np.einsum(
                        "eqj,eq,qb,eqa,eq->eabj", dtau_pspg, inv_rho, ctx.N, gN_dot_rm, ctx.jxw
                    )
                    K_pv += np.einsum("eq,eqaj,eqb,eq->eabj", tau_pspg, grad_N_p, v_dot_gN, ctx.jxw)
                    gN_gradv = np.einsum("eqai,eqij->eqaj", grad_N_p, grad_v)
                    K_pv += np.einsum("eq,eqaj,qb,eq->eabj", tau_pspg, gN_gradv, ctx.N, ctx.jxw)
                    if W_omega is not None:
                        K_pv += np.einsum("eq,eqai,eqij,qb,eq->eabj", tau_pspg, grad_N_p, W_omega, ctx.N, ctx.jxw)
                    if mu is not None and lap_N is not None and ctx.hess_N is not None:
                        K_pv -= np.einsum(
                            "eq,eq,eq,eqaj,eqb,eq->eabj",
                            tau_pspg,
                            inv_rho,
                            mu,
                            grad_N_p,
                            lap_N,
                            ctx.jxw,
                        )
                        K_pv -= np.einsum(
                            "eq,eq,eq,eqai,eqbij,eq->eabj",
                            tau_pspg,
                            inv_rho,
                            mu,
                            grad_N_p,
                            ctx.hess_N,
                            ctx.jxw,
                        )
                    if grad_mu is not None:
                        gN_dot_gmu_p = np.einsum("eqbj,eqj->eqb", ctx.grad_N, grad_mu)
                        K_pv -= np.einsum(
                            "eq,eq,eqak,eqb,eq->eabk",
                            tau_pspg,
                            inv_rho,
                            grad_N_p,
                            gN_dot_gmu_p,
                            ctx.jxw,
                        )
                        K_pv -= np.einsum(
                            "eq,eq,eqai,eqbi,eqk,eq->eabk",
                            tau_pspg,
                            inv_rho,
                            grad_N_p,
                            ctx.grad_N,
                            grad_mu,
                            ctx.jxw,
                        )
                    if dmu_over_gdot is not None and eps_visc is not None and mu is not None:
                        vol_s = np.sum(ctx.jxw, axis=1)
                        p_ord = float(max(ctx.polynomial_order, 1))
                        h_s = np.power(np.maximum(vol_s, 1e-30), 1.0 / d)[:, None] / p_ord
                        c_visc = 32.0 * mu / ((rho * h_s * h_s) ** 2)
                        dtau_pspg_dg = -0.5 * tau_pspg * c_visc / self._last_denom_sq * (2.0 * dmu_over_gdot)
                        e_gN = np.einsum("eqij,eqaj->eqai", eps_visc, ctx.grad_N)
                        K_pv += np.einsum("eq,eq,eqa,eqbk,eq->eabk", dtau_pspg_dg, inv_rho, gN_dot_rm, e_gN, ctx.jxw)
                        if lap_plus_gdv is not None:
                            gN_dot_lpg = np.einsum("eqai,eqi->eqa", grad_N_p, lap_plus_gdv)
                            K_pv -= np.einsum(
                                "eq,eq,eq,eqa,eqbk,eq->eabk",
                                tau_pspg,
                                inv_rho,
                                2.0 * dmu_over_gdot,
                                gN_dot_lpg,
                                e_gN,
                                ctx.jxw,
                            )
                        if mu_proj_op is not None and two_eps is not None:
                            two_eps_gN_p = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                            gN_two_eps_gN = np.einsum("eqai,eqic->eqac", grad_N_p, two_eps_gN_p)
                            W_pspg = np.einsum("eq,eq,eqac,eq->eac", tau_pspg, inv_rho, gN_two_eps_gN, ctx.jxw)
                            U_pspg = np.einsum("eac,ecr->ear", W_pspg, mu_proj_op)
                            K_pv -= np.einsum("ear,er,erbk->eabk", U_pspg, 2.0 * dmu_over_gdot, e_gN)
                    if inv_dt > 0.0:
                        K_pv += inv_dt * np.einsum(
                            "eq,eqaj,qb,eq->eabj", tau_pspg, grad_N_p, ctx.N, ctx.jxw
                        )
                    K_pp += np.einsum(
                        "eq,eq,eqai,eqbi,eq->eab", tau_pspg, inv_rho, grad_N_p, grad_N_p, ctx.jxw
                    )

            if self.lsic_scale != 0.0:
                Re_v += np.einsum("eq,eqai,eq,eq->eai", tau_lsic, ctx.grad_N, div_v, ctx.jxw)
                if compute_jacobian:
                    assert K_vv is not None
                    K_vv += np.einsum(
                        "eqj,qb,eqai,eq,eq->eaibj", dtau_lsic, ctx.N, ctx.grad_N, div_v, ctx.jxw
                    )
                    K_vv += np.einsum(
                        "eq,eqai,eqbj,eq->eaibj", tau_lsic, ctx.grad_N, ctx.grad_N, ctx.jxw
                    )

        Re = np.empty((E, n_edof), dtype=np.float64)
        Re[:, :n_v] = Re_v.reshape(E, n_v)
        Re[:, n_v:] = Re_p

        if not compute_jacobian:
            return None, Re

        assert K_vv is not None and K_vp is not None and K_pv is not None and K_pp is not None
        Ke = np.empty((E, n_edof, n_edof), dtype=np.float64)
        Ke[:, :n_v, :n_v] = K_vv.reshape(E, n_v, n_v)
        Ke[:, :n_v, n_v:] = K_vp.reshape(E, n_v, n_p)
        Ke[:, n_v:, :n_v] = K_pv.reshape(E, n_p, n_v)
        Ke[:, n_v:, n_v:] = K_pp
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute exact Newton tangent ``Ke`` and residual ``Re`` simultaneously."""
        Ke, Re = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute steady incompressible Euler element residual ``[R_v, R_p]``."""
        _, Re = self._assemble_blocks(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Newton tangent matrix for steady/transient incompressible flow."""
        Ke, _ = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute block-diagonal fluid inertial mass matrix on velocity DOFs (zero on pressure)."""
        rho = ctx.material.evaluate(
            "rho",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        n_v = N * d
        n_edof = n_v + N_p.shape[1]
        M = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        m_scalar = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho, ctx.jxw)
        for i in range(d):
            M[:, i:n_v:d, i:n_v:d] = m_scalar
        return M
