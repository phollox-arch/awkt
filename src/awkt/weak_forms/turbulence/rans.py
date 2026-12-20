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

"""Coupled RANS Navier-Stokes momentum & continuity weak form (SA and k-omega SST)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm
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

class RANSNavierStokesForm(IncompressibleNavierStokesForm):
    """Coupled RANS momentum + continuity weak form reading SA ``nu_tilde`` or SST/EARSM ``(k, omega)``.

    Pairs additively on the same ``DOFManager`` with :class:`SpalartAllmarasForm`
    (``turb_model='spalart_allmaras'``), :class:`KOmegaSSTForm` (``turb_model='k_omega_sst'``),
    or :class:`WJBSLEARSMForm` (``turb_model='wj_bsl_earsm'``).
    Assembles momentum-pressure blocks, nonlinear EARSM extra-anisotropy stress (when active),
    and ``K_{v, turb}`` eddy-viscosity tangents.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        turb_model: str = "spalart_allmaras",
        nu_tilde_field: str = "nu_tilde",
        k_field: str = "k",
        omega_field: str = "omega",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        name: str = "rans_navier_stokes",
        variable_viscosity_stabilization: bool = True,
        log_omega: bool = False,
        frame_omega: Optional[Sequence[float]] = None,
        earsm_anisotropy_scale: float = 1.0,
        c_tau: float = 6.0,
    ) -> None:
        """Initialize coupled RANS incompressible Navier-Stokes weak form."""
        tm = turb_model.lower()
        if tm not in ("spalart_allmaras", "k_omega_sst", "wj_bsl_earsm"):
            raise ValueError(
                f"Unknown turb_model {turb_model!r}; expected 'spalart_allmaras', 'k_omega_sst', or 'wj_bsl_earsm'."
            )
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            mu=mu,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.turb_model = tm
        self.nu_tilde_field = nu_tilde_field
        self.k_field = k_field
        self.omega_field = omega_field
        self.wall_distance = wall_distance
        self.log_omega = bool(log_omega)
        self.frame_omega = (
            np.asarray(frame_omega, dtype=np.float64) if frame_omega is not None else None
        )
        self.earsm_anisotropy_scale = float(earsm_anisotropy_scale)
        self.c_tau = float(c_tau)
        self.rho = float(rho) if rho is not None else None
        self.requires_material = self.rho is None or self.mu is None
        self.turb_fields: Tuple[str, ...] = (
            (nu_tilde_field,) if tm == "spalart_allmaras" else (k_field, omega_field)
        )
        self.fields = (vel_field, pres_field, *self.turb_fields)
        self.row_fields = (vel_field, pres_field)

    def _eval_rho_and_force(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate fluid density (supporting inline ``rho`` override) and body force."""
        rho_mat, bf = super()._eval_rho_and_force(ctx)
        if self.rho is not None:
            rho_mat = np.full((ctx.n_elem, ctx.n_qp), self.rho, dtype=np.float64)
        return rho_mat, bf

    def _eval_mu(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return effective dynamic viscosity ``mu + mu_t`` from active turbulence field(s)."""
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        if self.turb_model == "spalart_allmaras":
            mu_t, _ = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
        elif self.turb_model == "wj_bsl_earsm":
            from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

            w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
            mu_t, _, _, _, _, _ = _earsm_wallin_johansson(
                ctx.field_values[self.k_field],
                w_phys,
                ctx.field_gradients[self.vel_field],
                rho,
                mu_mol,
                frame_omega=self.frame_omega,
                c_tau=self.c_tau,
            )
        else:
            d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
            w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(
                ctx.field_values[self.k_field],
                w_phys,
                ctx.field_gradients[self.vel_field],
                d_w,
                rho,
                mu_mol,
            )
        return mu_mol + mu_t

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Return ``(mu_eff, dmu_dS / S, eps)`` including exact SST Bradshaw-limiter strain tangent."""
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        if self.turb_model == "spalart_allmaras":
            mu_t, _ = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
            return mu_mol + mu_t, None, None
        if self.turb_model == "wj_bsl_earsm":
            from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

            w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
            mu_t, _, _, _, _, _ = _earsm_wallin_johansson(
                ctx.field_values[self.k_field],
                w_phys,
                grad_v,
                rho,
                mu_mol,
                frame_omega=self.frame_omega,
                c_tau=self.c_tau,
            )
            return mu_mol + mu_t, None, None

        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        k_val = ctx.field_values[self.k_field]
        w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
        mu_t, _k_pos, w_pos, f2 = _sst_eddy_viscosity_and_blend(
            k_val, w_phys, grad_v, d_w, rho, mu_mol
        )
        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        s_reg = 1e-8
        s_mag = np.sqrt(2.0 * np.sum(eps * eps, axis=(-2, -1)) + s_reg * s_reg)
        a1 = 0.31
        a_arg = a1 * w_pos
        b_arg = s_mag * f2
        diff = a_arg - b_arg
        sm_eps = 1e-8
        rad = np.sqrt(diff * diff + sm_eps * sm_eps)
        denom = b_arg + 0.5 * (diff + rad)
        ddenom_db = 0.5 * (1.0 - diff / rad)
        dmu_ds = -(mu_t / denom) * ddenom_db * f2
        return mu_mol + mu_t, dmu_ds / s_mag, eps

    def _assemble_rans(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble `(v, p)` blocks + turbulence couplings into ``(v, p, *turb_fields)`` arrays."""
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        n_p = N_p.shape[1]
        if not compute_jacobian:
            Re_vp = super().compute_element_residual(ctx)
            E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
            n_v = N * d
            n_vp = n_v + n_p
            n_t = len(self.turb_fields) * N
            Re = np.zeros((E, n_vp + n_t), dtype=np.float64)
            Re[:, :n_vp] = Re_vp
            if self.turb_model == "wj_bsl_earsm" and self.earsm_anisotropy_scale != 0.0:
                from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

                assert ctx.grad_N is not None
                rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
                w_phys = _decode_omega(ctx.field_values[self.omega_field], self.log_omega)
                _, a_ex, _, k_pos, _, _ = _earsm_wallin_johansson(
                    ctx.field_values[self.k_field],
                    w_phys,
                    ctx.field_gradients[self.vel_field],
                    rho,
                    mu_mol,
                    frame_omega=self.frame_omega,
                    c_tau=self.c_tau,
                )
                Re_ex = -self.earsm_anisotropy_scale * np.einsum(
                    "eq,eq,eqij,eqaj,eq->eai", rho, k_pos, a_ex, ctx.grad_N, ctx.jxw
                )
                Re[:, :n_v] += Re_ex.reshape(E, n_v)
            return None, Re

        Ke_vp, Re_vp = super().compute_element_system(ctx)
        E, _Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_vp = n_v + n_p
        n_t = len(self.turb_fields) * N
        Re = np.zeros((E, n_vp + n_t), dtype=np.float64)
        Ke = np.zeros((E, n_vp + n_t, n_vp + n_t), dtype=np.float64)
        Re[:, :n_vp] = Re_vp
        Ke[:, :n_vp, :n_vp] = Ke_vp

        # Exact quadrature-point chain-rule tangents d(Re_v, Re_p)/d(turb) contracted through ctx.N
        assert ctx.grad_N is not None
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        grad_p = ctx.field_gradients[self.pres_field]
        rho, bf = self._eval_rho_and_force(ctx)
        _, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)

        d_tau_ex_list: Optional[list] = None
        if self.turb_model == "spalart_allmaras":
            mu_t, dmu_dnt = _sa_eddy_viscosity(ctx.field_values[self.nu_tilde_field], rho, mu_mol)
            dmu_list = [dmu_dnt]
        elif self.turb_model == "wj_bsl_earsm":
            from awkt.weak_forms.turbulence.earsm import _earsm_wallin_johansson

            k_val = ctx.field_values[self.k_field]
            w_raw = ctx.field_values[self.omega_field]
            w_phys = _decode_omega(w_raw, self.log_omega)
            mu_t, a_ex, _, k_pos, _, _ = _earsm_wallin_johansson(
                k_val, w_phys, grad_v, rho, mu_mol, frame_omega=self.frame_omega, c_tau=self.c_tau
            )
            if self.earsm_anisotropy_scale != 0.0:
                Re_ex = -self.earsm_anisotropy_scale * np.einsum(
                    "eq,eq,eqij,eqaj,eq->eai", rho, k_pos, a_ex, ctx.grad_N, ctx.jxw
                )
                Re[:, :n_v] += Re_ex.reshape(E, n_v)
            eps_k = 1e-7 * max(float(np.max(np.abs(k_val))), 1e-4)
            eps_w = 1e-7 * max(float(np.max(np.abs(w_raw))), 1.0)
            mu_kp, aex_kp, _, kp_p, _, _ = _earsm_wallin_johansson(
                k_val + eps_k, w_phys, grad_v, rho, mu_mol, frame_omega=self.frame_omega, c_tau=self.c_tau
            )
            mu_km, aex_km, _, kp_m, _, _ = _earsm_wallin_johansson(
                k_val - eps_k, w_phys, grad_v, rho, mu_mol, frame_omega=self.frame_omega, c_tau=self.c_tau
            )
            mu_wp, aex_wp, _, k_wp, _, _ = _earsm_wallin_johansson(
                k_val,
                _decode_omega(w_raw + eps_w, self.log_omega),
                grad_v,
                rho,
                mu_mol,
                frame_omega=self.frame_omega,
                c_tau=self.c_tau,
            )
            mu_wm, aex_wm, _, k_wm, _, _ = _earsm_wallin_johansson(
                k_val,
                _decode_omega(w_raw - eps_w, self.log_omega),
                grad_v,
                rho,
                mu_mol,
                frame_omega=self.frame_omega,
                c_tau=self.c_tau,
            )
            dmu_list = [(mu_kp - mu_km) / (2.0 * eps_k), (mu_wp - mu_wm) / (2.0 * eps_w)]
            if self.earsm_anisotropy_scale != 0.0:
                scale = self.earsm_anisotropy_scale
                dtau_dk = (
                    scale
                    * rho[:, :, None, None]
                    * (kp_p[:, :, None, None] * aex_kp - kp_m[:, :, None, None] * aex_km)
                    / (2.0 * eps_k)
                )
                dtau_dw = (
                    scale
                    * rho[:, :, None, None]
                    * (k_wp[:, :, None, None] * aex_wp - k_wm[:, :, None, None] * aex_wm)
                    / (2.0 * eps_w)
                )
                d_tau_ex_list = [dtau_dk, dtau_dw]
        else:
            d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
            k_val = ctx.field_values[self.k_field]
            w_raw = ctx.field_values[self.omega_field]
            w_phys = _decode_omega(w_raw, self.log_omega)
            mu_t, _, _, _ = _sst_eddy_viscosity_and_blend(k_val, w_phys, grad_v, d_w, rho, mu_mol)
            eps_k = 1e-7 * max(float(np.max(np.abs(k_val))), 1e-4)
            eps_w = 1e-7 * max(float(np.max(np.abs(w_raw))), 1.0)
            mu_kp = _sst_eddy_viscosity_and_blend(k_val + eps_k, w_phys, grad_v, d_w, rho, mu_mol)[0]
            mu_km = _sst_eddy_viscosity_and_blend(k_val - eps_k, w_phys, grad_v, d_w, rho, mu_mol)[0]
            mu_wp = _sst_eddy_viscosity_and_blend(
                k_val, _decode_omega(w_raw + eps_w, self.log_omega), grad_v, d_w, rho, mu_mol
            )[0]
            mu_wm = _sst_eddy_viscosity_and_blend(
                k_val, _decode_omega(w_raw - eps_w, self.log_omega), grad_v, d_w, rho, mu_mol
            )[0]
            dmu_list = [(mu_kp - mu_km) / (2.0 * eps_k), (mu_wp - mu_wm) / (2.0 * eps_w)]

        two_eps = grad_v + np.swapaxes(grad_v, -1, -2)

        dtau_dmu: Optional[NDArray[np.float64]] = None
        tau_supg_r: Optional[NDArray[np.float64]] = None
        tau_pspg_r: Optional[NDArray[np.float64]] = None
        v_dot_gN: Optional[NDArray[np.float64]] = None
        r_m: Optional[NDArray[np.float64]] = None
        gN_dot_rm: Optional[NDArray[np.float64]] = None
        lap_plus_gdv = self._last_lap_plus_gdv
        gN_dot_lpg: Optional[NDArray[np.float64]] = None
        U_supg_r: Optional[NDArray[np.float64]] = None
        U_pspg_r: Optional[NDArray[np.float64]] = None
        inv_rho = 1.0 / rho
        if self.stabilization:
            mu_eff = mu_mol + mu_t
            vol = np.sum(ctx.jxw, axis=1)
            p_ord = float(max(ctx.polynomial_order, 1))
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / d)[:, None] / p_ord
            tau_base = 1.0 / np.sqrt(self._last_denom_sq)
            tau_supg_r = self.supg_scale * tau_base
            tau_pspg_r = self.pspg_scale * tau_base
            c_visc = 32.0 * mu_eff / ((rho * h_e * h_e) ** 2)
            dtau_dmu = -0.5 * tau_base * c_visc / self._last_denom_sq
            r_m = self._last_r_m
            if self.supg_scale != 0.0:
                v_dot_gN = np.einsum("eqk,eqak->eqa", v, ctx.grad_N)
                if self._last_mu_proj_op is not None:
                    two_eps_gN = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                    W_supg_r = np.einsum("eq,eqa,eqic,eq->eaic", tau_supg_r, v_dot_gN, two_eps_gN, ctx.jxw)
                    U_supg_r = np.einsum("eaic,ecr->eair", W_supg_r, self._last_mu_proj_op)
            if self.pspg_scale != 0.0:
                grad_N_p = ctx.field_grad_N.get(self.pres_field, ctx.grad_N)
                assert grad_N_p is not None
                gN_dot_rm = np.einsum("eqai,eqi->eqa", grad_N_p, r_m)
                if lap_plus_gdv is not None:
                    gN_dot_lpg = np.einsum("eqai,eqi->eqa", grad_N_p, lap_plus_gdv)
                if self._last_mu_proj_op is not None:
                    two_eps_gN_p = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                    gN_two_eps_gN = np.einsum("eqai,eqic->eqac", grad_N_p, two_eps_gN_p)
                    W_pspg_r = np.einsum("eq,eq,eqac,eq->eac", tau_pspg_r, inv_rho, gN_two_eps_gN, ctx.jxw)
                    U_pspg_r = np.einsum("eac,ecr->ear", W_pspg_r, self._last_mu_proj_op)

        for t_idx, dmu_dphi in enumerate(dmu_list):
            col_offset = n_vp + t_idx * N
            K_v_phi = np.einsum("eq,eqij,eqaj,qb,eq->eaib", dmu_dphi, two_eps, ctx.grad_N, ctx.N, ctx.jxw)
            if d_tau_ex_list is not None:
                K_v_phi = K_v_phi - np.einsum(
                    "eqij,eqaj,qb,eq->eaib", d_tau_ex_list[t_idx], ctx.grad_N, ctx.N, ctx.jxw
                )
            if dtau_dmu is not None and r_m is not None:
                dtau_dphi = dtau_dmu * dmu_dphi
                if self.supg_scale != 0.0 and v_dot_gN is not None and tau_supg_r is not None:
                    K_v_phi = K_v_phi + np.einsum(
                        "eq,eqa,eqi,qb,eq->eaib", self.supg_scale * dtau_dphi, v_dot_gN, r_m, ctx.N, ctx.jxw
                    )
                    if lap_plus_gdv is not None:
                        K_v_phi = K_v_phi - np.einsum(
                            "eq,eq,eqa,eqi,qb,eq->eaib",
                            tau_supg_r,
                            dmu_dphi,
                            v_dot_gN,
                            lap_plus_gdv,
                            ctx.N,
                            ctx.jxw,
                        )
                    if U_supg_r is not None:
                        K_v_phi = K_v_phi - np.einsum("eair,er,rb->eaib", U_supg_r, dmu_dphi, ctx.N)
                if self.pspg_scale != 0.0 and gN_dot_rm is not None and tau_pspg_r is not None:
                    K_p_phi = np.einsum(
                        "eq,eq,eqa,qb,eq->eab",
                        self.pspg_scale * dtau_dphi,
                        inv_rho,
                        gN_dot_rm,
                        ctx.N,
                        ctx.jxw,
                    )
                    if gN_dot_lpg is not None:
                        K_p_phi = K_p_phi - np.einsum(
                            "eq,eq,eq,eqa,qb,eq->eab",
                            tau_pspg_r,
                            inv_rho,
                            dmu_dphi,
                            gN_dot_lpg,
                            ctx.N,
                            ctx.jxw,
                        )
                    if U_pspg_r is not None:
                        K_p_phi = K_p_phi - np.einsum("ear,er,rb->eab", U_pspg_r, dmu_dphi, ctx.N)
                    Ke[:, n_v:n_vp, col_offset : col_offset + N] = K_p_phi
            Ke[:, :n_v, col_offset : col_offset + N] = K_v_phi.reshape(E, n_v, N)

        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute fluid inertial mass matrix padded to ``(v, p, *turb_fields)`` DOF width."""
        M_vp = super().compute_element_mass(ctx)
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        N_p = ctx.field_N.get(self.pres_field, ctx.N)
        n_vp = N * d + N_p.shape[1]
        n_t = len(self.turb_fields) * N
        Me = np.zeros((E, n_vp + n_t, n_vp + n_t), dtype=np.float64)
        Me[:, :n_vp, :n_vp] = M_vp
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return coupled element ``(Ke, Re)`` on ``(v, p, *turb_fields)``."""
        Ke, Re = self._assemble_rans(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element residual on ``(v, p, *turb_fields)``."""
        _, Re = self._assemble_rans(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element Jacobian on ``(v, p, *turb_fields)``."""
        Ke, _ = self._assemble_rans(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


