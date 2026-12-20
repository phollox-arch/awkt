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

"""One-equation Spalart-Allmaras (SA-neg) turbulence transport weak form."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.turbulence.common import (
    WallDistanceSource,
    _eval_molecular_rho_mu,
    _eval_wall_distance_from_ctx,
    _smooth_max,
)

class SpalartAllmarasForm(WeakForm):
    """One-equation Spalart-Allmaras (SA-negative smooth formulation) turbulence transport form.

    Assembles the stabilized ``nu_tilde`` equation on ``(vel_field, nu_tilde_field)``,
    designed to compose additively with :class:`RANSNavierStokesForm`.
    Supports ``TransientSolver`` / pseudo-time stepping via :meth:`compute_element_mass`.
    """

    def __init__(
        self,
        vel_field: str = "v",
        nu_tilde_field: str = "nu_tilde",
        wall_distance: Optional[WallDistanceSource] = None,
        domains: Sequence[TagIdentifier] = (),
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        supg: bool = True,
        supg_scale: float = 1.0,
        quadrature_order: Optional[int] = None,
        name: str = "spalart_allmaras",
    ) -> None:
        """Initialize Spalart-Allmaras transport weak form."""
        super().__init__(
            name=name,
            fields=(vel_field, nu_tilde_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.nu_tilde_field = nu_tilde_field
        self.row_fields = (nu_tilde_field,)
        self.wall_distance = wall_distance
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)

    def _sa_residual_blocks(
        self,
        ctx: ElementEvalContext,
        v: NDArray[np.float64],
        grad_v: NDArray[np.float64],
        nt: NDArray[np.float64],
        grad_nt: NDArray[np.float64],
        d_w: NDArray[np.float64],
        nu_mol: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate SA-negative transport residual ``Re_nt`` of shape ``(E, N)``."""
        sigma = 2.0 / 3.0
        cb1, cb2, kappa = 0.1355, 0.622, 0.41
        cw1 = cb1 / (kappa * kappa) + (1.0 + cb2) / sigma
        cw2, cw3, cv1, cn1 = 0.3, 2.0, 7.1, 16.0
        cv1_3 = cv1**3
        cw3_6 = cw3**6

        # Vorticity magnitude Omega = sqrt(2 * W : W)
        W = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
        omega_mag = np.sqrt(2.0 * np.sum(W * W, axis=(-2, -1)) + 1e-16)

        chi = nt / np.maximum(nu_mol, 1e-20)
        pos = chi >= 0.0
        chi_p = np.where(pos, chi, 0.0)
        chi_p3 = chi_p**3
        fv1 = chi_p3 / (chi_p3 + cv1_3)
        fv2 = 1.0 - chi_p / (1.0 + chi_p * fv1)
        S_bar = nt / (kappa * kappa * d_w * d_w) * fv2
        S_tilde = np.where(
            S_bar >= -0.7 * omega_mag,
            omega_mag + S_bar,
            omega_mag + omega_mag * (0.49 * omega_mag + 0.9 * S_bar) / ((0.9 - 2.0 * 0.7) * omega_mag - S_bar),
        )
        S_tilde = np.maximum(S_tilde, 1e-10)
        r = np.minimum(nt / (S_tilde * kappa * kappa * d_w * d_w), 10.0)
        g = r + cw2 * (np.power(r, 6) - r)
        fw = g * np.power((1.0 + cw3_6) / (np.power(g, 6) + cw3_6), 1.0 / 6.0)

        # Negative branch (Allmaras 2012) guarantees smooth C^1 transition across nt=0
        chi3 = chi**3
        fn = (cn1 + chi3) / np.where(np.abs(cn1 - chi3) > 1e-12, cn1 - chi3, 1e-12)
        diff_pos = (nu_mol + nt) / sigma
        diff_neg = (nu_mol + nt * fn) / sigma
        diff_coeff = np.where(pos, diff_pos, diff_neg)

        prod_pos = cb1 * S_tilde * nt
        dest_pos = cw1 * fw * (nt / d_w) ** 2
        prod_neg = cb1 * omega_mag * nt
        dest_neg = -cw1 * (nt / d_w) ** 2
        src = np.where(pos, prod_pos - dest_pos, prod_neg - dest_neg)

        adv = np.einsum("eqd,eqd->eq", v, grad_nt)
        grad_nt_sq = np.sum(grad_nt * grad_nt, axis=-1)
        cross_diff = (cb2 / sigma) * grad_nt_sq
        r_spatial = adv - cross_diff - src

        # Galerkin residual excludes M*(u - u_prev)/dt because TransientSolver adds it via assemble_mass()
        Re_nt = np.einsum("qa,eq,eq->ea", ctx.N, r_spatial, ctx.jxw)
        Re_nt += np.einsum("eq,eqad,eqd,eq->ea", diff_coeff, ctx.grad_N, grad_nt, ctx.jxw)

        if self.supg:
            r_strong = r_spatial
            inv_dt = (
                1.0 / ctx.dt
                if (ctx.dt is not None and ctx.dt > 0.0 and self.nu_tilde_field in ctx.field_values_prev)
                else 0.0
            )
            if inv_dt > 0.0:
                r_strong = r_strong + inv_dt * (nt - ctx.field_values_prev[self.nu_tilde_field])
            vol = np.sum(ctx.jxw, axis=1)
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None]
            v_sq = np.sum(v * v, axis=-1)
            d_time = (2.0 * inv_dt) ** 2 if inv_dt > 0.0 else 0.0
            denom = np.sqrt((2.0 / h_e) ** 2 * v_sq + (4.0 * diff_coeff / (h_e * h_e)) ** 2 + d_time + 1e-24)
            tau = self.supg_scale / denom
            v_dot_gN = np.einsum("eqd,eqad->eqa", v, ctx.grad_N)
            Re_nt += np.einsum("eq,eqa,eq,eq->ea", tau, v_dot_gN, r_strong, ctx.jxw)
        return Re_nt

    def _assemble_sa(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble SA residual and element-local central-FD Jacobian."""
        if ctx.grad_N is None:
            raise ValueError("SpalartAllmarasForm requires volume gradients grad_N.")

        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + N
        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        nt = ctx.field_values[self.nu_tilde_field]
        grad_nt = ctx.field_gradients[self.nu_tilde_field]
        d_w = _eval_wall_distance_from_ctx(ctx, self.wall_distance)
        rho, mu_mol = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        nu_mol = mu_mol / np.maximum(rho, 1e-16)

        Re = np.zeros((E, n_edof), dtype=np.float64)
        Re[:, n_v:] = self._sa_residual_blocks(ctx, v, grad_v, nt, grad_nt, d_w, nu_mol)
        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        active = set(ctx.active_fields) if ctx.active_fields is not None else None
        if active is None or self.vel_field in active:
            eps_v = 1e-7 * np.maximum(np.max(np.abs(v), axis=(1, 2)), 1.0)[:, None]  # (E, 1)
            for a in range(N):
                na = ctx.N[:, a][None, :]  # (1, Q)
                gna = ctx.grad_N[:, :, a, :]  # (E, Q, d)
                for comp in range(d):
                    dv = np.zeros_like(v)
                    dv[..., comp] = na * eps_v
                    dgv = np.zeros_like(grad_v)
                    dgv[:, :, comp, :] = gna * eps_v[..., None]
                    rp = self._sa_residual_blocks(ctx, v + dv, grad_v + dgv, nt, grad_nt, d_w, nu_mol)
                    rm = self._sa_residual_blocks(ctx, v - dv, grad_v - dgv, nt, grad_nt, d_w, nu_mol)
                    Ke[:, n_v:, a * d + comp] = (rp - rm) / (2.0 * eps_v)

        if active is None or self.nu_tilde_field in active:
            eps_nt = 1e-7 * np.maximum(
                np.maximum(np.max(np.abs(nt), axis=1), np.max(nu_mol, axis=1)), 1e-4
            )[:, None]  # (E, 1)
            for a in range(N):
                dnt = ctx.N[:, a][None, :] * eps_nt
                dgnt = ctx.grad_N[:, :, a, :] * eps_nt[..., None]
                rp = self._sa_residual_blocks(ctx, v, grad_v, nt + dnt, grad_nt + dgnt, d_w, nu_mol)
                rm = self._sa_residual_blocks(ctx, v, grad_v, nt - dnt, grad_nt - dgnt, d_w, nu_mol)
                Ke[:, n_v:, n_v + a] = (rp - rm) / (2.0 * eps_nt)
        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Consistent mass matrix on ``nu_tilde`` only (zero on coupled ``v`` rows)."""
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_edof = n_v + N
        Me = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        Me[:, n_v:, n_v:] = np.einsum("qa,qb,eq->eab", ctx.N, ctx.N, ctx.jxw)
        return Me

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for Spalart-Allmaras transport."""
        Ke, Re = self._assemble_sa(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return residual for Spalart-Allmaras transport."""
        _, Re = self._assemble_sa(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Jacobian for Spalart-Allmaras transport."""
        Ke, _ = self._assemble_sa(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


