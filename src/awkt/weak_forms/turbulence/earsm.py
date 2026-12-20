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

"""Wallin-Johansson (2000) Baseline Explicit Algebraic Reynolds Stress Model (WJ-BSL-EARSM).

Implements the 3D/2D closed-form Wallin & Johansson (2000) EARSM constitutive law
coupled with Menter's Baseline (BSL) k-omega transport equations (as in ANSYS Fluent/CFX):

- Closed-form cubic solution for ``N(II_S, II_Omega)`` with ``c_1 = 1.8``, ``c_2 = 5/9``.
- Realizable turbulent time scale ``tau = max(1/(beta* omega), C_tau sqrt(nu/(beta* k omega)))``.
- Effective eddy viscosity ``mu_t_eff = rho * k * tau * C_mu_eff`` with
  ``C_mu_eff = -0.5 * (beta_1 + II_Omega * beta_6)``.
- Nonlinear extra-anisotropy tensor ``a_ex`` capturing normal-stress anisotropy,
  streamline curvature, swirl, and secondary flows without solving 6 RSM equations.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.turbulence.common import (
    WallDistanceSource,
    _smooth_max,
    _smooth_pos,
)
from awkt.weak_forms.turbulence.sst import KOmegaSSTForm


# Wallin & Johansson (2000) standard 3D EARSM constants (c_1 = 1.8, c_2 = 5/9)
_BETA_STAR = 0.09
_C1_PRIME = 1.8  # (9/4) * (c_1 - 1) with c_1 = 1.8
_C_TAU = 6.0     # Kolmogorov near-wall time-scale constant


def _earsm_wallin_johansson(
    k_val: NDArray[np.float64],
    w_phys: NDArray[np.float64],
    grad_v: NDArray[np.float64],
    rho: NDArray[np.float64],
    mu_mol: NDArray[np.float64],
    frame_omega: Optional[NDArray[np.float64]] = None,
    c_tau: float = _C_TAU,
) -> Tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate 3D/2D Wallin & Johansson (2000) EARSM closure at quadrature/nodal points.

    Args:
        k_val: Turbulent kinetic energy ``(E, Q)``.
        w_phys: Physical specific dissipation rate ``omega > 0`` of shape ``(E, Q)``.
        grad_v: Velocity gradient ``dv_i / dx_j`` of shape ``(E, Q, d, d)`` for ``d in {2, 3}``.
        rho: Fluid density ``(E, Q)``.
        mu_mol: Molecular dynamic viscosity ``(E, Q)``.
        frame_omega: Optional rotating-frame angular velocity vector ``(3,)`` or ``(wz,)``.
        c_tau: Near-wall Kolmogorov time-scale limiter constant (default ``6.0``).

    Returns:
        Tuple ``(mu_t_eff, a_ex, p_k, k_pos, w_pos, c_mu_eff)`` where:
        - ``mu_t_eff``: Effective eddy viscosity ``rho * k * tau * C_mu_eff``, shape ``(E, Q)``.
        - ``a_ex``: Nonlinear extra-anisotropy tensor ``a^(ex)_ij`` in physical space ``(E, Q, d, d)``
          (symmetric, trace-free in 3D; satisfies ``a_ij = -2 C_mu_eff S*_ij + a^(ex)_ij``).
        - ``p_k``: Exact EARSM turbulence production ``-rho * k * a_ij * S_ij``, shape ``(E, Q)``.
        - ``k_pos``: Smooth positive ``k``, shape ``(E, Q)``.
        - ``w_pos``: Smooth positive ``omega``, shape ``(E, Q)``.
        - ``c_mu_eff``: Effective dimensionless eddy-viscosity coefficient, shape ``(E, Q)``.
    """
    d = grad_v.shape[-1]
    E, Q = k_val.shape

    k_pos = _smooth_pos(k_val, eps=1e-12)
    w_pos = _smooth_max(w_phys, 1e-3, eps=1e-4)
    nu = mu_mol / np.maximum(rho, 1e-30)

    # Realizable turbulent time scale with Kolmogorov near-wall limiter
    tau_turb = 1.0 / (_BETA_STAR * w_pos)
    tau_kolm = c_tau * np.sqrt(nu / np.maximum(_BETA_STAR * k_pos * w_pos, 1e-30))
    tau = _smooth_max(tau_turb, tau_kolm, eps=1e-8)

    # Strain-rate S and vorticity Omega tensors (embed 2D cleanly into 3x3)
    S_d = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
    Om_d = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))

    if d == 3:
        S3 = S_d
        Om3 = Om_d
    else:
        S3 = np.zeros((E, Q, 3, 3), dtype=np.float64)
        Om3 = np.zeros((E, Q, 3, 3), dtype=np.float64)
        S3[:, :, :d, :d] = S_d
        Om3[:, :, :d, :d] = Om_d

    if frame_omega is not None:
        rot3 = np.zeros((3, 3), dtype=np.float64)
        if len(frame_omega) == 1:
            wz = float(frame_omega[0])
            rot3[0, 1], rot3[1, 0] = -wz, wz
        else:
            wx, wy, wz = float(frame_omega[0]), float(frame_omega[1]), float(frame_omega[2])
            rot3[0, 1], rot3[1, 0] = -wz, wz
            rot3[0, 2], rot3[2, 0] = wy, -wy
            rot3[1, 2], rot3[2, 1] = -wx, wx
        # Wallin-Johansson rotation-frame modification: Omega*_abs = tau * (Omega - 2.25 * eps_ijk * Omega_frame_k)
        Om3 = Om3 + 2.25 * rot3[None, None, :, :]

    # Make S3 trace-free for incompressible consistency
    tr_s = (S3[:, :, 0, 0] + S3[:, :, 1, 1] + S3[:, :, 2, 2]) / 3.0
    if d == 3:
        S3 = S3.copy()
    S3[:, :, 0, 0] -= tr_s
    S3[:, :, 1, 1] -= tr_s
    S3[:, :, 2, 2] -= tr_s

    S_star = tau[:, :, None, None] * S3
    Om_star = tau[:, :, None, None] * Om3

    # Tensor products in 3D
    Om2 = np.einsum("eqik,eqkj->eqij", Om_star, Om_star)
    S_Om = np.einsum("eqik,eqkj->eqij", S_star, Om_star)
    Om_S = np.einsum("eqik,eqkj->eqij", Om_star, S_star)
    S_Om2 = np.einsum("eqik,eqkj->eqij", S_star, Om2)
    Om2_S = np.einsum("eqik,eqkj->eqij", Om2, S_star)

    # Invariants: II_S = tr(S*^2) >= 0, II_Omega = tr(Omega*^2) <= 0, IV = tr(S* Omega*^2)
    II_S = np.einsum("eqij,eqji->eq", S_star, S_star)
    II_Om = np.einsum("eqij,eqji->eq", Om_star, Om_star)
    IV = np.einsum("eqii->eq", S_Om2)

    # Closed-form cubic solution for N (Wallin & Johansson 2000, Eq. 32-34)
    c1p = _C1_PRIME
    c1p2 = c1p * c1p
    P1 = (c1p2 / 27.0 + (9.0 / 20.0) * II_S - (2.0 / 3.0) * II_Om) * c1p
    bracket = c1p2 / 9.0 + (9.0 / 10.0) * II_S + (2.0 / 3.0) * II_Om
    P2 = P1 * P1 - bracket * bracket * bracket

    # Branch 1: P2 >= 0 (one real root)
    sqrt_p2_pos = np.sqrt(np.maximum(P2, 0.0))
    t_plus = P1 + sqrt_p2_pos
    t_minus = P1 - sqrt_p2_pos
    N_pos = c1p / 3.0 + np.cbrt(t_plus) + np.cbrt(t_minus)

    # Branch 2: P2 < 0 (three real roots -> largest positive root via trigonometric form)
    r_sq = np.maximum(P1 * P1 - np.minimum(P2, 0.0), 1e-30)
    r_half = np.sqrt(r_sq)
    cos_arg = np.clip(P1 / r_half, -1.0, 1.0)
    N_neg = c1p / 3.0 + 2.0 * np.power(r_sq, 1.0 / 6.0) * np.cos(np.arccos(cos_arg) / 3.0)

    N = np.where(P2 >= 0.0, N_pos, N_neg)
    N = np.maximum(N, 0.5 * c1p)

    # Wallin & Johansson (2000) denominator Q and coefficients beta_1, beta_3, beta_4, beta_6, beta_9
    N2 = N * N
    Q_den = (5.0 / 6.0) * (N2 - 2.0 * II_Om) * (2.0 * N2 - II_Om)
    Q_den = np.maximum(Q_den, 1e-12)

    beta_1 = -N * (2.0 * N2 - 7.0 * II_Om) / Q_den
    beta_3 = -12.0 * IV / np.maximum(N * Q_den, 1e-12)
    beta_4 = -2.0 * (N2 - 2.0 * II_Om) / Q_den
    beta_6 = -6.0 * N / Q_den
    beta_9 = 6.0 / Q_den

    # Effective eddy-viscosity coefficient: C_mu_eff = -0.5 * (beta_1 + II_Om * beta_6)
    c_mu_eff = -0.5 * (beta_1 + II_Om * beta_6)
    c_mu_eff = np.clip(c_mu_eff, 1e-4, 0.25)

    # Effective dynamic eddy viscosity (uses tau_turb = 1/(beta* omega) or realizable tau)
    mu_t_eff = rho * k_pos * tau * c_mu_eff

    # Extra-anisotropy tensor a^(ex)_ij (symmetric, trace-free in 3D)
    eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]
    T3 = Om2 - (1.0 / 3.0) * II_Om[:, :, None, None] * eye3
    T4 = S_Om - Om_S
    T6 = S_Om2 + Om2_S - (2.0 / 3.0) * IV[:, :, None, None] * eye3 - II_Om[:, :, None, None] * S_star
    T9 = np.einsum("eqik,eqkj->eqij", Om_S, Om2) - np.einsum("eqik,eqkj->eqij", Om2, S_Om)

    a_ex_3 = (
        beta_3[:, :, None, None] * T3
        + beta_4[:, :, None, None] * T4
        + beta_6[:, :, None, None] * T6
        + beta_9[:, :, None, None] * T9
    )
    # Enforce exact symmetry numerically
    a_ex_3 = 0.5 * (a_ex_3 + np.swapaxes(a_ex_3, -1, -2))

    # Full anisotropy tensor a_ij = -2 C_mu_eff S*_ij + a^(ex)_ij
    # Exact production P_k = -rho * k * (a_ij * S_ij) = 2 * mu_t_eff * (S:S) - rho * k * (a_ex : S)
    s_double_s = np.einsum("eqij,eqij->eq", S3, S3)
    aex_double_s = np.einsum("eqij,eqij->eq", a_ex_3, S3)
    p_k = 2.0 * mu_t_eff * s_double_s - rho * k_pos * aex_double_s
    p_k = np.maximum(p_k, 0.0)

    a_ex = a_ex_3 if d == 3 else a_ex_3[:, :, :d, :d]
    return mu_t_eff, a_ex, p_k, k_pos, w_pos, c_mu_eff


class WJBSLEARSMForm(KOmegaSSTForm):
    """Wallin-Johansson (2000) Baseline Explicit Algebraic Reynolds Stress Model (WJ-BSL-EARSM).

    Combines Menter's Baseline (BSL) ``k-omega`` transport equations (``F1`` inner/outer
    blending, ``sigma_k1 = 0.5``, no Bradshaw shear-stress limiter) with the closed-form
    3D/2D Wallin & Johansson (2000) algebraic Reynolds stress closure and exact EARSM
    turbulence production ``P_k = -rho * k * (a_ij * S_ij)``.

    Pairs additively on the same ``DOFManager`` with
    ``RANSNavierStokesForm(turb_model='wj_bsl_earsm', ...)``.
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
        name: str = "wj_bsl_earsm",
        log_omega: bool = False,
        frame_omega: Optional[Sequence[float]] = None,
        c_tau: float = _C_TAU,
    ) -> None:
        """Initialize WJ-BSL-EARSM ``(k, omega)`` turbulence transport weak form."""
        super().__init__(
            vel_field=vel_field,
            k_field=k_field,
            omega_field=omega_field,
            wall_distance=wall_distance,
            domains=domains,
            rho=rho,
            mu=mu,
            k_reg=k_reg,
            omega_min=omega_min,
            supg=supg,
            supg_scale=supg_scale,
            quadrature_order=quadrature_order,
            name=name,
            log_omega=log_omega,
            curvature_correction=False,
            frame_omega=frame_omega,
        )
        self.c_tau = float(c_tau)
        self._use_earsm = True
