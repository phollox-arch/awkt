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

"""Algebraic Large-Eddy Simulation (LES) weak forms: Smagorinsky, WALE, and Vreman."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm

class LESNavierStokesForm(IncompressibleNavierStokesForm):
    """Incompressible Navier-Stokes with algebraic subgrid-scale LES eddy viscosity.

    Supports three standard subgrid models:
        - ``"smagorinsky"``: ``mu_t = rho * (C_s * Delta)^2 * |S|`` with exact analytical
          ``dmu_t / d(grad v)`` Newton tangent.
        - ``"wale"`` (Nicoud & Ducros 1999): traceless velocity-gradient squared operator
          recovering near-wall ``y^3`` scaling automatically.
        - ``"vreman"`` (Vreman 2004): invariant-based eddy viscosity that vanishes cleanly
          in zero-vorticity and pure laminar planar shear flows.

    Note:
        WALE and Vreman intentionally use a Picard-frozen ``mu_t`` in the momentum
        Jacobian (omitting ``dmu_t / d(grad v)``), which is standard practice for
        transient LES because their asymmetric velocity-gradient derivatives can
        make the tangent indefinite and hurt iterative linear solvers while leaving
        the residual exact.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        model: str = "smagorinsky",
        cs: float = 0.17,
        cw: float = 0.325,
        cv: float = 0.07,
        mu: Optional[float] = None,
        gdot_reg: float = 1e-8,
        name: str = "les_navier_stokes",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        variable_viscosity_stabilization: bool = True,
    ) -> None:
        """Initialize LES incompressible Navier-Stokes weak form."""
        model_norm = model.lower()
        if model_norm not in ("smagorinsky", "wale", "vreman"):
            raise ValueError(f"Unknown LES model {model!r}; expected 'smagorinsky', 'wale', or 'vreman'.")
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
        self.model = model_norm
        self.cs = float(cs)
        self.cw = float(cw)
        self.cv = float(cv)
        self.gdot_reg = float(gdot_reg)

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Return ``(mu_mol + mu_t, dmu_dgdot / gdot, eps)`` for the chosen LES model."""
        d = ctx.spatial_dim
        mu_mol = self._eval_mu(ctx)
        rho = ctx.material.evaluate(
            "rho",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )
        vol = np.sum(ctx.jxw, axis=1)
        delta = np.power(np.maximum(vol, 1e-30), 1.0 / d)[:, None]
        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))

        if self.model == "smagorinsky":
            gdot = np.sqrt(2.0 * np.sum(eps * eps, axis=(-2, -1)) + self.gdot_reg * self.gdot_reg)
            coeff = rho * (self.cs * delta) ** 2
            mu_t = coeff * gdot
            return mu_mol + mu_t, coeff / gdot, eps

        if self.model == "wale":
            # Embed 2D velocity gradient into 3D so the 1/3 deviatoric trace does not
            # annihilate S^d for divergence-free 2D flows (where G^2 = -det(G) * I_2).
            g_sq = np.einsum("eqik,eqkj->eqij", grad_v, grad_v)
            tr_gsq = np.einsum("eqii->eq", g_sq)
            eye_d = np.eye(d, dtype=np.float64)[None, None, :, :]
            s_d = 0.5 * (g_sq + np.swapaxes(g_sq, -1, -2)) - (tr_gsq / 3.0)[..., None, None] * eye_d
            sd2 = np.sum(s_d * s_d, axis=(-2, -1))
            if d == 2:
                # Out-of-plane (z,z) deviatoric component: -tr(G^2) / 3
                sd2 = sd2 + (tr_gsq / 3.0) ** 2
            sd2 = np.maximum(sd2, 0.0)
            s2 = np.maximum(np.sum(eps * eps, axis=(-2, -1)), 0.0)
            num = np.power(sd2, 1.5)
            den = np.power(s2, 2.5) + np.power(sd2, 1.25) + 1e-24
            mu_t = rho * (self.cw * delta) ** 2 * (num / den)
            return mu_mol + mu_t, None, None

        # Vreman (2004): beta = Delta^2 * alpha^T alpha; B_beta = 0.5 * (tr(beta)^2 - tr(beta^2))
        beta = (delta * delta)[..., None, None] * np.einsum("eqki,eqkj->eqij", grad_v, grad_v)
        tr_b = np.einsum("eqii->eq", beta)
        tr_b2 = np.sum(beta * beta, axis=(-2, -1))
        b_beta = np.maximum(0.5 * (tr_b * tr_b - tr_b2), 0.0)
        alpha_sq = np.sum(grad_v * grad_v, axis=(-2, -1))
        ratio = np.where(alpha_sq > 1e-24, b_beta / np.maximum(alpha_sq, 1e-24), 0.0)
        mu_t = rho * self.cv * np.sqrt(ratio)
        return mu_mol + mu_t, None, None


