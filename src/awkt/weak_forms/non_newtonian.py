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

"""Generalized Newtonian (non-Newtonian) incompressible Navier-Stokes weak form."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm


class NonNewtonianNavierStokesForm(IncompressibleNavierStokesForm):
    """Laminar generalized-Newtonian Navier-Stokes weak form with shear-dependent viscosity.

    Supports:
        - ``"power_law"``: ``mu = clip(K * gdot^(n - 1), mu_min, mu_max)``
        - ``"carreau"`` (Carreau-Yasuda):
          ``mu = mu_inf + (mu_0 - mu_inf) * (1 + (lam * gdot)^a)^((n - 1) / a)``
        - ``"bingham"`` (smooth Papanastasiou yield-stress model):
          ``mu = mu_p + (tau_y / gdot) * (1 - exp(-m * gdot))``
        - Custom ``viscosity_model(gdot, ctx) -> (mu, dmu_dgdot)``

    Here ``gdot = sqrt(2 * eps : eps + gdot_reg^2)`` with ``eps = sym(grad v)``.
    Exact strain-rate derivatives are propagated into ``K_vv`` and SUPG/PSPG tangents.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        model: str = "power_law",
        consistency: float = 1.0,
        power_index: float = 0.6,
        mu_0: float = 1.0,
        mu_inf: float = 0.01,
        relaxation_time: float = 1.0,
        yasuda_a: float = 2.0,
        yield_stress: float = 1.0,
        plastic_viscosity: float = 0.05,
        papanastasiou_m: float = 50.0,
        mu_min: float = 1e-6,
        mu_max: float = 1e6,
        gdot_reg: float = 1e-6,
        viscosity_model: Optional[
            Callable[[NDArray[np.float64], ElementEvalContext], Tuple[NDArray[np.float64], NDArray[np.float64]]]
        ] = None,
        name: str = "non_newtonian_navier_stokes",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        variable_viscosity_stabilization: bool = True,
    ) -> None:
        """Initialize generalized-Newtonian Navier-Stokes weak form."""
        model_norm = model.lower()
        if viscosity_model is None and model_norm not in ("power_law", "carreau", "bingham"):
            raise ValueError(
                f"Unknown non-Newtonian model '{model}'. Expected 'power_law', 'carreau', or 'bingham'."
            )
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            mu=None,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.requires_material = False
        self.model = model_norm
        self.consistency = float(consistency)
        self.power_index = float(power_index)
        self.mu_0 = float(mu_0)
        self.mu_inf = float(mu_inf)
        self.relaxation_time = float(relaxation_time)
        self.yasuda_a = float(yasuda_a)
        self.yield_stress = float(yield_stress)
        self.plastic_viscosity = float(plastic_viscosity)
        self.papanastasiou_m = float(papanastasiou_m)
        self.mu_min = float(mu_min)
        self.mu_max = float(mu_max)
        self.gdot_reg = float(gdot_reg)
        self.viscosity_model = viscosity_model

    def _eval_mu_and_tangent(
        self, ctx: ElementEvalContext, grad_v: NDArray[np.float64]
    ) -> Tuple[Optional[NDArray[np.float64]], Optional[NDArray[np.float64]], Optional[NDArray[np.float64]]]:
        """Compute ``(mu, dmu_dgdot / gdot, eps)`` from local shear rate."""
        eps = 0.5 * (grad_v + np.swapaxes(grad_v, -1, -2))
        gdot_sq = 2.0 * np.sum(eps * eps, axis=(-2, -1)) + self.gdot_reg * self.gdot_reg
        gdot = np.sqrt(gdot_sq)

        if self.viscosity_model is not None:
            mu, dmu_dgdot = self.viscosity_model(gdot, ctx)
            return mu, dmu_dgdot / gdot, eps

        if self.model == "power_law":
            K = ctx.material.evaluate(
                "K", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
                default=self.consistency,
            )
            n = ctx.material.evaluate(
                "n", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
                default=self.power_index,
            )
            raw_mu = K * np.power(gdot, n - 1.0)
            mu = np.clip(raw_mu, self.mu_min, self.mu_max)
            active = (raw_mu > self.mu_min) & (raw_mu < self.mu_max)
            dmu_dgdot = np.where(active, K * (n - 1.0) * np.power(gdot, n - 2.0), 0.0)
            return mu, dmu_dgdot / gdot, eps

        if self.model == "carreau":
            mu0 = ctx.material.evaluate(
                "mu_0", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
                default=self.mu_0,
            )
            mu_inf = ctx.material.evaluate(
                "mu_inf", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
                default=self.mu_inf,
            )
            lam = self.relaxation_time
            a = self.yasuda_a
            n = self.power_index
            z = lam * gdot
            base = 1.0 + np.power(z, a)
            exp = (n - 1.0) / a
            mu = mu_inf + (mu0 - mu_inf) * np.power(base, exp)
            dmu_dgdot = (mu0 - mu_inf) * (n - 1.0) * lam * np.power(z, a - 1.0) * np.power(base, exp - 1.0)
            return mu, dmu_dgdot / gdot, eps

        # Smooth Papanastasiou-regularized Bingham model
        tau_y = ctx.material.evaluate(
            "tau_y", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
            default=self.yield_stress,
        )
        mu_p = ctx.material.evaluate(
            "mu_p", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time,
            default=self.plastic_viscosity,
        )
        m = self.papanastasiou_m
        z = m * gdot
        small = z < 1e-4
        z_safe = np.where(small, 1.0, z)
        exp_mz = np.exp(-np.minimum(z_safe, 80.0))
        phi = np.where(small, m * (1.0 - 0.5 * z + z * z / 6.0), (1.0 - exp_mz) / gdot)
        dphi_dgdot = np.where(
            small,
            m * m * (-0.5 + z / 3.0 - z * z / 8.0),
            (m * gdot * exp_mz - (1.0 - exp_mz)) / gdot_sq,
        )
        mu = mu_p + tau_y * phi
        dmu_dgdot = tau_y * dphi_dgdot
        return mu, dmu_dgdot / gdot, eps
