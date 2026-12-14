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

"""Steady incompressible Navier-Stokes weak form with SUPG/PSPG/LSIC stabilization."""

from __future__ import annotations

from typing import Optional, Sequence
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext
from awkt.weak_forms.euler import IncompressibleEulerForm


class IncompressibleNavierStokesForm(IncompressibleEulerForm):
    """Monolithic steady incompressible Navier-Stokes weak form on ``(vel_field, pres_field)``.

    Solves the steady viscous incompressible momentum and continuity equations:

        rho * (v . grad) v + grad(p) - div(2 * mu * eps(v)) = f
        div(v) = 0

    using symmetric strain-rate viscous stress ``2 * mu * eps(v) : eps(w)``,
    equal-order SUPG/PSPG/LSIC stabilization incorporating the viscous diffusion
    scale ``4 * (mu / rho) / h_e^2``, and exact analytical Newton tangents.

    Material properties queried from ``MaterialDB``:
        - ``rho`` (optional, default 1.0): fluid mass density.
        - ``mu`` (required unless passed inline): dynamic viscosity.
        - ``body_force`` or ``f`` (optional, default 0): volumetric force vector ``(d,)``.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        name: str = "incompressible_navier_stokes",
        mu: Optional[float] = None,
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-12,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        variable_viscosity_stabilization: bool = False,
    ) -> None:
        """Initialize steady incompressible Navier-Stokes weak form."""
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.mu = float(mu) if mu is not None else None
        self.requires_material = self.mu is None

    def _eval_mu(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate dynamic viscosity ``mu`` from inline override or ``MaterialDB``."""
        if self.mu is not None:
            return np.full((ctx.n_elem, ctx.n_qp), self.mu, dtype=np.float64)
        return ctx.material.evaluate(
            "mu",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
        )
