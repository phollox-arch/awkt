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

"""Thermal radiation weak forms: surface Stefan-Boltzmann BC and P1 participating media."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.boundary import BoundaryValue, _eval_boundary_param

STEFAN_BOLTZMANN: float = 5.670374419e-8  # W / (m^2 * K^4)


class ThermalRadiationBCForm(WeakForm):
    """Grey diffuse surface Stefan-Boltzmann thermal radiation boundary condition:

        -k grad(T) . n = emissivity * sigma_SB * (T^4 - T_inf^4)

    Contributes ``+int_{Gamma} eps * sigma * (T^4 - T_inf^4) * N_a dGamma`` to
    residual and ``+int_{Gamma} 4 * eps * sigma * T^3 * N_a * N_b dGamma`` to
    the Newton tangent. Parameters ``emissivity`` and ``T_inf`` may be passed
    inline or fetched from ``MaterialDB`` (keys ``'emissivity'`` and ``'T_inf'``).
    """

    def __init__(
        self,
        temp_field: str = "T",
        domains: Sequence[TagIdentifier] = (),
        emissivity: Optional[BoundaryValue] = None,
        t_inf: Optional[BoundaryValue] = None,
        sigma: float = STEFAN_BOLTZMANN,
        name: str = "thermal_radiation_bc",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize nonlinear Stefan-Boltzmann radiative boundary weak form."""
        super().__init__(
            name=name,
            fields=(temp_field,),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(emissivity is None or t_inf is None),
        )
        self.temp_field = temp_field
        self.emissivity = emissivity
        self.t_inf = t_inf
        self.sigma = float(sigma)

    def _eval_params(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate surface ``emissivity`` and ambient temperature ``T_inf``."""
        eps = _eval_boundary_param(self.emissivity, "emissivity", ctx, n_comp=1)
        t_inf = _eval_boundary_param(self.t_inf, "T_inf", ctx, n_comp=1)
        return eps, t_inf

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute boundary radiation residual ``int eps * sigma * (T^4 - T_inf^4) N_a dGamma``."""
        T = ctx.field_values[self.temp_field]
        eps, t_inf = self._eval_params(ctx)
        flux_out = eps * self.sigma * (np.power(T, 4) - np.power(t_inf, 4))
        return np.einsum("qa,eq,eq->ea", ctx.N, flux_out, ctx.jxw)

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Newton tangent ``int 4 * eps * sigma * T^3 N_a N_b dGamma``."""
        T = ctx.field_values[self.temp_field]
        eps, _ = self._eval_params(ctx)
        h_rad = 4.0 * eps * self.sigma * np.power(T, 3)
        return np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, h_rad, ctx.jxw)


class P1RadiationForm(WeakForm):
    """Coupled P1 participating-media thermal radiation on ``(rad_field, temp_field)``.

    Models incident radiation ``G`` [W/m^2] coupled to temperature ``T`` [K]:

        -div(D_rad grad G) + kappa * (G - 4 * n^2 * sigma_SB * T^4) = 0
        (coupled energy sink in T) + kappa * (4 * n^2 * sigma_SB * T^4 - G)

    where ``D_rad = 1 / (3 * (kappa + sigma_s))``. Stack additively in ``Assembler``
    alongside ``DiffusionForm`` or ``ConvectionDiffusionForm`` on ``temp_field``.

    Material properties queried from ``MaterialDB`` (with constructor defaults):
        - ``kappa``: absorption coefficient [1/m]
        - ``sigma_s`` (default 0.0): scattering coefficient [1/m]
        - ``refractive_index`` or ``n_ref`` (default 1.0): medium refractive index ``n``
    """

    def __init__(
        self,
        rad_field: str = "G",
        temp_field: str = "T",
        domains: Sequence[TagIdentifier] = (),
        kappa: Optional[float] = None,
        sigma_s: float = 0.0,
        refractive_index: float = 1.0,
        sigma: float = STEFAN_BOLTZMANN,
        couple_temperature: bool = True,
        name: str = "p1_radiation",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize P1 participating-media radiative transfer weak form."""
        super().__init__(
            name=name,
            fields=(rad_field, temp_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(kappa is None),
        )
        self.rad_field = rad_field
        self.temp_field = temp_field
        self.kappa = float(kappa) if kappa is not None else None
        self.sigma_s = float(sigma_s)
        self.refractive_index = float(refractive_index)
        self.sigma = float(sigma)
        self.couple_temperature = bool(couple_temperature)

    def _eval_optical_props(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(kappa, D_rad, four_n2_sigma)`` at quadrature points."""
        if self.kappa is not None:
            kap = np.full((ctx.n_elem, ctx.n_qp), self.kappa, dtype=np.float64)
        else:
            kap = ctx.material.evaluate(
                "kappa", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
        sig_s = ctx.material.evaluate(
            "sigma_s",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=self.sigma_s,
        )
        if ctx.material.has("refractive_index"):
            n_ref = ctx.material.evaluate(
                "refractive_index",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
        else:
            n_ref = ctx.material.evaluate(
                "n_ref",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
                default=self.refractive_index,
            )
        d_rad = 1.0 / (3.0 * np.maximum(kap + sig_s, 1e-12))
        coeff_eb = 4.0 * (n_ref * n_ref) * self.sigma
        return kap, d_rad, coeff_eb

    def _assemble_system(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble coupled P1 radiation and radiative energy source blocks."""
        if ctx.grad_N is None:
            raise ValueError("P1RadiationForm requires volume gradients grad_N.")

        E, N = ctx.n_elem, ctx.n_nodes
        G = ctx.field_values[self.rad_field]
        grad_G = ctx.field_gradients[self.rad_field]
        T = ctx.field_values[self.temp_field]

        kap, d_rad, coeff_eb = self._eval_optical_props(ctx)
        eb4 = coeff_eb * np.power(T, 4)
        deb4_dT = 4.0 * coeff_eb * np.power(T, 3)

        R_G = np.einsum("eq,eqad,eqd,eq->ea", d_rad, ctx.grad_N, grad_G, ctx.jxw)
        R_G += np.einsum("qa,eq,eq,eq->ea", ctx.N, kap, G - eb4, ctx.jxw)

        R_T = (
            np.einsum("qa,eq,eq,eq->ea", ctx.N, kap, eb4 - G, ctx.jxw)
            if self.couple_temperature
            else np.zeros((E, N), dtype=np.float64)
        )

        Re = np.empty((E, 2 * N), dtype=np.float64)
        Re[:, :N] = R_G
        Re[:, N:] = R_T

        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, 2 * N, 2 * N), dtype=np.float64)
        Ke[:, :N, :N] = np.einsum("eq,eqad,eqbd,eq->eab", d_rad, ctx.grad_N, ctx.grad_N, ctx.jxw)
        K_kap = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, kap, ctx.jxw)
        K_rad_T = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, kap * deb4_dT, ctx.jxw)
        Ke[:, :N, :N] += K_kap
        Ke[:, :N, N:] -= K_rad_T
        if self.couple_temperature:
            Ke[:, N:, :N] -= K_kap
            Ke[:, N:, N:] += K_rad_T
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` simultaneously for coupled P1 radiation."""
        Ke, Re = self._assemble_system(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute residual for coupled P1 radiation."""
        _, Re = self._assemble_system(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute Newton tangent matrix for coupled P1 radiation."""
        Ke, _ = self._assemble_system(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


class MarshakRadiationBCForm(WeakForm):
    """Marshak wall boundary condition for P1 incident radiation ``G`` coupled to ``T``:

        -D_rad grad(G) . n = (eps / (2 * (2 - eps))) * (G - 4 * n^2 * sigma_SB * T^4)

    Optionally adds the corresponding radiative heat exchange to ``temp_field`` when
    ``couple_wall_temperature=True``.
    """

    def __init__(
        self,
        rad_field: str = "G",
        temp_field: str = "T",
        domains: Sequence[TagIdentifier] = (),
        emissivity: Optional[BoundaryValue] = None,
        refractive_index: Optional[float] = None,
        sigma: float = STEFAN_BOLTZMANN,
        couple_wall_temperature: bool = False,
        name: str = "marshak_radiation_bc",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize Marshak radiative boundary condition on ``(rad_field, temp_field)``."""
        super().__init__(
            name=name,
            fields=(rad_field, temp_field),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(emissivity is None),
        )
        self.rad_field = rad_field
        self.temp_field = temp_field
        self.emissivity = emissivity
        self.refractive_index = float(refractive_index) if refractive_index is not None else None
        self.sigma = float(sigma)
        self.couple_wall_temperature = bool(couple_wall_temperature)

    def _eval_refractive_index(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate refractive index from inline value or MaterialDB (``refractive_index``/``n_ref``)."""
        if self.refractive_index is not None:
            return np.full((ctx.n_elem, ctx.n_qp), self.refractive_index, dtype=np.float64)
        if ctx.material.has("refractive_index"):
            return ctx.material.evaluate(
                "refractive_index",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
        return ctx.material.evaluate(
            "n_ref",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=1.0,
        )

    def _eval_marshak_coeff(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate Marshak exchange factor ``eps / (2 * (2 - eps))``."""
        eps = _eval_boundary_param(self.emissivity, "emissivity", ctx, n_comp=1)
        eps = np.clip(eps, 0.0, 2.0 - 1e-8)
        return eps / (2.0 * (2.0 - eps))

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute Marshak wall boundary residual for ``(G, T)``."""
        E, N = ctx.n_elem, ctx.n_nodes
        G = ctx.field_values[self.rad_field]
        T = ctx.field_values[self.temp_field]
        alpha_w = self._eval_marshak_coeff(ctx)
        n_ref = self._eval_refractive_index(ctx)
        eb4 = 4.0 * (n_ref * n_ref) * self.sigma * np.power(T, 4)

        Re = np.zeros((E, 2 * N), dtype=np.float64)
        Re[:, :N] = np.einsum("qa,eq,eq,eq->ea", ctx.N, alpha_w, G - eb4, ctx.jxw)
        if self.couple_wall_temperature:
            Re[:, N:] = np.einsum("qa,eq,eq,eq->ea", ctx.N, alpha_w, eb4 - G, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Newton tangent for Marshak boundary condition."""
        E, N = ctx.n_elem, ctx.n_nodes
        T = ctx.field_values[self.temp_field]
        alpha_w = self._eval_marshak_coeff(ctx)
        n_ref = self._eval_refractive_index(ctx)
        deb4_dT = 16.0 * (n_ref * n_ref) * self.sigma * np.power(T, 3)

        Ke = np.zeros((E, 2 * N, 2 * N), dtype=np.float64)
        K_alpha = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, alpha_w, ctx.jxw)
        K_gt = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, alpha_w * deb4_dT, ctx.jxw)
        Ke[:, :N, :N] = K_alpha
        Ke[:, :N, N:] = -K_gt
        if self.couple_wall_temperature:
            Ke[:, N:, :N] = -K_alpha
            Ke[:, N:, N:] = K_gt
        return Ke
