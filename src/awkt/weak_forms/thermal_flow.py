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

"""Enthalpy transport and low-Mach variable-density boiling flow weak forms."""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.euler import IncompressibleEulerForm, _project_element_scalar_gradient

ThermalEvalMode = Literal["verbose", "optimized"]


def _validate_eval_mode(mode: str) -> ThermalEvalMode:
    """Validate thermal evaluation mode (``'verbose'`` or ``'optimized'``)."""
    if mode not in ("verbose", "optimized"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'verbose' or 'optimized'.")
    return mode  # type: ignore[return-value]


def _eval_enthalpy_diffusivity(
    ctx: ElementEvalContext,
    enthalpy_field: str,
    min_diffusivity: float,
    compute_derivative: bool = True,
    mode: ThermalEvalMode = "optimized",
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return effective enthalpy diffusivity ``alpha_h = k * (dT/dh)`` and ``d(alpha_h)/dh``."""
    h_base = ctx.field_values[enthalpy_field]

    if mode == "verbose":
        _ = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )

    def _alpha_at(h_vals: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute ``max(k * max(dT/dh, 0), min_diffusivity)`` at shifted enthalpy ``h_vals``."""
        f_loc = dict(ctx.field_values)
        f_loc[enthalpy_field] = h_vals
        k_loc = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_loc, coords=ctx.coords, time=ctx.time, default=0.0
        )
        if ctx.material.has("T"):
            if mode == "verbose":
                dT_dh = ctx.material.evaluate_derivative(
                    "T",
                    wrt_field=enthalpy_field,
                    n_elem=ctx.n_elem,
                    n_qp=ctx.n_qp,
                    fields=f_loc,
                    coords=ctx.coords,
                    time=ctx.time,
                    eps=1e-4,
                )
            else:
                dh = np.maximum(1e-4 * np.abs(h_vals), 1e-2)
                f_fwd = dict(f_loc)
                f_fwd[enthalpy_field] = h_vals + dh
                t0 = ctx.material.evaluate(
                    "T", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_loc, coords=ctx.coords, time=ctx.time
                )
                t1 = ctx.material.evaluate(
                    "T", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_fwd, coords=ctx.coords, time=ctx.time
                )
                dT_dh = (t1 - t0) / dh
            inv_cp = np.maximum(dT_dh, 0.0)
        else:
            cp_loc = ctx.material.evaluate(
                "cp",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=f_loc,
                coords=ctx.coords,
                time=ctx.time,
                default=1.0,
            )
            inv_cp = 1.0 / np.maximum(cp_loc, 1e-12)
        return np.maximum(k_loc * inv_cp, min_diffusivity)

    alpha_h = _alpha_at(h_base)
    needs_deriv = ctx.material.has("T") or ctx.material.is_field_dependent("k") or ctx.material.is_field_dependent("cp")
    if mode == "verbose":
        if needs_deriv:
            step = np.maximum(1e-4 * np.abs(h_base), 1e-2)
            d_alpha_dh = (_alpha_at(h_base + step) - _alpha_at(h_base - step)) / (2.0 * step)
        else:
            d_alpha_dh = np.zeros_like(alpha_h)
    else:
        if compute_derivative and needs_deriv:
            step = np.maximum(1e-4 * np.abs(h_base), 1e-2)
            d_alpha_dh = (_alpha_at(h_base + step) - alpha_h) / step
        else:
            d_alpha_dh = np.zeros_like(alpha_h)
    return alpha_h, d_alpha_dh


def _eval_mass_flux(
    ctx: ElementEvalContext,
    use_rho_times_v: bool = True,
) -> NDArray[np.float64]:
    """Evaluate prescribed mass flux ``G`` from ``mass_flux``/``G`` or ``rho * v``."""
    for key in ("mass_flux", "G"):
        if ctx.material.has(key):
            raw = ctx.material.properties[key]
            if not callable(raw):
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (ctx.spatial_dim,):
                    return np.broadcast_to(arr[None, None, :], (ctx.n_elem, ctx.n_qp, ctx.spatial_dim)).copy()
            return ctx.material.evaluate(
                key, n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )

    for key in ("v", "velocity"):
        if ctx.material.has(key):
            raw = ctx.material.properties[key]
            if not callable(raw):
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (ctx.spatial_dim,):
                    vel = np.broadcast_to(arr[None, None, :], (ctx.n_elem, ctx.n_qp, ctx.spatial_dim)).copy()
                else:
                    vel = ctx.material.evaluate(
                        key, n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
                    )
            else:
                vel = ctx.material.evaluate(
                    key, n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
                )
            if use_rho_times_v:
                if ctx.material.is_field_dependent("rho"):
                    raise ValueError(
                        "EnthalpyTransportForm with field-dependent density rho(h) cannot conserve mass "
                        "using a fixed velocity 'v'; prescribe constant 'mass_flux' (or 'G') instead."
                    )
                rho = ctx.material.evaluate(
                    "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
                )
                return rho[..., None] * vel
            return vel
    return np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)


class EnthalpyTransportForm(WeakForm):
    """Steady enthalpy energy transport weak form with SUPG stabilization.

    Solves for specific enthalpy ``h`` under a prescribed mass flux ``G = rho * v``:

        G . grad(h) - div(alpha_h(h) * grad(h)) = Q

    where ``alpha_h = k * max(dT/dh, 0)`` (using ``T(h, p)`` when defined on the
    material, such as a two-phase CoolProp material, or ``k / cp`` otherwise),
    ensuring thermal conduction vanishes inside the constant-temperature boiling dome.

    Material properties queried from ``MaterialDB``:
        - ``mass_flux`` or ``G`` (or ``v`` / ``velocity`` scaled by ``rho``): advection vector ``(d,)``.
        - ``k`` (optional, default 0): thermal conductivity.
        - ``T`` (optional): temperature ``T(h, p)`` callable for phase-change conduction.
        - ``cp`` (optional, default 1.0): used if ``T`` is absent.
        - ``Q`` (optional, default 0.0): volumetric heat source [W/m^3].
    """

    def __init__(
        self,
        enthalpy_field: str = "h",
        domains: Sequence[TagIdentifier] = (),
        name: str = "enthalpy_transport",
        supg: bool = True,
        supg_scale: float = 1.0,
        min_diffusivity: float = 1e-8,
        quadrature_order: Optional[int] = None,
        mode: ThermalEvalMode = "optimized",
    ) -> None:
        """Initialize steady enthalpy transport weak form."""
        super().__init__(
            name=name,
            fields=(enthalpy_field,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.enthalpy_field = enthalpy_field
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)
        self.min_diffusivity = float(min_diffusivity)
        self.mode: ThermalEvalMode = _validate_eval_mode(mode)
        self.supports_transient = False

    def _assemble_blocks(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble enthalpy residual and Newton tangent matrix."""
        if ctx.grad_N is None:
            raise ValueError("EnthalpyTransportForm requires volume gradients grad_N.")

        grad_h = ctx.field_gradients[self.enthalpy_field]  # (E, Q, d)
        G = _eval_mass_flux(ctx)  # (E, Q, d)
        alpha_h, d_alpha_dh = _eval_enthalpy_diffusivity(
            ctx,
            self.enthalpy_field,
            self.min_diffusivity,
            compute_derivative=compute_jacobian,
            mode=self.mode,
        )
        Q_src = ctx.material.evaluate(
            "Q", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )

        adv = np.einsum("eqd,eqd->eq", G, grad_h)
        r_strong = adv - Q_src

        Re = np.einsum("qa,eq,eq->ea", ctx.N, r_strong, ctx.jxw)
        Re += np.einsum("eq,eqad,eqd,eq->ea", alpha_h, ctx.grad_N, grad_h, ctx.jxw)

        Ke = None
        if compute_jacobian:
            G_dot_gN = np.einsum("eqd,eqbd->eqb", G, ctx.grad_N)
            Ke = np.einsum("qa,eqb,eq->eab", ctx.N, G_dot_gN, ctx.jxw)
            Ke += np.einsum("eq,eqad,eqbd,eq->eab", alpha_h, ctx.grad_N, ctx.grad_N, ctx.jxw)
            if np.any(d_alpha_dh != 0.0):
                Ke += np.einsum("eq,eqad,eqd,qb,eq->eab", d_alpha_dh, ctx.grad_N, grad_h, ctx.N, ctx.jxw)

        if self.supg:
            vol = np.sum(ctx.jxw, axis=1)
            p_ord = float(max(ctx.polynomial_order, 1))
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None] / p_ord
            G_sq = np.sum(G * G, axis=-1)
            denom = np.sqrt((2.0 / h_e) ** 2 * G_sq + (4.0 * alpha_h / (h_e * h_e)) ** 2 + 1e-24)
            tau = self.supg_scale / denom  # (E, Q)
            G_dot_gNa = np.einsum("eqd,eqad->eqa", G, ctx.grad_N)
            Re += np.einsum("eq,eqa,eq,eq->ea", tau, G_dot_gNa, r_strong, ctx.jxw)
            if compute_jacobian:
                assert Ke is not None
                Ke += np.einsum("eq,eqa,eqb,eq->eab", tau, G_dot_gNa, G_dot_gNa, ctx.jxw)

        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for steady enthalpy transport."""
        Ke, Re = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return element residual for steady enthalpy transport."""
        _, Re = self._assemble_blocks(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Newton tangent matrix for steady enthalpy transport."""
        Ke, _ = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


class LowMachBoilingFlowForm(WeakForm):
    """Fully coupled steady low-Mach variable-density flow + enthalpy boiling weak form.

    Couples velocity ``v``, pressure ``p``, and specific enthalpy ``h`` monolithically:

        rho(h, p) * (v . grad) v + grad(p) - div(2 * mu(h, p) * eps(v)) = f
        div(rho(h, p) * v) = 0
        rho(h, p) * (v . grad(h)) - div(alpha_h(h, p) * grad(h)) = Q

    with SUPG/PSPG/LSIC momentum-continuity stabilization and SUPG energy stabilization,
    capturing thermal/boiling density expansion and flow acceleration.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        enthalpy_field: str = "h",
        domains: Sequence[TagIdentifier] = (),
        name: str = "low_mach_boiling",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        energy_supg_scale: float = 1.0,
        min_diffusivity: float = 1e-8,
        v_ref: float = 1e-6,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
        mode: ThermalEvalMode = "optimized",
        variable_viscosity_stabilization: bool = True,
    ) -> None:
        """Initialize coupled low-Mach variable-density Navier-Stokes + enthalpy weak form."""
        super().__init__(
            name=name,
            fields=(vel_field, pres_field, enthalpy_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.vel_field = vel_field
        self.pres_field = pres_field
        self.enthalpy_field = enthalpy_field
        self.stabilization = bool(stabilization)
        self.supg_scale = float(supg_scale)
        self.pspg_scale = float(pspg_scale)
        self.lsic_scale = float(lsic_scale)
        self.energy_supg_scale = float(energy_supg_scale)
        self.min_diffusivity = float(min_diffusivity)
        self.v_ref = float(v_ref)
        self.pressure_penalty = float(pressure_penalty)
        self.mode: ThermalEvalMode = _validate_eval_mode(mode)
        self.variable_viscosity_stabilization = bool(variable_viscosity_stabilization)
        self.supports_transient = False
        self._flow_helper = IncompressibleEulerForm(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
        )

    def _eval_thermo_props(
        self, ctx: ElementEvalContext, compute_jacobian: bool = True
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Evaluate ``(rho, drho_dh, d2rho_dh2, mu, dmu_dh, alpha_h, d_alpha_dh, bf)``."""
        h_vals = ctx.field_values[self.enthalpy_field]
        rho = ctx.material.evaluate(
            "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        mu = ctx.material.evaluate(
            "mu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )

        step = np.maximum(1e-4 * np.abs(h_vals), 1e-2)
        if ctx.material.is_field_dependent("rho"):
            f_p = dict(ctx.field_values)
            f_p[self.enthalpy_field] = h_vals + step
            rho_p = ctx.material.evaluate(
                "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_p, coords=ctx.coords, time=ctx.time
            )
            if self.mode == "verbose" or compute_jacobian:
                f_m = dict(ctx.field_values)
                f_m[self.enthalpy_field] = h_vals - step
                rho_m = ctx.material.evaluate(
                    "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_m, coords=ctx.coords, time=ctx.time
                )
                drho_dh = (rho_p - rho_m) / (2.0 * step)
                d2rho_dh2 = (rho_p - 2.0 * rho + rho_m) / (step * step)
            else:
                drho_dh = (rho_p - rho) / step
                d2rho_dh2 = np.zeros_like(rho)
        else:
            drho_dh = np.zeros_like(rho)
            d2rho_dh2 = np.zeros_like(rho)

        if ctx.material.is_field_dependent("mu") and (self.mode == "verbose" or compute_jacobian):
            if self.mode == "verbose":
                dmu_dh = ctx.material.evaluate_derivative(
                    "mu",
                    wrt_field=self.enthalpy_field,
                    n_elem=ctx.n_elem,
                    n_qp=ctx.n_qp,
                    fields=ctx.field_values,
                    coords=ctx.coords,
                    time=ctx.time,
                    eps=1e-4,
                )
            else:
                f_p = dict(ctx.field_values)
                f_p[self.enthalpy_field] = h_vals + step
                mu_p = ctx.material.evaluate(
                    "mu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=f_p, coords=ctx.coords, time=ctx.time
                )
                dmu_dh = (mu_p - mu) / step
        else:
            dmu_dh = np.zeros_like(mu)

        alpha_h, d_alpha_dh = _eval_enthalpy_diffusivity(
            ctx,
            self.enthalpy_field,
            self.min_diffusivity,
            compute_derivative=compute_jacobian,
            mode=self.mode,
        )
        return rho, drho_dh, d2rho_dh2, mu, dmu_dh, alpha_h, d_alpha_dh, self._flow_helper._eval_rho_and_force(ctx)[1]

    def _assemble_blocks(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble coupled ``(v, p, h)`` residual and Newton tangent matrix."""
        if ctx.grad_N is None:
            raise ValueError("LowMachBoilingFlowForm requires volume gradients grad_N.")

        E, _Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        n_v = N * d
        n_p = N
        n_h = N
        n_edof = n_v + n_p + n_h

        v = ctx.field_values[self.vel_field]
        grad_v = ctx.field_gradients[self.vel_field]
        p = ctx.field_values[self.pres_field]
        grad_p = ctx.field_gradients[self.pres_field]
        grad_h = ctx.field_gradients[self.enthalpy_field]

        rho, drho_dh, d2rho_dh2, mu, dmu_dh, alpha_h, d_alpha_dh, bf = self._eval_thermo_props(
            ctx, compute_jacobian=compute_jacobian
        )
        Q_src = ctx.material.evaluate(
            "Q", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )

        conv = np.einsum("eqj,eqij->eqi", v, grad_v)
        div_v = np.einsum("eqii->eq", grad_v)
        v_dot_gh = np.einsum("eqk,eqk->eq", v, grad_h)
        div_rho_v = rho * div_v + drho_dh * v_dot_gh  # div(rho * v)
        two_eps = grad_v + np.swapaxes(grad_v, -1, -2)
        r_m = rho[..., None] * conv + grad_p - bf
        lap_N: Optional[NDArray[np.float64]] = None
        lap_plus_gdv: Optional[NDArray[np.float64]] = None
        if ctx.hess_N is not None and self.vel_field in ctx.field_hessians:
            H_v = ctx.field_hessians[self.vel_field]
            lap_v = np.einsum("eqikk->eqi", H_v)
            grad_div_v = np.einsum("eqkik->eqi", H_v)
            lap_plus_gdv = lap_v + grad_div_v
            r_m = r_m - mu[..., None] * lap_plus_gdv
            lap_N = np.einsum("eqakk->eqa", ctx.hess_N)
        grad_mu: Optional[NDArray[np.float64]] = None
        mu_proj_op: Optional[NDArray[np.float64]] = None
        if self.variable_viscosity_stabilization and self.stabilization:
            grad_mu, mu_proj_op = _project_element_scalar_gradient(ctx, mu)
            r_m = r_m - np.einsum("eqij,eqj->eqi", two_eps, grad_mu)
        r_e = rho * v_dot_gh - Q_src

        # Residuals
        Re_v = np.einsum("qa,eq,eqi,eq->eai", ctx.N, rho, conv, ctx.jxw)
        Re_v -= np.einsum("qa,eqi,eq->eai", ctx.N, bf, ctx.jxw)
        Re_v -= np.einsum("eqai,eq,eq->eai", ctx.grad_N, p, ctx.jxw)
        Re_v += np.einsum("eq,eqij,eqaj,eq->eai", mu, two_eps, ctx.grad_N, ctx.jxw)

        Re_p = np.einsum("qa,eq,eq->ea", ctx.N, div_rho_v, ctx.jxw)
        if self.pressure_penalty != 0.0:
            Re_p += self.pressure_penalty * np.einsum("qa,eq,eq->ea", ctx.N, p, ctx.jxw)

        Re_h = np.einsum("qa,eq,eq->ea", ctx.N, r_e, ctx.jxw)
        Re_h += np.einsum("eq,eqad,eqd,eq->ea", alpha_h, ctx.grad_N, grad_h, ctx.jxw)

        if compute_jacobian:
            K_vv = np.zeros((E, N, d, N, d), dtype=np.float64)
            K_vp = np.zeros((E, N, d, N), dtype=np.float64)
            K_vh = np.zeros((E, N, d, N), dtype=np.float64)
            K_pv = np.zeros((E, N, N, d), dtype=np.float64)
            K_pp = np.zeros((E, N, N), dtype=np.float64)
            K_ph = np.zeros((E, N, N), dtype=np.float64)
            K_hv = np.zeros((E, N, N, d), dtype=np.float64)
            K_hh = np.zeros((E, N, N), dtype=np.float64)

            v_dot_gN = np.einsum("eqk,eqbk->eqb", v, ctx.grad_N)
            # Velocity-velocity & momentum-pressure blocks
            k_adv_diag = np.einsum("qa,eq,eqb,eq->eab", ctx.N, rho, v_dot_gN, ctx.jxw)
            for i in range(d):
                K_vv[:, :, i, :, i] += k_adv_diag
            K_vv += np.einsum("qa,eq,eqij,qb,eq->eaibj", ctx.N, rho, grad_v, ctx.N, ctx.jxw)
            k_visc_diag = np.einsum("eq,eqaj,eqbj,eq->eab", mu, ctx.grad_N, ctx.grad_N, ctx.jxw)
            for i in range(d):
                K_vv[:, :, i, :, i] += k_visc_diag
            K_vv += np.einsum("eq,eqak,eqbi,eq->eaibk", mu, ctx.grad_N, ctx.grad_N, ctx.jxw)
            K_vp -= np.einsum("eqai,qb,eq->eaib", ctx.grad_N, ctx.N, ctx.jxw)

            # Momentum sensitivity to enthalpy via drho/dh and dmu/dh
            K_vh += np.einsum("qa,eq,eqi,qb,eq->eaib", ctx.N, drho_dh, conv, ctx.N, ctx.jxw)
            K_vh += np.einsum("eq,eqij,eqaj,qb,eq->eaib", dmu_dh, two_eps, ctx.grad_N, ctx.N, ctx.jxw)

            # Continuity Jacobian (div(rho * v))
            K_pv += np.einsum("qa,eq,eqbj,eq->eabj", ctx.N, rho, ctx.grad_N, ctx.jxw)
            K_pv += np.einsum("qa,eq,eqj,qb,eq->eabj", ctx.N, drho_dh, grad_h, ctx.N, ctx.jxw)
            if self.pressure_penalty != 0.0:
                K_pp += self.pressure_penalty * np.einsum("qa,qb,eq->eab", ctx.N, ctx.N, ctx.jxw)
            K_ph += np.einsum(
                "qa,eq,qb,eq->eab",
                ctx.N,
                drho_dh * div_v + d2rho_dh2 * v_dot_gh,
                ctx.N,
                ctx.jxw,
            )
            K_ph += np.einsum("qa,eq,eqb,eq->eab", ctx.N, drho_dh, v_dot_gN, ctx.jxw)

            # Energy Jacobian
            K_hv += np.einsum("qa,eq,eqj,qb,eq->eabj", ctx.N, rho, grad_h, ctx.N, ctx.jxw)
            K_hh += np.einsum("qa,eq,eqb,eq->eab", ctx.N, rho, v_dot_gN, ctx.jxw)
            K_hh += np.einsum("qa,eq,eq,qb,eq->eab", ctx.N, drho_dh, v_dot_gh, ctx.N, ctx.jxw)
            K_hh += np.einsum("eq,eqad,eqbd,eq->eab", alpha_h, ctx.grad_N, ctx.grad_N, ctx.jxw)
            if np.any(d_alpha_dh != 0.0):
                K_hh += np.einsum("eq,eqad,eqd,qb,eq->eab", d_alpha_dh, ctx.grad_N, grad_h, ctx.N, ctx.jxw)
        else:
            v_dot_gN = np.einsum("eqk,eqbk->eqb", v, ctx.grad_N)

        # Stabilization
        if self.stabilization:
            vol = np.sum(ctx.jxw, axis=1)
            p_ord = float(max(ctx.polynomial_order, 1))
            h_e = np.power(np.maximum(vol, 1e-30), 1.0 / d)[:, None] / p_ord
            v_sq = np.sum(v * v, axis=-1)
            s = v_sq + self.v_ref * self.v_ref
            v_reg = np.sqrt(s)
            a_inv = (2.0 / h_e) ** 2
            nu_kin = mu / np.maximum(rho, 1e-12)
            d_visc = (4.0 * nu_kin / (h_e * h_e)) ** 2
            denom_sq = a_inv * s + d_visc
            tau_base = 1.0 / np.sqrt(denom_sq)
            tau_supg = self.supg_scale * tau_base
            tau_pspg = self.pspg_scale * tau_base
            tau_lsic = self.lsic_scale * rho * h_e * v_reg
            dtau_lsic_dh = self.lsic_scale * drho_dh * h_e * v_reg
            factor = -(a_inv[..., None] * v) / denom_sq[..., None]
            dtau_supg = tau_supg[..., None] * factor
            dtau_pspg = tau_pspg[..., None] * factor
            dtau_lsic = (tau_lsic / s)[..., None] * v
            dnu_dh = (dmu_dh * rho - mu * drho_dh) / np.maximum(rho * rho, 1e-24)
            dd_visc_dh = 2.0 * (4.0 / (h_e * h_e)) ** 2 * nu_kin * dnu_dh
            dtau_supg_dh = -0.5 * tau_supg * dd_visc_dh / denom_sq
            dtau_pspg_dh = -0.5 * tau_pspg * dd_visc_dh / denom_sq

            if self.supg_scale != 0.0:
                Re_v += np.einsum("eq,eqa,eqi,eq->eai", tau_supg, v_dot_gN, r_m, ctx.jxw)
                if compute_jacobian:
                    K_vv += np.einsum("eqj,qb,eqa,eqi,eq->eaibj", dtau_supg, ctx.N, v_dot_gN, r_m, ctx.jxw)
                    K_vv += np.einsum("eq,eqaj,qb,eqi,eq->eaibj", tau_supg, ctx.grad_N, ctx.N, r_m, ctx.jxw)
                    k_sd = np.einsum("eq,eq,eqa,eqb,eq->eab", tau_supg, rho, v_dot_gN, v_dot_gN, ctx.jxw)
                    for i in range(d):
                        K_vv[:, :, i, :, i] += k_sd
                    K_vv += np.einsum("eq,eq,eqa,eqij,qb,eq->eaibj", tau_supg, rho, v_dot_gN, grad_v, ctx.N, ctx.jxw)
                    if lap_N is not None and ctx.hess_N is not None:
                        k_sv_diag = np.einsum("eq,eq,eqa,eqb,eq->eab", tau_supg, mu, v_dot_gN, lap_N, ctx.jxw)
                        for i in range(d):
                            K_vv[:, :, i, :, i] -= k_sv_diag
                        K_vv -= np.einsum(
                            "eq,eq,eqa,eqbij,eq->eaibj", tau_supg, mu, v_dot_gN, ctx.hess_N, ctx.jxw
                        )
                    if grad_mu is not None:
                        gN_dot_gmu = np.einsum("eqbj,eqj->eqb", ctx.grad_N, grad_mu)
                        k_sg_diag = np.einsum("eq,eqa,eqb,eq->eab", tau_supg, v_dot_gN, gN_dot_gmu, ctx.jxw)
                        for i in range(d):
                            K_vv[:, :, i, :, i] -= k_sg_diag
                        K_vv -= np.einsum(
                            "eq,eqa,eqbi,eqk,eq->eaibk", tau_supg, v_dot_gN, ctx.grad_N, grad_mu, ctx.jxw
                        )
                    K_vp += np.einsum("eq,eqa,eqbi,eq->eaib", tau_supg, v_dot_gN, ctx.grad_N, ctx.jxw)
                    K_vh += np.einsum("eq,eq,eqa,eqi,qb,eq->eaib", tau_supg, drho_dh, v_dot_gN, conv, ctx.N, ctx.jxw)
                    K_vh += np.einsum("eq,eqa,eqi,qb,eq->eaib", dtau_supg_dh, v_dot_gN, r_m, ctx.N, ctx.jxw)
                    if lap_plus_gdv is not None:
                        K_vh -= np.einsum(
                            "eq,eq,eqa,eqi,qb,eq->eaib", tau_supg, dmu_dh, v_dot_gN, lap_plus_gdv, ctx.N, ctx.jxw
                        )
                    if mu_proj_op is not None:
                        two_eps_gN = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                        W_supg = np.einsum("eq,eqa,eqic,eq->eaic", tau_supg, v_dot_gN, two_eps_gN, ctx.jxw)
                        U_supg = np.einsum("eaic,ecr->eair", W_supg, mu_proj_op)
                        K_vh -= np.einsum("eair,er,rb->eaib", U_supg, dmu_dh, ctx.N)

            if self.pspg_scale != 0.0:
                inv_rho = 1.0 / np.maximum(rho, 1e-12)
                gN_dot_rm = np.einsum("eqai,eqi->eqa", ctx.grad_N, r_m)
                Re_p += np.einsum("eq,eq,eqa,eq->ea", tau_pspg, inv_rho, gN_dot_rm, ctx.jxw)
                if compute_jacobian:
                    K_pv += np.einsum("eqj,eq,qb,eqa,eq->eabj", dtau_pspg, inv_rho, ctx.N, gN_dot_rm, ctx.jxw)
                    K_pv += np.einsum("eq,eqaj,eqb,eq->eabj", tau_pspg, ctx.grad_N, v_dot_gN, ctx.jxw)
                    gN_gv = np.einsum("eqai,eqij->eqaj", ctx.grad_N, grad_v)
                    K_pv += np.einsum("eq,eqaj,qb,eq->eabj", tau_pspg, gN_gv, ctx.N, ctx.jxw)
                    if lap_N is not None and ctx.hess_N is not None:
                        K_pv -= np.einsum(
                            "eq,eq,eq,eqaj,eqb,eq->eabj", tau_pspg, inv_rho, mu, ctx.grad_N, lap_N, ctx.jxw
                        )
                        K_pv -= np.einsum(
                            "eq,eq,eq,eqai,eqbij,eq->eabj", tau_pspg, inv_rho, mu, ctx.grad_N, ctx.hess_N, ctx.jxw
                        )
                    if grad_mu is not None:
                        gN_dot_gmu_p = np.einsum("eqbj,eqj->eqb", ctx.grad_N, grad_mu)
                        K_pv -= np.einsum(
                            "eq,eq,eqak,eqb,eq->eabk", tau_pspg, inv_rho, ctx.grad_N, gN_dot_gmu_p, ctx.jxw
                        )
                        K_pv -= np.einsum(
                            "eq,eq,eqai,eqbi,eqk,eq->eabk",
                            tau_pspg,
                            inv_rho,
                            ctx.grad_N,
                            ctx.grad_N,
                            grad_mu,
                            ctx.jxw,
                        )
                    K_pp += np.einsum("eq,eq,eqai,eqbi,eq->eab", tau_pspg, inv_rho, ctx.grad_N, ctx.grad_N, ctx.jxw)
                    gN_dot_nonconv = np.einsum("eqai,eqi->eqa", ctx.grad_N, r_m - rho[..., None] * conv)
                    K_ph -= np.einsum(
                        "eq,eq,eqa,qb,eq->eab",
                        tau_pspg,
                        drho_dh * (inv_rho * inv_rho),
                        gN_dot_nonconv,
                        ctx.N,
                        ctx.jxw,
                    )
                    K_ph += np.einsum(
                        "eq,eq,eqa,qb,eq->eab", dtau_pspg_dh, inv_rho, gN_dot_rm, ctx.N, ctx.jxw
                    )
                    if lap_plus_gdv is not None:
                        gN_dot_lpg = np.einsum("eqai,eqi->eqa", ctx.grad_N, lap_plus_gdv)
                        K_ph -= np.einsum(
                            "eq,eq,eq,eqa,qb,eq->eab",
                            tau_pspg,
                            inv_rho,
                            dmu_dh,
                            gN_dot_lpg,
                            ctx.N,
                            ctx.jxw,
                        )
                    if mu_proj_op is not None:
                        two_eps_gN_p = np.einsum("eqij,eqcj->eqic", two_eps, ctx.grad_N)
                        gN_two_eps_gN = np.einsum("eqai,eqic->eqac", ctx.grad_N, two_eps_gN_p)
                        W_pspg = np.einsum("eq,eq,eqac,eq->eac", tau_pspg, inv_rho, gN_two_eps_gN, ctx.jxw)
                        U_pspg = np.einsum("eac,ecr->ear", W_pspg, mu_proj_op)
                        K_ph -= np.einsum("ear,er,rb->eab", U_pspg, dmu_dh, ctx.N)

            if self.lsic_scale != 0.0:
                inv_rho = 1.0 / np.maximum(rho, 1e-12)
                div_exp = div_rho_v * inv_rho
                Re_v += np.einsum("eq,eqai,eq,eq->eai", tau_lsic, ctx.grad_N, div_exp, ctx.jxw)
                if compute_jacobian:
                    K_vv += np.einsum("eqj,qb,eqai,eq,eq->eaibj", dtau_lsic, ctx.N, ctx.grad_N, div_exp, ctx.jxw)
                    K_vv += np.einsum("eq,eqai,eqbj,eq->eaibj", tau_lsic, ctx.grad_N, ctx.grad_N, ctx.jxw)
                    K_vv += np.einsum(
                        "eq,eq,eqai,eqj,qb,eq->eaibj",
                        tau_lsic,
                        drho_dh * inv_rho,
                        ctx.grad_N,
                        grad_h,
                        ctx.N,
                        ctx.jxw,
                    )
                    K_vh += np.einsum(
                        "eq,eq,eqai,qb,eq->eaib",
                        tau_lsic,
                        (d2rho_dh2 * rho - drho_dh * drho_dh) * (inv_rho * inv_rho) * v_dot_gh,
                        ctx.grad_N,
                        ctx.N,
                        ctx.jxw,
                    )
                    K_vh += np.einsum(
                        "eq,eqai,eq,qb,eq->eaib",
                        dtau_lsic_dh,
                        ctx.grad_N,
                        div_exp,
                        ctx.N,
                        ctx.jxw,
                    )
                    K_vh += np.einsum(
                        "eq,eq,eqai,eqb,eq->eaib",
                        tau_lsic,
                        drho_dh * inv_rho,
                        ctx.grad_N,
                        v_dot_gN,
                        ctx.jxw,
                    )

            if self.energy_supg_scale != 0.0:
                G_sq = (rho * rho) * v_sq
                denom_e = a_inv * G_sq + (4.0 * alpha_h / (h_e * h_e)) ** 2 + 1e-24
                tau_e = self.energy_supg_scale / np.sqrt(denom_e)
                rho_v_gN = rho[..., None] * v_dot_gN
                Re_h += np.einsum("eq,eqa,eq,eq->ea", tau_e, rho_v_gN, r_e, ctx.jxw)
                if compute_jacobian:
                    dtau_e_dv = -tau_e[..., None] * ((a_inv * (rho * rho))[..., None] * v) / denom_e[..., None]
                    ddenom_dh = 2.0 * a_inv * rho * drho_dh * v_sq + 2.0 * (4.0 / (h_e * h_e)) ** 2 * alpha_h * d_alpha_dh
                    dtau_e_dh = -0.5 * tau_e * ddenom_dh / denom_e

                    K_hh += np.einsum("eq,eqa,eqb,eq->eab", tau_e, rho_v_gN, rho_v_gN, ctx.jxw)
                    K_hh += np.einsum("eq,eqa,eq,eq,qb,eq->eab", tau_e, rho_v_gN, drho_dh, v_dot_gh, ctx.N, ctx.jxw)
                    K_hh += np.einsum("eq,eq,eqa,eq,qb,eq->eab", tau_e, drho_dh, v_dot_gN, r_e, ctx.N, ctx.jxw)
                    K_hh += np.einsum("eq,eqa,eq,qb,eq->eab", dtau_e_dh, rho_v_gN, r_e, ctx.N, ctx.jxw)

                    K_hv += np.einsum("eq,eqa,eq,eqj,qb,eq->eabj", tau_e, rho_v_gN, rho, grad_h, ctx.N, ctx.jxw)
                    K_hv += np.einsum("eq,eq,eqaj,qb,eq,eq->eabj", tau_e, rho, ctx.grad_N, ctx.N, r_e, ctx.jxw)
                    K_hv += np.einsum("eqj,qb,eqa,eq,eq->eabj", dtau_e_dv, ctx.N, rho_v_gN, r_e, ctx.jxw)

        Re = np.empty((E, n_edof), dtype=np.float64)
        Re[:, :n_v] = Re_v.reshape(E, n_v)
        Re[:, n_v : n_v + n_p] = Re_p
        Re[:, n_v + n_p :] = Re_h

        if not compute_jacobian:
            return None, Re

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        Ke[:, :n_v, :n_v] = K_vv.reshape(E, n_v, n_v)
        Ke[:, :n_v, n_v : n_v + n_p] = K_vp.reshape(E, n_v, n_p)
        Ke[:, :n_v, n_v + n_p :] = K_vh.reshape(E, n_v, n_h)
        Ke[:, n_v : n_v + n_p, :n_v] = K_pv.reshape(E, n_p, n_v)
        Ke[:, n_v : n_v + n_p, n_v : n_v + n_p] = K_pp
        Ke[:, n_v : n_v + n_p, n_v + n_p :] = K_ph
        Ke[:, n_v + n_p :, :n_v] = K_hv.reshape(E, n_h, n_v)
        Ke[:, n_v + n_p :, n_v + n_p :] = K_hh
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for coupled low-Mach boiling flow."""
        Ke, Re = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return residual for coupled low-Mach boiling flow."""
        _, Re = self._assemble_blocks(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return Jacobian for coupled low-Mach boiling flow."""
        Ke, _ = self._assemble_blocks(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke
