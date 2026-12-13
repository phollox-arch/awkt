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

"""Scalar diffusion (Poisson/heat conduction) and convection-diffusion weak forms."""

from __future__ import annotations

from typing import Optional, Sequence, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm


class DiffusionForm(WeakForm):
    """Weak form for scalar diffusion/heat conduction: -div(k grad(u)) = Q.

    Material properties queried from ``MaterialDB``:
        - ``k`` (required): scalar or ``(d, d)`` diffusivity/conductivity tensor,
          optionally field-dependent (e.g. ``k(T)``).
        - ``Q`` (optional, default 0): volumetric source term.
        - ``rho`` (optional, default 1.0) and ``cp`` (optional, default 1.0):
          used for the mass/capacity matrix ``M = int rho * cp * N^T N dOmega``.
    """

    def __init__(
        self,
        field_name: str,
        domains: Sequence[TagIdentifier],
        name: str = "diffusion",
        source: Optional[Union[float, callable]] = None,
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize scalar diffusion weak form with optional inline volumetric source."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.field_name = field_name
        self.source = source

    def _eval_source(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate volumetric source ``Q`` from inline override or ``MaterialDB``."""
        if self.source is not None:
            if callable(self.source):
                val = np.asarray(self.source(ctx.coords, ctx.time), dtype=np.float64)
                if val.ndim == 0:
                    return np.full((ctx.n_elem, ctx.n_qp), float(val), dtype=np.float64)
                return val
            return np.full((ctx.n_elem, ctx.n_qp), float(self.source), dtype=np.float64)
        return ctx.material.evaluate(
            "Q",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=0.0,
        )

    def _eval_flux_and_k(
        self, ctx: ElementEvalContext
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate diffusivity ``k`` and diffusive flux ``k * grad(u)`` at quadrature points."""
        grad_u = ctx.field_gradients[self.field_name]  # (E, Q, D)
        k = ctx.material.evaluate(
            "k",
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
        )
        if k.ndim == 2:
            flux = k[..., None] * grad_u
        elif k.ndim == 4:
            flux = np.einsum("eqij,eqj->eqi", k, grad_u)
        else:
            raise ValueError(f"Unsupported conductivity shape {k.shape}.")
        return k, grad_u, flux

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute element diffusion residual ``int (grad_N . (k grad_u) - N Q) dOmega``."""
        if ctx.grad_N is None:
            raise ValueError("DiffusionForm requires volume gradients grad_N.")
        _, _, flux = self._eval_flux_and_k(ctx)
        Q = self._eval_source(ctx)
        # R_ea = int (grad_N_ea . flux - N_a * Q) dOmega
        r_diff = np.einsum("eqad,eqd,eq->ea", ctx.grad_N, flux, ctx.jxw)
        r_src = np.einsum("qa,eq,eq->ea", ctx.N, Q, ctx.jxw)
        return r_diff - r_src

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact tangent stiffness including ``dk/du`` and ``dQ/du`` terms."""
        if ctx.grad_N is None:
            raise ValueError("DiffusionForm requires volume gradients grad_N.")
        k, grad_u, _ = self._eval_flux_and_k(ctx)
        if k.ndim == 2:
            Ke = np.einsum("eq,eqad,eqbd,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)
        else:
            Ke = np.einsum("eqij,eqai,eqbj,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)

        # Nonlinear Newton tangent contribution from field-dependent conductivity k(u)
        if ctx.material.is_field_dependent("k"):
            dk = ctx.material.evaluate_derivative(
                "k",
                wrt_field=self.field_name,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            if dk.ndim == 2:
                dflux = dk[..., None] * grad_u
            else:
                dflux = np.einsum("eqij,eqj->eqi", dk, grad_u)
            Ke += np.einsum("eqad,eqd,qb,eq->eab", ctx.grad_N, dflux, ctx.N, ctx.jxw)

        if self.source is None and ctx.material.is_field_dependent("Q"):
            dQ = ctx.material.evaluate_derivative(
                "Q",
                wrt_field=self.field_name,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            Ke -= np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, dQ, ctx.jxw)

        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent thermal capacity/mass matrix ``int rho * cp * N^T N dOmega``."""
        rho = ctx.material.evaluate(
            "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        cp = ctx.material.evaluate(
            "cp", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        cap = rho * cp
        return np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, cap, ctx.jxw)


class ConvectionDiffusionForm(WeakForm):
    """Weak form for steady/transient convection-diffusion-reaction:

        -div(k grad(u)) + v . grad(u) + c * u = Q

    Material properties queried from ``MaterialDB``:
        - ``k``: diffusivity (scalar or tensor).
        - ``v`` (or ``velocity``): advection velocity vector ``(d,)``, default 0.
        - ``reaction`` (or ``c``): linear reaction coefficient, default 0.
        - ``Q``: volumetric source, default 0.
        - ``rho``, ``cp``: mass/capacity coefficients, default 1.0.
    """

    def __init__(
        self,
        field_name: str,
        domains: Sequence[TagIdentifier],
        name: str = "convection_diffusion",
        supg: bool = False,
        supg_scale: float = 1.0,
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize steady/transient convection-diffusion-reaction weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.field_name = field_name
        self.supg = bool(supg)
        self.supg_scale = float(supg_scale)

    def _velocity(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate advection velocity vector from ``'v'`` or ``'velocity'``."""
        for key in ("v", "velocity"):
            if ctx.material.has(key):
                raw = ctx.material.properties[key]
                if not callable(raw):
                    arr = np.asarray(raw, dtype=np.float64)
                    if arr.shape == (ctx.spatial_dim,):
                        return np.broadcast_to(
                            arr[None, None, :], (ctx.n_elem, ctx.n_qp, ctx.spatial_dim)
                        ).copy()
                return ctx.material.evaluate(
                    key, n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
                )
        return np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)

    def _reaction(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate linear reaction coefficient from ``'reaction'`` or ``'c'``."""
        if ctx.material.has("reaction"):
            return ctx.material.evaluate(
                "reaction", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
        return ctx.material.evaluate(
            "c", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )

    def _rho_cp(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate volumetric heat capacity ``rho * cp`` (defaults to 1.0)."""
        rho = ctx.material.evaluate(
            "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        cp = ctx.material.evaluate(
            "cp", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        return rho * cp

    def _supg_tau(
        self,
        ctx: ElementEvalContext,
        vel: NDArray[np.float64],
        k: NDArray[np.float64],
        rho_cp: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute SUPG intrinsic time scale ``tau`` (in seconds) consistent with ``rho * cp``."""
        vol = np.sum(ctx.jxw, axis=1)
        p_ord = float(max(ctx.polynomial_order, 1))
        h_e = np.power(np.maximum(vol, 1e-30), 1.0 / ctx.spatial_dim)[:, None] / p_ord
        k_iso = k if k.ndim == 2 else np.trace(k, axis1=-2, axis2=-1) / ctx.spatial_dim
        alpha_diff = k_iso / np.maximum(np.abs(rho_cp), 1e-30)
        v_sq = np.sum(vel * vel, axis=-1)
        return self.supg_scale / np.sqrt(
            (2.0 / h_e) ** 2 * v_sq + (4.0 * alpha_diff / (h_e * h_e)) ** 2 + 1e-24
        )

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute element residual for diffusion, ``rho*cp``-scaled advection, reaction, and source."""
        if ctx.grad_N is None:
            raise ValueError("ConvectionDiffusionForm requires volume gradients grad_N.")
        u = ctx.field_values[self.field_name]
        grad_u = ctx.field_gradients[self.field_name]
        k = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        rho_cp = self._rho_cp(ctx)
        vel = self._velocity(ctx)
        c = self._reaction(ctx)
        Q = ctx.material.evaluate(
            "Q", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )

        flux = k[..., None] * grad_u if k.ndim == 2 else np.einsum("eqij,eqj->eqi", k, grad_u)
        adv = rho_cp * np.einsum("eqd,eqd->eq", vel, grad_u)
        r_diff = np.einsum("eqad,eqd,eq->ea", ctx.grad_N, flux, ctx.jxw)
        r_strong = adv + c * u - Q
        r_adv_reac_src = np.einsum("qa,eq,eq->ea", ctx.N, r_strong, ctx.jxw)
        Re = r_diff + r_adv_reac_src
        if self.supg:
            tau = self._supg_tau(ctx, vel, k, rho_cp)
            v_dot_gNa = np.einsum("eqd,eqad->eqa", vel, ctx.grad_N)
            Re += np.einsum("eq,eqa,eq,eq->ea", tau, v_dot_gNa, r_strong, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute element tangent matrix including ``dk/du``, ``dc/du``, and ``dQ/du`` terms."""
        if ctx.grad_N is None:
            raise ValueError("ConvectionDiffusionForm requires volume gradients grad_N.")
        u = ctx.field_values[self.field_name]
        grad_u = ctx.field_gradients[self.field_name]
        k = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        rho_cp = self._rho_cp(ctx)
        vel = self._velocity(ctx)
        c = self._reaction(ctx)

        if k.ndim == 2:
            Ke = np.einsum("eq,eqad,eqbd,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)
        else:
            Ke = np.einsum("eqij,eqai,eqbj,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)
        Ke += np.einsum("qa,eq,eqd,eqbd,eq->eab", ctx.N, rho_cp, vel, ctx.grad_N, ctx.jxw)
        Ke += np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, c, ctx.jxw)

        if ctx.material.is_field_dependent("k"):
            dk = ctx.material.evaluate_derivative(
                "k",
                wrt_field=self.field_name,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            dflux = dk[..., None] * grad_u if dk.ndim == 2 else np.einsum("eqij,eqj->eqi", dk, grad_u)
            Ke += np.einsum("eqad,eqd,qb,eq->eab", ctx.grad_N, dflux, ctx.N, ctx.jxw)

        reac_key = "reaction" if ctx.material.has("reaction") else ("c" if ctx.material.has("c") else None)
        dc_du: Optional[NDArray[np.float64]] = None
        if reac_key is not None and ctx.material.is_field_dependent(reac_key):
            dc_du = ctx.material.evaluate_derivative(
                reac_key,
                wrt_field=self.field_name,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            Ke += np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, dc_du * u, ctx.jxw)

        dQ_du: Optional[NDArray[np.float64]] = None
        if ctx.material.has("Q") and ctx.material.is_field_dependent("Q"):
            dQ_du = ctx.material.evaluate_derivative(
                "Q",
                wrt_field=self.field_name,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            Ke -= np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, dQ_du, ctx.jxw)

        if self.supg:
            tau = self._supg_tau(ctx, vel, k, rho_cp)
            v_dot_gN = np.einsum("eqd,eqad->eqa", vel, ctx.grad_N)
            Ke += np.einsum("eq,eq,eqa,eqb,eq->eab", tau, rho_cp, v_dot_gN, v_dot_gN, ctx.jxw)
            Ke += np.einsum("eq,eqa,eq,qb,eq->eab", tau, v_dot_gN, c, ctx.N, ctx.jxw)
            if dc_du is not None:
                Ke += np.einsum("eq,eqa,eq,qb,eq->eab", tau, v_dot_gN, dc_du * u, ctx.N, ctx.jxw)
            if dQ_du is not None:
                Ke -= np.einsum("eq,eqa,eq,qb,eq->eab", tau, v_dot_gN, dQ_du, ctx.N, ctx.jxw)
        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent capacity/mass matrix ``int rho * cp * (N_a + tau v.grad N_a) N_b dOmega``."""
        rho_cp = self._rho_cp(ctx)
        Me = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho_cp, ctx.jxw)
        if self.supg and ctx.grad_N is not None:
            k = ctx.material.evaluate(
                "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
            vel = self._velocity(ctx)
            tau = self._supg_tau(ctx, vel, k, rho_cp)
            v_dot_gN = np.einsum("eqd,eqad->eqa", vel, ctx.grad_N)
            Me += np.einsum("eq,eqa,eq,qb,eq->eab", tau, v_dot_gN, rho_cp, ctx.N, ctx.jxw)
        return Me
