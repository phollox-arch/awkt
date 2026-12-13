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

"""Boundary weak forms for Neumann flux/traction and mixed Robin conditions."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm


BoundaryValue = Union[float, Sequence[float], NDArray[np.float64], Callable]


def _eval_boundary_param(
    inline_val: Optional[BoundaryValue],
    prop_name: str,
    ctx: ElementEvalContext,
    n_comp: int,
    default: Optional[float] = None,
) -> NDArray[np.float64]:
    """Evaluate a boundary parameter from inline value/callable or MaterialDB."""
    if inline_val is None:
        raw = ctx.material.evaluate(
            prop_name,
            n_elem=ctx.n_elem,
            n_qp=ctx.n_qp,
            fields=ctx.field_values,
            coords=ctx.coords,
            time=ctx.time,
            default=default,
        )
    elif callable(inline_val):
        raw = np.asarray(inline_val(ctx.coords, ctx.time), dtype=np.float64)
    else:
        raw = np.asarray(inline_val, dtype=np.float64)

    if n_comp == 1:
        if raw.ndim == 0:
            return np.full((ctx.n_elem, ctx.n_qp), float(raw), dtype=np.float64)
        if raw.shape == (ctx.n_elem, ctx.n_qp):
            return raw
        if raw.shape == (ctx.n_elem, ctx.n_qp, 1):
            return raw[..., 0]
        raise ValueError(f"Scalar boundary parameter '{prop_name}' got incompatible shape {raw.shape}.")

    # Vector field
    if raw.ndim == 0:
        return np.full((ctx.n_elem, ctx.n_qp, n_comp), float(raw), dtype=np.float64)
    if raw.shape == (n_comp,):
        return np.broadcast_to(raw[None, None, :], (ctx.n_elem, ctx.n_qp, n_comp)).copy()
    if raw.shape == (ctx.n_elem, ctx.n_qp, n_comp):
        return raw
    raise ValueError(f"Vector boundary parameter '{prop_name}' got incompatible shape {raw.shape}.")


class NeumannFluxForm(WeakForm):
    """Boundary weak form for prescribed inward flux / surface traction.

    Adds ``-int_{Gamma} N_a * flux dGamma`` to the residual (zero Jacobian).
    Can read ``flux`` from inline value/callable ``flux(coords, time)`` or from
    ``MaterialDB`` property ``flux`` when ``flux=None``.
    """

    def __init__(
        self,
        field_name: str,
        domains: Sequence[TagIdentifier],
        flux: Optional[BoundaryValue] = None,
        n_components: int = 1,
        name: str = "neumann",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize a Neumann boundary flux/traction weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(flux is None),
        )
        self.field_name = field_name
        self.flux = flux
        self.n_components = int(n_components)

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Integrate ``-N^T * flux`` over boundary elements."""
        q = _eval_boundary_param(self.flux, "flux", ctx, n_comp=self.n_components)
        if self.n_components == 1:
            return -np.einsum("qa,eq,eq->ea", ctx.N, q, ctx.jxw)
        r_nodal = -np.einsum("qa,eqd,eq->ead", ctx.N, q, ctx.jxw)
        return r_nodal.reshape(ctx.n_elem, ctx.n_nodes * self.n_components)

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return zero tangent matrix (prescribed flux is independent of the solution)."""
        n_edof = ctx.n_nodes * self.n_components
        return np.zeros((ctx.n_elem, n_edof, n_edof), dtype=np.float64)


class RobinBCForm(WeakForm):
    """Mixed / Robin boundary condition weak form:

        -flux . n = h * (u - u_inf)

    Contributes ``+int_{Gamma} h * (u - u_inf) * N_a dGamma`` to the residual and
    ``+int_{Gamma} h * N_a * N_b dGamma`` to the Jacobian (preserving symmetry).

    Parameters ``h`` and ``u_inf`` may be supplied directly (scalars, vectors, or
    callables ``fn(coords, time)``) or retrieved from ``MaterialDB`` (keys ``'h'``
    and ``'u_inf'``) when omitted.
    """

    def __init__(
        self,
        field_name: str,
        domains: Sequence[TagIdentifier],
        h: Optional[BoundaryValue] = None,
        u_inf: Optional[BoundaryValue] = None,
        n_components: int = 1,
        name: str = "robin",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize a Robin/mixed boundary condition weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(h is None),
        )
        self.field_name = field_name
        self.h = h
        self.u_inf = u_inf
        self.n_components = int(n_components)

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Integrate ``N^T * h * (u - u_inf)`` over boundary elements."""
        h_val = _eval_boundary_param(self.h, "h", ctx, n_comp=self.n_components)
        u_inf_val = _eval_boundary_param(self.u_inf, "u_inf", ctx, n_comp=self.n_components, default=0.0)
        u = ctx.field_values[self.field_name]
        if self.n_components == 1:
            return np.einsum("qa,eq,eq->ea", ctx.N, h_val * (u - u_inf_val), ctx.jxw)
        r_nodal = np.einsum("qa,eqd,eq->ead", ctx.N, h_val * (u - u_inf_val), ctx.jxw)
        return r_nodal.reshape(ctx.n_elem, ctx.n_nodes * self.n_components)

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Integrate symmetric boundary stiffness ``h * N^T N``."""
        h_val = _eval_boundary_param(self.h, "h", ctx, n_comp=self.n_components)
        if self.n_components == 1:
            return np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, h_val, ctx.jxw)
        Ke = np.zeros((ctx.n_elem, ctx.n_nodes * self.n_components, ctx.n_nodes * self.n_components), dtype=np.float64)
        for c in range(self.n_components):
            Ke[:, c::self.n_components, c::self.n_components] = np.einsum(
                "qa,qb,eq,eq->eab", ctx.N, ctx.N, h_val[:, :, c], ctx.jxw
            )
        return Ke
