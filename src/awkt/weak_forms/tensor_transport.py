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

"""Weak forms for per-element (DG0) 2nd-order tensor transport and velocity-gradient coupling."""

from __future__ import annotations

from typing import Callable, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.dof.fields import flat_to_tensor, tensor_to_flat
from awkt.materials.material_db import Material
from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, FacetEvalContext, WeakForm

ObjectiveRate = Literal["none", "upper_convected", "lower_convected", "corotational"]
TensorSourceValue = Union[float, Sequence[float], NDArray[np.float64], Callable]


def _n_tensor_components(dim: int, symmetric: bool) -> int:
    """Return number of stored tensor components for ``dim`` and symmetry flag."""
    return (dim * (dim + 1) // 2) if symmetric else (dim * dim)


def _normalize_tensor_value(
    raw: TensorSourceValue,
    n_elem: int,
    n_qp: int,
    dim: int,
    symmetric: bool,
    coords: NDArray[np.float64],
    time: float,
    fields: Optional[dict] = None,
) -> NDArray[np.float64]:
    """Normalize a scalar, ``(d, d)``, flat ``(C,)``, or callable tensor to ``(E, Q, C)``."""
    n_comp = _n_tensor_components(dim, symmetric)
    if callable(raw):
        val = np.asarray(raw(coords, time), dtype=np.float64)
    else:
        val = np.asarray(raw, dtype=np.float64)

    if val.ndim == 0:
        # Scalar s * I -> pack identity scaled by s
        eye_flat = tensor_to_flat(np.eye(dim, dtype=np.float64), symmetric=symmetric)
        return np.broadcast_to((float(val) * eye_flat)[None, None, :], (n_elem, n_qp, n_comp)).copy()
    if val.shape == (dim, dim):
        flat = tensor_to_flat(val, symmetric=symmetric)
        return np.broadcast_to(flat[None, None, :], (n_elem, n_qp, n_comp)).copy()
    if val.shape == (n_comp,):
        return np.broadcast_to(val[None, None, :], (n_elem, n_qp, n_comp)).copy()
    if val.shape == (n_elem, n_qp, dim, dim):
        return tensor_to_flat(val, symmetric=symmetric)
    if val.shape == (n_elem, n_qp, n_comp):
        return val
    if val.shape == (n_elem, n_qp) and n_comp == 1:
        return val[..., None]
    raise ValueError(
        f"Incompatible tensor value shape {val.shape}; expected scalar, ({dim}, {dim}), "
        f"({n_comp},), ({n_elem}, {n_qp}, {dim}, {dim}), or ({n_elem}, {n_qp}, {n_comp})."
    )


def _eval_material_velocity(
    material: Material,
    n_items: int,
    n_qp: int,
    dim: int,
    fields: dict,
    coords: NDArray[np.float64],
    time: float,
) -> NDArray[np.float64]:
    """Evaluate prescribed velocity ``'v'`` or ``'velocity'`` from ``Material``."""
    for key in ("v", "velocity"):
        if material.has(key):
            raw = material.properties[key]
            if not callable(raw):
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (dim,):
                    return np.broadcast_to(arr[None, None, :], (n_items, n_qp, dim)).copy()
            vel = material.evaluate(
                key, n_elem=n_items, n_qp=n_qp, fields=fields, coords=coords, time=time
            )
            if vel.shape != (n_items, n_qp, dim):
                raise ValueError(f"Velocity property '{key}' must have shape ({n_items}, {n_qp}, {dim}), got {vel.shape}.")
            return vel
    return np.zeros((n_items, n_qp, dim), dtype=np.float64)


def _objective_rate_term(
    T_mat: NDArray[np.float64],
    grad_v: NDArray[np.float64],
    mode: ObjectiveRate,
) -> NDArray[np.float64]:
    """Evaluate local objective-rate tensor term ``L(T, grad_v)`` of shape ``(E, Q, d, d)``.

    Note: ``grad_v[..., i, j] = dv_i / dx_j``.
    """
    if mode == "none":
        return np.zeros_like(T_mat)
    # (grad_v @ T)[i, j] = sum_k grad_v[i, k] * T[k, j]
    gv_T = np.einsum("eqik,eqkj->eqij", grad_v, T_mat)
    # (T @ grad_v^T)[i, j] = sum_k T[i, k] * grad_v[j, k]
    T_gvT = np.einsum("eqik,eqjk->eqij", T_mat, grad_v)
    if mode == "upper_convected":
        return -(gv_T + T_gvT)
    # (grad_v^T @ T)[i, j] = sum_k grad_v[k, i] * T[k, j]
    gvT_T = np.einsum("eqki,eqkj->eqij", grad_v, T_mat)
    # (T @ grad_v)[i, j] = sum_k T[i, k] * grad_v[k, j]
    T_gv = np.einsum("eqik,eqkj->eqij", T_mat, grad_v)
    if mode == "lower_convected":
        return gvT_T + T_gv
    if mode == "corotational":
        W = 0.5 * (grad_v - np.swapaxes(grad_v, -1, -2))
        W_T = np.einsum("eqik,eqkj->eqij", W, T_mat)
        T_W = np.einsum("eqik,eqkj->eqij", T_mat, W)
        return -(W_T - T_W)
    raise ValueError(f"Unsupported objective_rate '{mode}'.")


class TensorTransportVolumeForm(WeakForm):
    """Element-local volume weak form for per-element (DG0) 2nd-order tensor transport.

    Evaluates local relaxation/reaction, optional non-conservative ``-(div v) T``
    correction, optional objective velocity-gradient coupling (``upper_convected``,
    ``lower_convected``, or ``corotational``), and tensor source ``S``:

        int_K (c * T - [(div v) T] + L_obj(T, grad_v) - S) : W_K dOmega

    Subclasses may override ``compute_local_tensor_source`` to implement custom
    constitutive closures (e.g. Giesekus, FENE-P, or Reynolds stress models).
    """

    def __init__(
        self,
        tensor_field: str,
        domains: Sequence[TagIdentifier],
        vel_field: Optional[str] = None,
        conservative: bool = True,
        objective_rate: ObjectiveRate = "none",
        symmetric: bool = False,
        source: Optional[TensorSourceValue] = None,
        reaction: Optional[float] = None,
        name: str = "tensor_transport_volume",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize volume terms for element-wise 2nd-order tensor transport."""
        if objective_rate not in ("none", "upper_convected", "lower_convected", "corotational"):
            raise ValueError(f"Invalid objective_rate '{objective_rate}'.")
        if objective_rate != "none" and vel_field is None:
            raise ValueError("objective_rate != 'none' requires vel_field to be coupled.")
        if not conservative and vel_field is None:
            raise ValueError("Non-conservative tensor transport requires vel_field to compute div(v).")

        fields = (tensor_field,) if vel_field is None else (tensor_field, vel_field)
        super().__init__(
            name=name,
            fields=fields,
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.tensor_field = tensor_field
        self.vel_field = vel_field
        self.conservative = bool(conservative)
        self.objective_rate: ObjectiveRate = objective_rate
        self.symmetric = bool(symmetric)
        self.source = source
        self.reaction = reaction

    def compute_local_tensor_source(
        self,
        ctx: ElementEvalContext,
        T_mat: NDArray[np.float64],
        grad_v: Optional[NDArray[np.float64]],
    ) -> NDArray[np.float64]:
        """Return custom local tensor residual contribution ``(E, Q, d, d)`` (canvas hook)."""
        return np.zeros_like(T_mat)

    def _eval_reaction_and_source(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate scalar reaction ``c`` and tensor source ``S`` at quadrature points."""
        if self.reaction is not None:
            c = np.full((ctx.n_elem, ctx.n_qp), float(self.reaction), dtype=np.float64)
        elif ctx.material.has("reaction"):
            c = ctx.material.evaluate(
                "reaction", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
        else:
            c = ctx.material.evaluate(
                "c", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
            )

        if self.source is not None:
            S = _normalize_tensor_value(
                self.source, ctx.n_elem, ctx.n_qp, ctx.spatial_dim, self.symmetric, ctx.coords, ctx.time
            )
        else:
            src_key = "source" if ctx.material.has("source") else ("S" if ctx.material.has("S") else None)
            if src_key is None:
                n_comp = _n_tensor_components(ctx.spatial_dim, self.symmetric)
                S = np.zeros((ctx.n_elem, ctx.n_qp, n_comp), dtype=np.float64)
            else:
                raw_src = ctx.material.properties[src_key]
                S = _normalize_tensor_value(
                    raw_src, ctx.n_elem, ctx.n_qp, ctx.spatial_dim, self.symmetric, ctx.coords, ctx.time
                )
        return c, S

    def _eval_local_integrand(
        self,
        ctx: ElementEvalContext,
        T_flat: NDArray[np.float64],
        grad_v: Optional[NDArray[np.float64]],
        c: NDArray[np.float64],
        S_flat: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Evaluate local integrand ``(E, Q, C)`` for given ``T_flat`` and ``grad_v``."""
        d = ctx.spatial_dim
        T_mat = flat_to_tensor(T_flat, dim=d, symmetric=self.symmetric)
        integrand = c[..., None] * T_flat - S_flat
        if grad_v is not None:
            if not self.conservative:
                div_v = np.einsum("eqii->eq", grad_v)
                integrand = integrand - div_v[..., None] * T_flat
            if self.objective_rate != "none":
                obj = _objective_rate_term(T_mat, grad_v, self.objective_rate)
                integrand = integrand + tensor_to_flat(obj, symmetric=self.symmetric)
        custom = self.compute_local_tensor_source(ctx, T_mat, grad_v)
        if np.any(custom != 0.0):
            integrand = integrand + tensor_to_flat(custom, symmetric=self.symmetric)
        return integrand

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute local element residual and exact Jacobian for volume tensor terms."""
        if ctx.grad_N is None:
            raise ValueError("TensorTransportVolumeForm requires volume gradients grad_N.")

        E, Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        n_comp = _n_tensor_components(d, self.symmetric)
        n_v = (N * d) if self.vel_field is not None else 0
        n_edof = n_comp + n_v

        T_flat = ctx.field_values[self.tensor_field]  # (E, Q, C)
        grad_v = ctx.field_gradients[self.vel_field] if self.vel_field is not None else None
        c, S_flat = self._eval_reaction_and_source(ctx)

        integrand = self._eval_local_integrand(ctx, T_flat, grad_v, c, S_flat)
        Re_T = np.einsum("eqc,eq->ec", integrand, ctx.jxw)

        Re = np.zeros((E, n_edof), dtype=np.float64)
        Re[:, :n_comp] = Re_T

        Ke = np.zeros((E, n_edof, n_edof), dtype=np.float64)
        vol_c = np.einsum("eq,eq->e", c, ctx.jxw)
        diag_coeff = vol_c.copy()
        if grad_v is not None and not self.conservative:
            div_v = np.einsum("eqii->eq", grad_v)
            diag_coeff -= np.einsum("eq,eq->e", div_v, ctx.jxw)
        for comp in range(n_comp):
            Ke[:, comp, comp] = diag_coeff

        # Linear objective-rate derivative dR_T/dT and dR_T/dv
        if grad_v is not None and self.objective_rate != "none":
            # Basis perturbation in T_flat (E, Q, C) gives exact dL_obj/dT
            for j in range(n_comp):
                e_j = np.zeros((E, Q, n_comp), dtype=np.float64)
                e_j[:, :, j] = 1.0
                e_j_mat = flat_to_tensor(e_j, dim=d, symmetric=self.symmetric)
                d_obj = _objective_rate_term(e_j_mat, grad_v, self.objective_rate)
                d_flat = tensor_to_flat(d_obj, symmetric=self.symmetric)
                Ke[:, :n_comp, j] += np.einsum("eqc,eq->ec", d_flat, ctx.jxw)

            # Exact derivative w.r.t. nodal velocity v_{b,k} via linear dependence on grad_v
            T_mat = flat_to_tensor(T_flat, dim=d, symmetric=self.symmetric)
            for b in range(N):
                for k in range(d):
                    dgrad = np.zeros((E, Q, d, d), dtype=np.float64)
                    dgrad[:, :, k, :] = ctx.grad_N[:, :, b, :]
                    d_obj = _objective_rate_term(T_mat, dgrad, self.objective_rate)
                    d_flat = tensor_to_flat(d_obj, symmetric=self.symmetric)
                    if not self.conservative:
                        d_div = ctx.grad_N[:, :, b, k]
                        d_flat = d_flat - d_div[..., None] * T_flat
                    col = n_comp + b * d + k
                    Ke[:, :n_comp, col] += np.einsum("eqc,eq->ec", d_flat, ctx.jxw)
        elif grad_v is not None and not self.conservative:
            for b in range(N):
                for k in range(d):
                    d_div = ctx.grad_N[:, :, b, k]
                    col = n_comp + b * d + k
                    Ke[:, :n_comp, col] -= np.einsum("eq,eqc,eq->ec", d_div, T_flat, ctx.jxw)

        # Include local nonlinear tensor source Jacobian (e.g. Giesekus / FENE-P subclasses)
        if type(self).compute_local_tensor_source is not TensorTransportVolumeForm.compute_local_tensor_source:
            for j in range(n_comp):
                step = 1e-7 * np.maximum(1.0, np.abs(T_flat[:, :, j]))
                T_p = T_flat.copy()
                T_m = T_flat.copy()
                T_p[:, :, j] += step
                T_m[:, :, j] -= step
                src_p = tensor_to_flat(
                    self.compute_local_tensor_source(
                        ctx, flat_to_tensor(T_p, dim=d, symmetric=self.symmetric), grad_v
                    ),
                    symmetric=self.symmetric,
                )
                src_m = tensor_to_flat(
                    self.compute_local_tensor_source(
                        ctx, flat_to_tensor(T_m, dim=d, symmetric=self.symmetric), grad_v
                    ),
                    symmetric=self.symmetric,
                )
                dsrc = (src_p - src_m) / (2.0 * step[..., None])
                Ke[:, :n_comp, j] += np.einsum("eqc,eq->ec", dsrc, ctx.jxw)

        return Ke, Re

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute DG0 element mass matrix ``vol_e * I_{n_comp}`` for transient tensor transport."""
        E, N, d = ctx.n_elem, ctx.n_nodes, ctx.spatial_dim
        n_comp = _n_tensor_components(d, self.symmetric)
        n_v = (N * d) if self.vel_field is not None else 0
        vol = np.sum(ctx.jxw, axis=1)
        Me = np.zeros((E, n_comp + n_v, n_comp + n_v), dtype=np.float64)
        for comp in range(n_comp):
            Me[:, comp, comp] = vol
        return Me

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute local element residual vector for volume tensor terms."""
        if ctx.grad_N is None:
            raise ValueError("TensorTransportVolumeForm requires volume gradients grad_N.")
        E, _Q, N, d = ctx.n_elem, ctx.n_qp, ctx.n_nodes, ctx.spatial_dim
        n_comp = _n_tensor_components(d, self.symmetric)
        n_v = (N * d) if self.vel_field is not None else 0
        T_flat = ctx.field_values[self.tensor_field]
        grad_v = ctx.field_gradients[self.vel_field] if self.vel_field is not None else None
        c, S_flat = self._eval_reaction_and_source(ctx)
        integrand = self._eval_local_integrand(ctx, T_flat, grad_v, c, S_flat)
        Re = np.zeros((E, n_comp + n_v), dtype=np.float64)
        Re[:, :n_comp] = np.einsum("eqc,eq->ec", integrand, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute local element Jacobian matrix for volume tensor terms."""
        Ke, _ = self.compute_element_system(ctx)
        return Ke


class TensorUpwindInterfaceForm(WeakForm):
    """Interior-facet upwind flux form for per-element (DG0) 2nd-order tensor transport.

    Evaluates the normal velocity ``alpha = v . n_L`` (with ``n_L`` pointing from
    ``L`` to ``R``) and applies the upwind numerical flux:

        F_hat = alpha_plus * T_L + alpha_minus * T_R

    contributing ``+int_F F_hat dGamma`` to ``L`` and ``-int_F F_hat dGamma`` to ``R``.
    """

    def __init__(
        self,
        tensor_field: str,
        domains: Sequence[TagIdentifier],
        vel_field: Optional[str] = None,
        symmetric: bool = False,
        name: str = "tensor_upwind_interface",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize interior-facet upwind flux form."""
        fields = (tensor_field,) if vel_field is None else (tensor_field, vel_field)
        super().__init__(
            name=name,
            fields=fields,
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
            is_interior_facet=True,
        )
        self.tensor_field = tensor_field
        self.vel_field = vel_field
        self.symmetric = bool(symmetric)

    def _eval_velocity(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Evaluate facet velocity from coupled ``vel_field`` or ``material_L``."""
        if self.vel_field is not None:
            return 0.5 * (ctx.field_values_L[self.vel_field] + ctx.field_values_R[self.vel_field])
        return _eval_material_velocity(
            ctx.material_L,
            ctx.n_facets,
            ctx.n_qp,
            ctx.spatial_dim,
            ctx.field_values_L,
            ctx.coords,
            ctx.time,
        )

    def compute_element_system(
        self, ctx: FacetEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute interior-facet upwind residual and exact Jacobian over ``(L, R)`` DOFs."""
        F, _Q, d = ctx.n_facets, ctx.n_qp, ctx.spatial_dim
        n_comp = _n_tensor_components(d, self.symmetric)
        n_L = ctx.n_dofs_L
        n_R = ctx.n_dofs_R
        n_tot = n_L + n_R

        T_L = ctx.field_values_L[self.tensor_field]  # (F, Q, C)
        T_R = ctx.field_values_R[self.tensor_field]  # (F, Q, C)
        v = self._eval_velocity(ctx)  # (F, Q, d)

        alpha = np.einsum("fqd,fqd->fq", v, ctx.normals)  # (F, Q)
        alpha_p = np.maximum(alpha, 0.0)
        alpha_m = np.minimum(alpha, 0.0)

        flux = alpha_p[..., None] * T_L + alpha_m[..., None] * T_R  # (F, Q, C)
        flux_int = np.einsum("fqc,fq->fc", flux, ctx.jxw)

        Re = np.zeros((F, n_tot), dtype=np.float64)
        Re[:, :n_comp] = flux_int
        Re[:, n_L : n_L + n_comp] = -flux_int

        Ke = np.zeros((F, n_tot, n_tot), dtype=np.float64)
        int_ap = np.einsum("fq,fq->f", alpha_p, ctx.jxw)
        int_am = np.einsum("fq,fq->f", alpha_m, ctx.jxw)
        for comp in range(n_comp):
            Ke[:, comp, comp] = int_ap
            Ke[:, comp, n_L + comp] = int_am
            Ke[:, n_L + comp, comp] = -int_ap
            Ke[:, n_L + comp, n_L + comp] = -int_am

        # Exact derivative w.r.t. coupled velocity DOFs on L and R
        if self.vel_field is not None:
            T_upw = np.where((alpha >= 0.0)[..., None], T_L, T_R)  # (F, Q, C)
            assert ctx.N_R is not None
            # d(flux)/dv_L_ak = 0.5 * N_L_a * n_k * T_upw
            d_L = 0.5 * np.einsum("fqa,fqk,fqc,fq->fcak", ctx.N_L, ctx.normals, T_upw, ctx.jxw)
            d_R = 0.5 * np.einsum("fqa,fqk,fqc,fq->fcak", ctx.N_R, ctx.normals, T_upw, ctx.jxw)
            n_v_L = ctx.n_nodes_L * d
            n_v_R = ctx.n_nodes_R * d
            d_L_flat = d_L.reshape(F, n_comp, n_v_L)
            d_R_flat = d_R.reshape(F, n_comp, n_v_R)
            Ke[:, :n_comp, n_comp:n_L] = d_L_flat
            Ke[:, :n_comp, n_L + n_comp :] = d_R_flat
            Ke[:, n_L : n_L + n_comp, n_comp:n_L] = -d_L_flat
            Ke[:, n_L : n_L + n_comp, n_L + n_comp :] = -d_R_flat

        return Ke, Re

    def compute_element_residual(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Compute interior-facet upwind residual vector."""
        _, Re = self.compute_element_system(ctx)
        return Re

    def compute_element_jacobian(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Compute interior-facet upwind Jacobian matrix."""
        Ke, _ = self.compute_element_system(ctx)
        return Ke


class TensorBoundaryFluxForm(WeakForm):
    """Domain-boundary upwind inflow/outflow flux form for per-element (DG0) tensors.

    On inflow portions (``v . n < 0``), prescribes ``T_inflow``; on outflow
    portions (``v . n >= 0``), uses the interior element trace ``T_L``:

        R_L = int_{Gamma} (alpha_plus * T_L + alpha_minus * T_inflow) dGamma
    """

    def __init__(
        self,
        tensor_field: str,
        domains: Sequence[TagIdentifier],
        volume_domains: Optional[Sequence[TagIdentifier]] = None,
        vel_field: Optional[str] = None,
        inflow_value: Optional[TensorSourceValue] = 0.0,
        symmetric: bool = False,
        name: str = "tensor_boundary_flux",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize domain-boundary inflow/outflow facet form."""
        fields = (tensor_field,) if vel_field is None else (tensor_field, vel_field)
        super().__init__(
            name=name,
            fields=fields,
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(inflow_value is None),
            is_boundary_facet=True,
            volume_domains=volume_domains,
        )
        self.tensor_field = tensor_field
        self.vel_field = vel_field
        self.inflow_value = inflow_value
        self.symmetric = bool(symmetric)

    def _eval_velocity(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Evaluate boundary facet velocity from coupled ``vel_field`` or ``material_L``."""
        if self.vel_field is not None:
            return ctx.field_values_L[self.vel_field]
        return _eval_material_velocity(
            ctx.material_L,
            ctx.n_facets,
            ctx.n_qp,
            ctx.spatial_dim,
            ctx.field_values_L,
            ctx.coords,
            ctx.time,
        )

    def _eval_inflow_tensor(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Evaluate prescribed inflow tensor ``(F, Q, C)``."""
        if self.inflow_value is not None:
            raw = self.inflow_value
        else:
            key = "inflow" if ctx.material_L.has("inflow") else "T_in"
            raw = ctx.material_L.properties[key]
        return _normalize_tensor_value(
            raw, ctx.n_facets, ctx.n_qp, ctx.spatial_dim, self.symmetric, ctx.coords, ctx.time
        )

    def compute_element_system(
        self, ctx: FacetEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute boundary-facet upwind residual and exact Jacobian."""
        F, _Q, d = ctx.n_facets, ctx.n_qp, ctx.spatial_dim
        n_comp = _n_tensor_components(d, self.symmetric)
        n_L = ctx.n_dofs_L

        T_L = ctx.field_values_L[self.tensor_field]  # (F, Q, C)
        T_in = self._eval_inflow_tensor(ctx)  # (F, Q, C)
        v = self._eval_velocity(ctx)  # (F, Q, d)

        alpha = np.einsum("fqd,fqd->fq", v, ctx.normals)  # (F, Q)
        alpha_p = np.maximum(alpha, 0.0)
        alpha_m = np.minimum(alpha, 0.0)

        flux = alpha_p[..., None] * T_L + alpha_m[..., None] * T_in
        Re = np.zeros((F, n_L), dtype=np.float64)
        Re[:, :n_comp] = np.einsum("fqc,fq->fc", flux, ctx.jxw)

        Ke = np.zeros((F, n_L, n_L), dtype=np.float64)
        int_ap = np.einsum("fq,fq->f", alpha_p, ctx.jxw)
        for comp in range(n_comp):
            Ke[:, comp, comp] = int_ap

        if self.vel_field is not None:
            T_upw = np.where((alpha >= 0.0)[..., None], T_L, T_in)
            n_v_L = ctx.n_nodes_L * d
            d_L = np.einsum("fqa,fqk,fqc,fq->fcak", ctx.N_L, ctx.normals, T_upw, ctx.jxw)
            Ke[:, :n_comp, n_comp:] = d_L.reshape(F, n_comp, n_v_L)

        return Ke, Re

    def compute_element_residual(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Compute boundary-facet upwind residual vector."""
        _, Re = self.compute_element_system(ctx)
        return Re

    def compute_element_jacobian(self, ctx: FacetEvalContext) -> NDArray[np.float64]:
        """Compute boundary-facet upwind Jacobian matrix."""
        Ke, _ = self.compute_element_system(ctx)
        return Ke


def create_tensor_transport_forms(
    tensor_field: str,
    domains: Sequence[TagIdentifier],
    boundary_inflows: Optional[dict[TagIdentifier, TensorSourceValue]] = None,
    outflow_boundaries: Sequence[TagIdentifier] = (),
    vel_field: Optional[str] = None,
    conservative: bool = True,
    objective_rate: ObjectiveRate = "none",
    symmetric: bool = False,
    source: Optional[TensorSourceValue] = None,
    reaction: Optional[float] = None,
    quadrature_order: Optional[int] = None,
) -> List[WeakForm]:
    """Build the volume, interior-facet, and boundary-facet weak forms for DG0 tensor transport."""
    forms: List[WeakForm] = [
        TensorTransportVolumeForm(
            tensor_field=tensor_field,
            domains=domains,
            vel_field=vel_field,
            conservative=conservative,
            objective_rate=objective_rate,
            symmetric=symmetric,
            source=source,
            reaction=reaction,
            quadrature_order=quadrature_order,
        ),
        TensorUpwindInterfaceForm(
            tensor_field=tensor_field,
            domains=domains,
            vel_field=vel_field,
            symmetric=symmetric,
            quadrature_order=quadrature_order,
        ),
    ]
    if boundary_inflows:
        for btag, val in boundary_inflows.items():
            forms.append(
                TensorBoundaryFluxForm(
                    tensor_field=tensor_field,
                    domains=(btag,),
                    volume_domains=domains,
                    vel_field=vel_field,
                    inflow_value=val,
                    symmetric=symmetric,
                    name=f"tensor_bc_{btag}",
                    quadrature_order=quadrature_order,
                )
            )
    if outflow_boundaries:
        forms.append(
            TensorBoundaryFluxForm(
                tensor_field=tensor_field,
                domains=outflow_boundaries,
                volume_domains=domains,
                vel_field=vel_field,
                inflow_value=0.0,
                symmetric=symmetric,
                name="tensor_outflow_bc",
                quadrature_order=quadrature_order,
            )
        )
    return forms
