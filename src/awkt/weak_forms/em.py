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

"""Electromagnetics and microwave RF weak forms (electrostatics, Joule heating, 2D/3D magnetostatics, RF Maxwell)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm, project_element_qp_to_nodes

if TYPE_CHECKING:
    from awkt.dof.dof_manager import DOFManager
    from awkt.materials.material_db import MaterialDB
    from awkt.mesh.geometry import Geometry

EPS0: float = 8.8541878128e-12  # F / m
MU0: float = 4.0e-7 * np.pi  # H / m
C0: float = 299792458.0  # m / s


class ElectrostaticsForm(WeakForm):
    """Electrostatic Gauss law weak form: ``-div(epsilon * grad V) = rho_e``.

    Material properties queried from ``MaterialDB``:
        - ``epsilon`` (or ``permittivity``, default ``EPS0``): electric permittivity [F/m]
        - ``rho_e`` (or ``charge_density``, default 0.0): space charge density [C/m^3]
    """

    def __init__(
        self,
        field_name: str = "V",
        domains: Sequence[TagIdentifier] = (),
        epsilon: Optional[float] = None,
        name: str = "electrostatics",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize electrostatic scalar potential weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.field_name = field_name
        self.epsilon = float(epsilon) if epsilon is not None else None

    def _eval_eps_and_rhoe(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate permittivity ``epsilon`` and free charge density ``rho_e``."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        if self.epsilon is not None:
            eps = np.full((ctx.n_elem, ctx.n_qp), self.epsilon, dtype=np.float64)
        elif ctx.material.has("epsilon"):
            eps = ctx.material.evaluate("epsilon", **kw)
        else:
            eps = ctx.material.evaluate("permittivity", **kw, default=EPS0)

        if ctx.material.has("rho_e"):
            rho_e = ctx.material.evaluate("rho_e", **kw)
        else:
            rho_e = ctx.material.evaluate("charge_density", **kw, default=0.0)
        return eps, rho_e

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute electrostatic residual ``int (epsilon grad V . grad N_a - rho_e N_a) dOmega``."""
        if ctx.grad_N is None:
            raise ValueError("ElectrostaticsForm requires volume gradients grad_N.")
        grad_V = ctx.field_gradients[self.field_name]
        eps, rho_e = self._eval_eps_and_rhoe(ctx)
        r_int = np.einsum("eq,eqad,eqd,eq->ea", eps, ctx.grad_N, grad_V, ctx.jxw)
        r_src = np.einsum("qa,eq,eq->ea", ctx.N, rho_e, ctx.jxw)
        return r_int - r_src

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute electrostatic stiffness matrix ``int epsilon grad N_a . grad N_b dOmega``."""
        if ctx.grad_N is None:
            raise ValueError("ElectrostaticsForm requires volume gradients grad_N.")
        eps, _ = self._eval_eps_and_rhoe(ctx)
        return np.einsum("eq,eqad,eqbd,eq->eab", eps, ctx.grad_N, ctx.grad_N, ctx.jxw)


class JouleHeatingForm(WeakForm):
    """Coupled DC electrical conduction + resistive Joule heating on ``(volt_field, temp_field)``.

    Assembles:
        - Charge conservation: ``-div(sigma(T) * grad V) = 0``
        - Thermal volumetric Joule source added to ``temp_field``: ``Q_joule = sigma(T) * |grad V|^2``

    Stack additively alongside ``DiffusionForm(temp_field)`` or
    ``ConvectionDiffusionForm(temp_field)`` in ``Assembler``.

    Material properties queried from ``MaterialDB``:
        - ``sigma_e`` (or ``electrical_conductivity``, default 1.0): electrical conductivity [S/m]
    """

    def __init__(
        self,
        volt_field: str = "V",
        temp_field: str = "T",
        domains: Sequence[TagIdentifier] = (),
        sigma_e: Optional[float] = None,
        couple_temperature: bool = True,
        name: str = "joule_heating",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize coupled Joule heating weak form."""
        super().__init__(
            name=name,
            fields=(volt_field, temp_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=(sigma_e is None),
        )
        self.volt_field = volt_field
        self.temp_field = temp_field
        self.sigma_e = float(sigma_e) if sigma_e is not None else None
        self.couple_temperature = bool(couple_temperature)

    def _eval_sigma(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(sigma_e, d_sigma_dT)`` at quadrature points."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        if self.sigma_e is not None:
            sig = np.full((ctx.n_elem, ctx.n_qp), self.sigma_e, dtype=np.float64)
            return sig, np.zeros_like(sig)
        key = "sigma_e" if ctx.material.has("sigma_e") else "electrical_conductivity"
        sig = ctx.material.evaluate(key, **kw)
        if ctx.material.is_field_dependent(key):
            dsig = ctx.material.evaluate_derivative(key, wrt_field=self.temp_field, **kw)
        else:
            dsig = np.zeros_like(sig)
        return sig, dsig

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Assemble ``[R_V, R_T_joule]`` element residual."""
        if ctx.grad_N is None:
            raise ValueError("JouleHeatingForm requires volume gradients grad_N.")
        E, N = ctx.n_elem, ctx.n_nodes
        grad_V = ctx.field_gradients[self.volt_field]
        sig, _ = self._eval_sigma(ctx)

        R_V = np.einsum("eq,eqad,eqd,eq->ea", sig, ctx.grad_N, grad_V, ctx.jxw)
        Re = np.zeros((E, 2 * N), dtype=np.float64)
        Re[:, :N] = R_V
        if self.couple_temperature:
            q_joule = sig * np.sum(grad_V * grad_V, axis=-1)
            Re[:, N:] = -np.einsum("qa,eq,eq->ea", ctx.N, q_joule, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Assemble coupled tangent ``[[K_VV, K_VT], [K_TV, K_TT]]``."""
        if ctx.grad_N is None:
            raise ValueError("JouleHeatingForm requires volume gradients grad_N.")
        E, N = ctx.n_elem, ctx.n_nodes
        grad_V = ctx.field_gradients[self.volt_field]
        sig, dsig = self._eval_sigma(ctx)

        Ke = np.zeros((E, 2 * N, 2 * N), dtype=np.float64)
        Ke[:, :N, :N] = np.einsum("eq,eqad,eqbd,eq->eab", sig, ctx.grad_N, ctx.grad_N, ctx.jxw)
        has_dsig = np.any(dsig != 0.0)
        if has_dsig:
            Ke[:, :N, N:] = np.einsum("eq,eqad,eqd,qb,eq->eab", dsig, ctx.grad_N, grad_V, ctx.N, ctx.jxw)
        if self.couple_temperature:
            Ke[:, N:, :N] = -2.0 * np.einsum(
                "qa,eq,eqbd,eqd,eq->eab", ctx.N, sig, ctx.grad_N, grad_V, ctx.jxw
            )
            if has_dsig:
                grad_V_sq = np.sum(grad_V * grad_V, axis=-1)
                Ke[:, N:, N:] = -np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, dsig * grad_V_sq, ctx.jxw)
        return Ke


class Magnetostatics2DForm(WeakForm):
    """2D planar magnetostatics weak form in out-of-plane vector potential ``A_z``:

        -div(nu(|B|) * grad A_z) = J_z + (curl M)_z

    where ``B = (dA_z/dy, -dA_z/dx)`` and ``nu = 1 / mu`` is magnetic reluctivity
    (supports linear ``mu``, nonlinear ``nu(|B|)`` saturation, coils ``J_z``, and
    permanent magnet remanence ``M = (M_x, M_y)``).
    """

    def __init__(
        self,
        field_name: str = "Az",
        domains: Sequence[TagIdentifier] = (),
        mu_r: Optional[float] = None,
        reluctivity_fn: Optional[
            Callable[[NDArray[np.float64], ElementEvalContext], Tuple[NDArray[np.float64], NDArray[np.float64]]]
        ] = None,
        name: str = "magnetostatics_2d",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize 2D planar magnetostatics weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.field_name = field_name
        self.mu_r = float(mu_r) if mu_r is not None else None
        self.reluctivity_fn = reluctivity_fn

    def _eval_props(
        self, ctx: ElementEvalContext, B_sq: NDArray[np.float64]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(nu, dnu_dBsq, J_z, M_vec)`` at quadrature points."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        if self.reluctivity_fn is not None:
            B_mag = np.sqrt(np.maximum(B_sq, 1e-24))
            nu, dnu_dB = self.reluctivity_fn(B_mag, ctx)
            dnu_dBsq = 0.5 * dnu_dB / B_mag
        elif self.mu_r is not None:
            nu = np.full((ctx.n_elem, ctx.n_qp), 1.0 / (self.mu_r * MU0), dtype=np.float64)
            dnu_dBsq = np.zeros_like(nu)
        elif ctx.material.has("nu_mag"):
            nu = ctx.material.evaluate("nu_mag", **kw)
            dnu_dBsq = np.zeros_like(nu)
        elif ctx.material.has("mu_r"):
            nu = 1.0 / (ctx.material.evaluate("mu_r", **kw) * MU0)
            dnu_dBsq = np.zeros_like(nu)
        elif ctx.material.has("mu_mag"):
            nu = 1.0 / ctx.material.evaluate("mu_mag", **kw)
            dnu_dBsq = np.zeros_like(nu)
        else:
            nu = np.full((ctx.n_elem, ctx.n_qp), 1.0 / MU0, dtype=np.float64)
            dnu_dBsq = np.zeros_like(nu)

        J_z = ctx.material.evaluate("J_z", **kw, default=0.0)
        if ctx.material.has("M"):
            M_vec = ctx.material.evaluate("M", **kw)
        elif ctx.material.has("remanence"):
            M_vec = ctx.material.evaluate("remanence", **kw)
        else:
            M_vec = np.zeros((ctx.n_elem, ctx.n_qp, 2), dtype=np.float64)
        return nu, dnu_dBsq, J_z, M_vec

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute residual ``int [nu grad(Az).grad(N_a) - J_z N_a - (M_x dN_a/dy - M_y dN_a/dx)] dOmega``."""
        if ctx.grad_N is None or ctx.spatial_dim != 2:
            raise ValueError("Magnetostatics2DForm requires 2D volume gradients grad_N.")
        grad_Az = ctx.field_gradients[self.field_name]
        B_sq = np.sum(grad_Az * grad_Az, axis=-1)
        nu, _dnu_dBsq, J_z, M_vec = self._eval_props(ctx, B_sq)

        r_int = np.einsum("eq,eqad,eqd,eq->ea", nu, ctx.grad_N, grad_Az, ctx.jxw)
        r_j = np.einsum("qa,eq,eq->ea", ctx.N, J_z, ctx.jxw)
        # int M . curl(N_a z_hat) dOmega = int (M_x dN_a/dy - M_y dN_a/dx) dOmega
        r_m = np.einsum("eq,eqa,eq->ea", M_vec[:, :, 0], ctx.grad_N[:, :, :, 1], ctx.jxw) - np.einsum(
            "eq,eqa,eq->ea", M_vec[:, :, 1], ctx.grad_N[:, :, :, 0], ctx.jxw
        )
        return r_int - r_j - r_m

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute exact Newton tangent including nonlinear B-H saturation sensitivity."""
        if ctx.grad_N is None or ctx.spatial_dim != 2:
            raise ValueError("Magnetostatics2DForm requires 2D volume gradients grad_N.")
        grad_Az = ctx.field_gradients[self.field_name]
        B_sq = np.sum(grad_Az * grad_Az, axis=-1)
        nu, dnu_dBsq, _J_z, _M = self._eval_props(ctx, B_sq)

        Ke = np.einsum("eq,eqad,eqbd,eq->eab", nu, ctx.grad_N, ctx.grad_N, ctx.jxw)
        if np.any(dnu_dBsq != 0.0):
            g_dot_gN = np.einsum("eqd,eqad->eqa", grad_Az, ctx.grad_N)
            Ke += np.einsum("eq,eqa,eqb,eq->eab", 2.0 * dnu_dBsq, g_dot_gN, g_dot_gN, ctx.jxw)
        return Ke


def compute_magnetic_field_2d(
    geometry: "Geometry",
    dof_manager: "DOFManager",
    solution: NDArray[np.float64],
    field_name: str = "Az",
    domains: Optional[Sequence[TagIdentifier]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Recover L2-projected nodal magnetic flux density ``B = (dAz/dy, -dAz/dx)`` and ``|B|``."""
    from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
    from awkt.mesh.quadrature import get_quadrature
    from awkt.mesh.reference_elements import get_reference_element

    if geometry.spatial_dim != 2:
        raise ValueError("compute_magnetic_field_2d requires a 2D mesh.")
    Az_nodal = dof_manager.extract_field(solution, field_name)
    lump = np.zeros(geometry.n_nodes, dtype=np.float64)
    B_acc = np.zeros((geometry.n_nodes, 2), dtype=np.float64)
    tag_filter = set(geometry.resolve_tags(domains, dim=2)) if domains else None

    for _bidx, blk in geometry.get_blocks_by_dim(2):
        ref = get_reference_element(blk.cell_type)
        quad = get_quadrature(blk.cell_type, max(ref.default_quadrature_order, 2 * ref.polynomial_order))
        N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
        dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
        w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

        for tag_id in np.unique(blk.physical_tags):
            if tag_filter is not None and int(tag_id) not in tag_filter:
                continue
            eids = np.flatnonzero(blk.physical_tags == tag_id)
            conn = np.ascontiguousarray(blk.connectivity[eids], dtype=np.int64)
            grad_N, jxw, _coords = compute_volume_kinematics_numba(geometry.coords, conn, N_ref, dN_ref, w_ref)
            grad_Az = np.einsum("ea,eqad->eqd", Az_nodal[conn], grad_N)
            B_qp = np.stack((grad_Az[:, :, 1], -grad_Az[:, :, 0]), axis=-1)
            w_ea, (B_ea,) = project_element_qp_to_nodes(N_ref, jxw, B_qp)
            np.add.at(lump, conn, w_ea)
            np.add.at(B_acc, conn, B_ea * w_ea[..., None])

    active = lump > 0.0
    B_nodal = np.zeros_like(B_acc)
    B_nodal[active] = B_acc[active] / lump[active, None]
    return {"B": B_nodal, "B_magnitude": np.linalg.norm(B_nodal, axis=1)}


class Magnetostatics3DForm(WeakForm):
    """3D H(curl) magnetostatics on Whitney edge DOFs ``Field.edge('A')``:

        curl(nu * curl A) + reg * A = J + curl(M)

    where ``B = curl A``. ``reg`` provides tree-free Coulomb-like gauge stabilization
    (e.g. ``1e-4 / MU0``) so the curl-curl system is SPD on 3D ``tet4`` meshes.
    """

    def __init__(
        self,
        field_name: str = "A",
        domains: Sequence[TagIdentifier] = (),
        mu_r: Optional[float] = None,
        gauge_regularization: float = 1e-4,
        name: str = "magnetostatics_3d",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize 3D H(curl) edge-element magnetostatics weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.field_name = field_name
        self.mu_r = float(mu_r) if mu_r is not None else None
        self.gauge_regularization = float(gauge_regularization)

    def _eval_props(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(nu, J_vec, M_vec)`` at 3D quadrature points."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        if self.mu_r is not None:
            nu = np.full((ctx.n_elem, ctx.n_qp), 1.0 / (self.mu_r * MU0), dtype=np.float64)
        elif ctx.material.has("mu_r"):
            nu = 1.0 / (ctx.material.evaluate("mu_r", **kw) * MU0)
        elif ctx.material.has("nu_mag"):
            nu = ctx.material.evaluate("nu_mag", **kw)
        else:
            nu = np.full((ctx.n_elem, ctx.n_qp), 1.0 / MU0, dtype=np.float64)

        J_vec = ctx.material.evaluate("J", **kw) if ctx.material.has("J") else np.zeros((ctx.n_elem, ctx.n_qp, 3))
        M_vec = ctx.material.evaluate("M", **kw) if ctx.material.has("M") else np.zeros((ctx.n_elem, ctx.n_qp, 3))
        return nu, J_vec, M_vec

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute H(curl) edge residual ``int [nu (curl A).(curl W) + reg A.W - J.W - M.(curl W)] dOmega``."""
        if ctx.edge_basis is None or ctx.edge_curl is None or self.field_name not in ctx.edge_basis:
            raise ValueError("Magnetostatics3DForm requires Field(..., location='edge').")
        W = ctx.edge_basis[self.field_name]  # (E, Q, n_e, 3)
        cW = ctx.edge_curl[self.field_name]  # (E, Q, n_e, 3)
        A = ctx.field_values[self.field_name]  # (E, Q, 3)
        curlA = ctx.field_gradients[self.field_name]  # (E, Q, 3)
        nu, J_vec, M_vec = self._eval_props(ctx)

        Re = np.einsum("eq,eqkd,eqd,eq->ek", nu, cW, curlA, ctx.jxw)
        if self.gauge_regularization != 0.0:
            reg = self.gauge_regularization / MU0
            Re += reg * np.einsum("eqkd,eqd,eq->ek", W, A, ctx.jxw)
        Re -= np.einsum("eqkd,eqd,eq->ek", W, J_vec, ctx.jxw)
        Re -= np.einsum("eqkd,eqd,eq->ek", cW, M_vec, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute H(curl) curl-curl + regularization stiffness matrix."""
        if ctx.edge_basis is None or ctx.edge_curl is None or self.field_name not in ctx.edge_basis:
            raise ValueError("Magnetostatics3DForm requires Field(..., location='edge').")
        W = ctx.edge_basis[self.field_name]
        cW = ctx.edge_curl[self.field_name]
        nu, _, _ = self._eval_props(ctx)
        Ke = np.einsum("eq,eqkd,eqld,eq->ekl", nu, cW, cW, ctx.jxw)
        if self.gauge_regularization != 0.0:
            reg = self.gauge_regularization / MU0
            Ke += reg * np.einsum("eqkd,eqld,eq->ekl", W, W, ctx.jxw)
        return Ke


class Waveguide2DForm(WeakForm):
    """2D scalar Helmholtz waveguide/cavity cutoff eigenmode & TM_z form on field ``E_z``:

        -div((1/mu_r) * grad E_z) - k0^2 * eps_r * E_z = 0

    Use with ``EigenSolver`` (computing cutoff wavenumbers ``k_c^2`` via ``K phi = lam M phi``)
    or with ``LinearStaticSolver`` at a driven frequency ``frequency``.
    """

    def __init__(
        self,
        field_name: str = "Ez",
        domains: Sequence[TagIdentifier] = (),
        frequency: float = 0.0,
        mu_r: Optional[float] = None,
        eps_r: Optional[float] = None,
        name: str = "waveguide_2d",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize 2D scalar Helmholtz TM_z waveguide weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.field_name = field_name
        self.frequency = float(frequency)
        self.mu_r = float(mu_r) if mu_r is not None else None
        self.eps_r = float(eps_r) if eps_r is not None else None

    def _eval_props(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(inv_mu_r, eps_r)`` at quadrature points."""
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        mu_r = (
            np.full((ctx.n_elem, ctx.n_qp), self.mu_r, dtype=np.float64)
            if self.mu_r is not None
            else ctx.material.evaluate("mu_r", **kw, default=1.0)
        )
        eps_r = (
            np.full((ctx.n_elem, ctx.n_qp), self.eps_r, dtype=np.float64)
            if self.eps_r is not None
            else ctx.material.evaluate("eps_r", **kw, default=1.0)
        )
        return 1.0 / mu_r, eps_r

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute 2D Helmholtz residual."""
        if ctx.grad_N is None:
            raise ValueError("Waveguide2DForm requires grad_N.")
        inv_mu_r, eps_r = self._eval_props(ctx)
        Ez = ctx.field_values[self.field_name]
        grad_Ez = ctx.field_gradients[self.field_name]
        k0_sq = (2.0 * np.pi * self.frequency / C0) ** 2
        Re = np.einsum("eq,eqad,eqd,eq->ea", inv_mu_r, ctx.grad_N, grad_Ez, ctx.jxw)
        if k0_sq != 0.0:
            Re -= k0_sq * np.einsum("qa,eq,eq,eq->ea", ctx.N, eps_r, Ez, ctx.jxw)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute 2D Helmholtz stiffness (or curl-curl operator when frequency=0 for EigenSolver)."""
        if ctx.grad_N is None:
            raise ValueError("Waveguide2DForm requires grad_N.")
        inv_mu_r, eps_r = self._eval_props(ctx)
        k0_sq = (2.0 * np.pi * self.frequency / C0) ** 2
        Ke = np.einsum("eq,eqad,eqbd,eq->eab", inv_mu_r, ctx.grad_N, ctx.grad_N, ctx.jxw)
        if k0_sq != 0.0:
            Ke -= k0_sq * np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, eps_r, ctx.jxw)
        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return permittivity-weighted mass matrix ``int eps_r N_a N_b dOmega`` for ``EigenSolver``."""
        _inv_mu, eps_r = self._eval_props(ctx)
        return np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, eps_r, ctx.jxw)


class MicrowaveFrequencyForm(WeakForm):
    """Frequency-domain RF / microwave Maxwell curl-curl form on H(curl) edges ``(E_re, E_im)``.

    Solves time-harmonic lossy Maxwell's equations (exp(+i omega t) convention):

        curl(mu_r^{-1} curl E) - k0^2 * (eps_r' - i * eps_eff'') E = -i * omega * mu_0 * J_imp

    with ``k0 = 2 * pi * frequency / c0`` and ``eps_eff'' = eps_r'' + sigma / (omega * eps_0)``,
    split into coupled real and imaginary ``Field.edge`` components ``(E_re, E_im)``.
    """

    def __init__(
        self,
        e_real_field: str = "E_re",
        e_imag_field: str = "E_im",
        domains: Sequence[TagIdentifier] = (),
        frequency: float = 2.45e9,
        mu_r: Optional[float] = None,
        eps_r: Optional[float] = None,
        eps_imag: float = 0.0,
        sigma_e: float = 0.0,
        name: str = "microwave_rf",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize frequency-domain H(curl) Maxwell form at ``frequency`` [Hz]."""
        super().__init__(
            name=name,
            fields=(e_real_field, e_imag_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.e_real_field = e_real_field
        self.e_imag_field = e_imag_field
        self.frequency = float(frequency)
        self.mu_r = float(mu_r) if mu_r is not None else None
        self.eps_r = float(eps_r) if eps_r is not None else None
        self.eps_imag = float(eps_imag)
        self.sigma_e = float(sigma_e)

    def _eval_rf_props(
        self, ctx: ElementEvalContext
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Evaluate ``(inv_mu_r, eps_real, eps_eff_imag, J_re, J_im)`` at quadrature points."""
        omega = 2.0 * np.pi * self.frequency
        kw = dict(n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time)
        mu_r = (
            np.full((ctx.n_elem, ctx.n_qp), self.mu_r, dtype=np.float64)
            if self.mu_r is not None
            else ctx.material.evaluate("mu_r", **kw, default=1.0)
        )
        eps_r = (
            np.full((ctx.n_elem, ctx.n_qp), self.eps_r, dtype=np.float64)
            if self.eps_r is not None
            else ctx.material.evaluate("eps_r", **kw, default=1.0)
        )
        eps_im = ctx.material.evaluate("eps_imag", **kw, default=self.eps_imag)
        sig = ctx.material.evaluate("sigma_e", **kw, default=self.sigma_e)
        eps_eff_im = eps_im + (sig / max(omega * EPS0, 1e-30))

        d = ctx.spatial_dim
        J_re = ctx.material.evaluate("J_re", **kw) if ctx.material.has("J_re") else np.zeros((ctx.n_elem, ctx.n_qp, d))
        J_im = ctx.material.evaluate("J_im", **kw) if ctx.material.has("J_im") else np.zeros((ctx.n_elem, ctx.n_qp, d))
        return 1.0 / mu_r, eps_r, eps_eff_im, J_re, J_im

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Assemble coupled real/imaginary H(curl) RF residual ``[R_re, R_im]``."""
        if ctx.edge_basis is None or ctx.edge_curl is None:
            raise ValueError("MicrowaveFrequencyForm requires Field.edge components.")
        W = ctx.edge_basis[self.e_real_field]  # (E, Q, n_e, d)
        cW = ctx.edge_curl[self.e_real_field]  # (E, Q, n_e, 3) or (E, Q, n_e)
        Er = ctx.field_values[self.e_real_field]
        Ei = ctx.field_values[self.e_imag_field]
        cEr = ctx.field_gradients[self.e_real_field]
        cEi = ctx.field_gradients[self.e_imag_field]

        inv_mu, eps_r, eps_im, J_re, J_im = self._eval_rf_props(ctx)
        omega = 2.0 * np.pi * self.frequency
        k0_sq = (omega / C0) ** 2
        n_e = W.shape[2]

        if cW.ndim == 3:  # 2D TE
            curl_term_r = np.einsum("eq,eqk,eq->ek", inv_mu, cW, cEr, ctx.jxw)
            curl_term_i = np.einsum("eq,eqk,eq->ek", inv_mu, cW, cEi, ctx.jxw)
        else:
            curl_term_r = np.einsum("eq,eqkd,eqd,eq->ek", inv_mu, cW, cEr, ctx.jxw)
            curl_term_i = np.einsum("eq,eqkd,eqd,eq->ek", inv_mu, cW, cEi, ctx.jxw)

        R_re = curl_term_r - k0_sq * np.einsum("eq,eqkd,eqd,eq->ek", eps_r, W, Er, ctx.jxw)
        R_re -= k0_sq * np.einsum("eq,eqkd,eqd,eq->ek", eps_im, W, Ei, ctx.jxw)
        R_re -= omega * MU0 * np.einsum("eqkd,eqd,eq->ek", W, J_im, ctx.jxw)

        R_im = curl_term_i - k0_sq * np.einsum("eq,eqkd,eqd,eq->ek", eps_r, W, Ei, ctx.jxw)
        R_im += k0_sq * np.einsum("eq,eqkd,eqd,eq->ek", eps_im, W, Er, ctx.jxw)
        R_im += omega * MU0 * np.einsum("eqkd,eqd,eq->ek", W, J_re, ctx.jxw)

        Re = np.empty((ctx.n_elem, 2 * n_e), dtype=np.float64)
        Re[:, :n_e] = R_re
        Re[:, n_e:] = R_im
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Assemble coupled 2x2 real-imaginary block RF curl-curl Jacobian."""
        if ctx.edge_basis is None or ctx.edge_curl is None:
            raise ValueError("MicrowaveFrequencyForm requires Field.edge components.")
        W = ctx.edge_basis[self.e_real_field]
        cW = ctx.edge_curl[self.e_real_field]
        inv_mu, eps_r, eps_im, _Jr, _Ji = self._eval_rf_props(ctx)
        k0_sq = (2.0 * np.pi * self.frequency / C0) ** 2
        n_e = W.shape[2]

        if cW.ndim == 3:
            K_cc = np.einsum("eq,eqk,eql,eq->ekl", inv_mu, cW, cW, ctx.jxw)
        else:
            K_cc = np.einsum("eq,eqkd,eqld,eq->ekl", inv_mu, cW, cW, ctx.jxw)
        M_re = k0_sq * np.einsum("eq,eqkd,eqld,eq->ekl", eps_r, W, W, ctx.jxw)
        M_im = k0_sq * np.einsum("eq,eqkd,eqld,eq->ekl", eps_im, W, W, ctx.jxw)

        Ke = np.zeros((ctx.n_elem, 2 * n_e, 2 * n_e), dtype=np.float64)
        diag = K_cc - M_re
        Ke[:, :n_e, :n_e] = diag
        Ke[:, n_e:, n_e:] = diag
        Ke[:, :n_e, n_e:] = -M_im
        Ke[:, n_e:, :n_e] = +M_im
        return Ke


class MicrowavePortBCForm(WeakForm):
    """First-order RF port / Silver-Muller absorbing boundary condition on ``(E_re, E_im)``:

        mu_r^{-1} (n x curl E)_tan = i * k_port * (E_tan - 2 * E_inc_tan)

    Absorbs outgoing waves when ``E_inc = 0`` and launches an incident tangential
    electric field ``E_inc = E_inc_re + i E_inc_im`` on excited waveguide ports.
    """

    def __init__(
        self,
        e_real_field: str = "E_re",
        e_imag_field: str = "E_im",
        domains: Sequence[TagIdentifier] = (),
        k_port: float = 1.0,
        e_inc_real: Optional[Union[Sequence[float], NDArray[np.float64], Callable]] = None,
        e_inc_imag: Optional[Union[Sequence[float], NDArray[np.float64], Callable]] = None,
        name: str = "microwave_port_bc",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize impedance/port RF boundary condition on H(curl) boundary facets."""
        super().__init__(
            name=name,
            fields=(e_real_field, e_imag_field),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=False,
        )
        self.e_real_field = e_real_field
        self.e_imag_field = e_imag_field
        self.k_port = float(k_port)
        self.e_inc_real = e_inc_real
        self.e_inc_imag = e_inc_imag

    def _eval_inc(
        self, spec: Optional[Union[Sequence[float], NDArray[np.float64], Callable]], ctx: ElementEvalContext
    ) -> NDArray[np.float64]:
        """Evaluate incident field vector at boundary quadrature points."""
        if spec is None:
            return np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)
        if callable(spec):
            arr = np.asarray(spec(ctx.coords, ctx.time), dtype=np.float64)
            return np.broadcast_to(arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim)).copy()
        arr = np.asarray(spec, dtype=np.float64)
        return np.broadcast_to(arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim)).copy()

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Integrate ``+i * k_port * (E_tan - 2 E_inc_tan) . W_tan`` over port facets."""
        if ctx.edge_basis is None or self.e_real_field not in ctx.edge_basis:
            raise ValueError("MicrowavePortBCForm requires Field.edge components.")
        W = ctx.edge_basis[self.e_real_field]  # (E, Q, n_fe, d)
        Er = ctx.field_values[self.e_real_field]
        Ei = ctx.field_values[self.e_imag_field]
        E_inc_r = self._eval_inc(self.e_inc_real, ctx)
        E_inc_i = self._eval_inc(self.e_inc_imag, ctx)
        n_fe = W.shape[2]
        kp = self.k_port

        # i * kp * [(Er - 2 E_inc_r) + i (Ei - 2 E_inc_i)] = -kp*(Ei - 2 E_inc_i) + i*kp*(Er - 2 E_inc_r)
        R_re = -kp * np.einsum("eqkd,eqd,eq->ek", W, Ei - 2.0 * E_inc_i, ctx.jxw)
        R_im = +kp * np.einsum("eqkd,eqd,eq->ek", W, Er - 2.0 * E_inc_r, ctx.jxw)
        Re = np.empty((ctx.n_elem, 2 * n_fe), dtype=np.float64)
        Re[:, :n_fe] = R_re
        Re[:, n_fe:] = R_im
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute port impedance skew coupling blocks ``[0, -M_p; +M_p, 0]``."""
        if ctx.edge_basis is None or self.e_real_field not in ctx.edge_basis:
            raise ValueError("MicrowavePortBCForm requires Field.edge components.")
        W = ctx.edge_basis[self.e_real_field]
        n_fe = W.shape[2]
        M_p = self.k_port * np.einsum("eqkd,eqld,eq->ekl", W, W, ctx.jxw)
        Ke = np.zeros((ctx.n_elem, 2 * n_fe, 2 * n_fe), dtype=np.float64)
        Ke[:, :n_fe, n_fe:] = -M_p
        Ke[:, n_fe:, :n_fe] = +M_p
        return Ke


def compute_microwave_heating(
    geometry: "Geometry",
    dof_manager: "DOFManager",
    solution: NDArray[np.float64],
    frequency: float,
    e_real_field: str = "E_re",
    e_imag_field: str = "E_im",
    material_db: Optional["MaterialDB"] = None,
    eps_imag: float = 0.0,
    sigma_e: float = 0.0,
    domains: Optional[Sequence[TagIdentifier]] = None,
    weak_form: Optional[Union[str, WeakForm]] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Recover L2-projected nodal electric field magnitude ``|E|`` and RF heating power ``Q_mw`` [W/m^3]."""
    from awkt.assembly.assembler import _compute_nedelec_basis
    from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
    from awkt.mesh.quadrature import get_quadrature
    from awkt.mesh.reference_elements import get_reference_element

    omega = 2.0 * np.pi * float(frequency)
    lump = np.zeros(geometry.n_nodes, dtype=np.float64)
    e2_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    q_acc = np.zeros(geometry.n_nodes, dtype=np.float64)
    tag_filter = set(geometry.resolve_tags(domains, dim=geometry.topological_dim)) if domains else None
    default_eim = float(eps_imag)
    default_sig = float(sigma_e)
    if isinstance(weak_form, MicrowaveFrequencyForm):
        if default_eim == 0.0 and weak_form.eps_imag is not None:
            default_eim = float(weak_form.eps_imag)
        if default_sig == 0.0 and weak_form.sigma_e is not None:
            default_sig = float(weak_form.sigma_e)
    wf_key: Union[str, WeakForm] = (
        weak_form if weak_form is not None else MicrowaveFrequencyForm(e_real_field, e_imag_field, frequency=frequency)
    )

    for blk_idx, blk in geometry.get_blocks_by_dim(geometry.topological_dim):
        ref = get_reference_element(blk.cell_type)
        quad = get_quadrature(blk.cell_type, max(ref.default_quadrature_order, 2 * ref.polynomial_order))
        N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
        dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
        w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

        for tag_id in np.unique(blk.physical_tags):
            tid = int(tag_id)
            if tag_filter is not None and tid not in tag_filter:
                continue
            eids = np.flatnonzero(blk.physical_tags == tid)
            conn = np.ascontiguousarray(blk.connectivity[eids], dtype=np.int64)
            grad_N, jxw, qp_coords = compute_volume_kinematics_numba(geometry.coords, conn, N_ref, dN_ref, w_ref)

            dofs_r, signs = dof_manager.resolve_edge_dofs_and_signs(
                e_real_field, conn, blk.cell_type, blk_idx=blk_idx, elem_ids=eids
            )
            dofs_i, _ = dof_manager.resolve_edge_dofs_and_signs(
                e_imag_field, conn, blk.cell_type, blk_idx=blk_idx, elem_ids=eids
            )
            W_e, _ = _compute_nedelec_basis(blk.cell_type, N_ref, grad_N, signs)
            Er = np.einsum("eqkd,ek->eqd", W_e, solution[dofs_r])
            Ei = np.einsum("eqkd,ek->eqd", W_e, solution[dofs_i])
            E_sq = np.sum(Er * Er, axis=-1) + np.sum(Ei * Ei, axis=-1)

            if material_db is not None:
                mat = material_db.resolve(tid, wf_key, geometry=geometry)
                eim = mat.evaluate("eps_imag", conn.shape[0], N_ref.shape[0], coords=qp_coords, default=default_eim)
                sig = mat.evaluate("sigma_e", conn.shape[0], N_ref.shape[0], coords=qp_coords, default=default_sig)
            else:
                eim = np.full_like(E_sq, default_eim)
                sig = np.full_like(E_sq, default_sig)

            q_mw = 0.5 * (omega * EPS0 * eim + sig) * E_sq
            w_ea, (e2_ea, q_ea) = project_element_qp_to_nodes(N_ref, jxw, E_sq, q_mw)
            np.add.at(lump, conn, w_ea)
            np.add.at(e2_acc, conn, e2_ea * w_ea)
            np.add.at(q_acc, conn, q_ea * w_ea)

    active = lump > 0.0
    E_mag = np.zeros(geometry.n_nodes, dtype=np.float64)
    Q_nodal = np.zeros(geometry.n_nodes, dtype=np.float64)
    E_mag[active] = np.sqrt(np.maximum(e2_acc[active] / lump[active], 0.0))
    Q_nodal[active] = np.maximum(q_acc[active] / lump[active], 0.0)
    return {"E_magnitude": E_mag, "Q_microwave": Q_nodal}
