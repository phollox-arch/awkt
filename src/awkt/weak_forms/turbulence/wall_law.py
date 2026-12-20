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

"""Reichardt smooth all-y+ law-of-the-wall boundary traction weak form."""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm
from awkt.weak_forms.turbulence.common import _eval_molecular_rho_mu

def _solve_reichardt_friction_vel(
    u_tang: NDArray[np.float64],
    y_wall: float,
    nu: NDArray[np.float64],
    kappa: float = 0.41,
) -> NDArray[np.float64]:
    """Solve ``u_tang = u_tau * u+(u_tau * y_wall / nu)`` via Reichardt's smooth wall law."""
    # Start from laminar viscous sublayer estimate or log-law estimate
    u_tau = np.sqrt(np.maximum(nu * u_tang / max(y_wall, 1e-9), 1e-20))
    for _ in range(6):
        y_p = np.maximum(u_tau * y_wall / np.maximum(nu, 1e-16), 1e-12)
        e1 = np.exp(-y_p / 11.0)
        e2 = np.exp(-y_p / 3.0)
        u_plus = (1.0 / kappa) * np.log1p(kappa * y_p) + 7.8 * (1.0 - e1 - (y_p / 11.0) * e2)
        du_dy = 1.0 / (1.0 + kappa * y_p) + 7.8 * (e1 / 11.0 - (1.0 / 11.0) * e2 * (1.0 - y_p / 3.0))
        f = u_tau * u_plus - u_tang
        df = u_plus + y_p * du_dy
        u_tau = np.maximum(u_tau - f / np.maximum(df, 1e-12), 1e-12)
    return u_tau


class TurbulentWallLawBCForm(WeakForm):
    """Tangential wall-shear traction boundary form using Reichardt's smooth law of the wall.

    Adds boundary resistance ``int_Gamma rho * u_tau^2 * (v_t / |v_t|) . w dGamma``
    on wall patches for coarse boundary-layer meshes that do not resolve ``y+ ~ 1``.
    Optional ``normal_penalty`` weakly enforces impermeability ``v . n = 0``.
    """

    def __init__(
        self,
        vel_field: str = "v",
        domains: Sequence[TagIdentifier] = (),
        y_wall: float = 1e-3,
        rho: Optional[float] = None,
        mu: Optional[float] = None,
        kappa: float = 0.41,
        normal_penalty: float = 0.0,
        u_reg: float = 1e-8,
        wall_velocity: Optional[Union[Sequence[float], Callable[..., NDArray[np.float64]]]] = None,
        name: str = "turbulent_wall_law_bc",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize smooth wall-function traction boundary weak form.

        Args:
            wall_velocity: Optional moving/rotating wall velocity vector ``(d,)`` or
                callable ``fn(coords[, time]) -> (..., d)``. When provided, wall shear
                and impermeability act on the relative velocity ``v - v_wall``.
        """
        super().__init__(
            name=name,
            fields=(vel_field,),
            domains=domains,
            is_boundary=True,
            quadrature_order=quadrature_order,
            requires_material=(rho is None or mu is None),
        )
        self.vel_field = vel_field
        self.y_wall = float(y_wall)
        self.rho = float(rho) if rho is not None else None
        self.mu = float(mu) if mu is not None else None
        self.kappa = float(kappa)
        self.normal_penalty = float(normal_penalty)
        self.u_reg = float(u_reg)
        self.wall_velocity = wall_velocity

    def _eval_wall_velocity(self, ctx: ElementEvalContext) -> Optional[NDArray[np.float64]]:
        """Evaluate optional wall velocity ``(E, Q, d)`` at boundary quadrature points."""
        if self.wall_velocity is None:
            return None
        if callable(self.wall_velocity):
            try:
                vw = self.wall_velocity(ctx.coords, ctx.time)
            except TypeError:
                vw = self.wall_velocity(ctx.coords)
            vw_arr = np.asarray(vw, dtype=np.float64)
            return np.broadcast_to(vw_arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim))
        vw_arr = np.asarray(self.wall_velocity, dtype=np.float64)
        return np.broadcast_to(vw_arr, (ctx.n_elem, ctx.n_qp, ctx.spatial_dim))

    def _assemble_bc(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble wall shear residual and finite-difference-consistent tangent."""
        if ctx.normals is None:
            raise ValueError("TurbulentWallLawBCForm requires boundary element normals.")
        v = ctx.field_values[self.vel_field]  # (E, Q, d)
        n = ctx.normals
        d = ctx.spatial_dim
        rho, mu = _eval_molecular_rho_mu(ctx, self.rho, self.mu)
        nu = mu / np.maximum(rho, 1e-16)
        v_wall = self._eval_wall_velocity(ctx)

        def _traction(v_loc: NDArray[np.float64]) -> NDArray[np.float64]:
            """Evaluate opposing tangential wall shear + optional normal impermeability penalty."""
            v_rel = v_loc - v_wall if v_wall is not None else v_loc
            vn = np.einsum("eqi,eqi->eq", v_rel, n)
            v_tang = v_rel - vn[..., None] * n
            u_tang_sq = np.sum(v_tang * v_tang, axis=-1) + self.u_reg * self.u_reg
            u_tang = np.sqrt(u_tang_sq)
            u_tau = _solve_reichardt_friction_vel(u_tang, self.y_wall, nu, kappa=self.kappa)
            # Wall shear vector opposing tangential relative flow: rho * u_tau^2 * (v_tang / u_tang)
            tau_vec = (rho * (u_tau * u_tau) / u_tang)[..., None] * v_tang
            if self.normal_penalty != 0.0:
                tau_vec = tau_vec + (self.normal_penalty * vn)[..., None] * n
            return tau_vec

        E, _Q, N = ctx.n_elem, ctx.n_qp, ctx.n_nodes
        trac = _traction(v)
        Re = np.einsum("qa,eqi,eq->eai", ctx.N, trac, ctx.jxw).reshape(E, N * d)
        Ke = None
        if compute_jacobian:
            dtrac_dv = np.zeros((E, _Q, d, d), dtype=np.float64)
            eps_fd = 1e-7 * max(float(np.max(np.abs(v))), 1.0)
            for j in range(d):
                dv = np.zeros_like(v)
                dv[..., j] = eps_fd
                dtrac_dv[..., j] = (_traction(v + dv) - _traction(v - dv)) / (2.0 * eps_fd)
            Ke = np.einsum("qa,eqij,qb,eq->eaibj", ctx.N, dtrac_dv, ctx.N, ctx.jxw).reshape(E, N * d, N * d)
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` for turbulent wall-law traction BC."""
        Ke, Re = self._assemble_bc(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return boundary residual for turbulent wall-law traction BC."""
        _, Re = self._assemble_bc(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Return boundary Jacobian for turbulent wall-law traction BC."""
        Ke, _ = self._assemble_bc(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke


