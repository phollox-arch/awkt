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

"""Linear elasticity and monolithic coupled thermo-elasticity weak forms."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm


def _build_strain_displacement_B(
    grad_N: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build Voigt strain-displacement matrix B of shape ``(E, Q, n_voigt, n_nodes * dim)``.

    2D Voigt order: ``[eps_xx, eps_yy, gamma_xy]`` (3 components).
    3D Voigt order: ``[eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_xz]`` (6 components).
    """
    n_elem, n_qp, n_nodes, dim = grad_N.shape
    if dim == 2:
        B = np.zeros((n_elem, n_qp, 3, n_nodes * 2), dtype=np.float64)
        B[:, :, 0, 0::2] = grad_N[:, :, :, 0]
        B[:, :, 1, 1::2] = grad_N[:, :, :, 1]
        B[:, :, 2, 0::2] = grad_N[:, :, :, 1]
        B[:, :, 2, 1::2] = grad_N[:, :, :, 0]
        return B
    if dim == 3:
        B = np.zeros((n_elem, n_qp, 6, n_nodes * 3), dtype=np.float64)
        B[:, :, 0, 0::3] = grad_N[:, :, :, 0]
        B[:, :, 1, 1::3] = grad_N[:, :, :, 1]
        B[:, :, 2, 2::3] = grad_N[:, :, :, 2]
        B[:, :, 3, 0::3] = grad_N[:, :, :, 1]
        B[:, :, 3, 1::3] = grad_N[:, :, :, 0]
        B[:, :, 4, 1::3] = grad_N[:, :, :, 2]
        B[:, :, 4, 2::3] = grad_N[:, :, :, 1]
        B[:, :, 5, 0::3] = grad_N[:, :, :, 2]
        B[:, :, 5, 2::3] = grad_N[:, :, :, 0]
        return B
    raise ValueError(f"Elasticity supports 2D and 3D only, got spatial_dim={dim}.")


def _isotropic_elasticity_tensor(
    E: NDArray[np.float64],
    nu: NDArray[np.float64],
    dim: int,
    plane_stress: bool,
) -> NDArray[np.float64]:
    """Return Voigt constitutive tensor D of shape ``(E, Q, n_voigt, n_voigt)``."""
    n_elem, n_qp = E.shape
    if dim == 2:
        D = np.zeros((n_elem, n_qp, 3, 3), dtype=np.float64)
        if plane_stress:
            c = E / (1.0 - nu * nu)
            D[:, :, 0, 0] = c
            D[:, :, 1, 1] = c
            D[:, :, 0, 1] = c * nu
            D[:, :, 1, 0] = c * nu
            D[:, :, 2, 2] = c * 0.5 * (1.0 - nu)
        else:
            c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            D[:, :, 0, 0] = c * (1.0 - nu)
            D[:, :, 1, 1] = c * (1.0 - nu)
            D[:, :, 0, 1] = c * nu
            D[:, :, 1, 0] = c * nu
            D[:, :, 2, 2] = c * 0.5 * (1.0 - 2.0 * nu)
        return D
    if dim == 3:
        D = np.zeros((n_elem, n_qp, 6, 6), dtype=np.float64)
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        lam_plus_2mu = c * (1.0 - nu)
        lam = c * nu
        mu = 0.5 * E / (1.0 + nu)
        for i in range(3):
            D[:, :, i, i] = lam_plus_2mu
            for j in range(3):
                if i != j:
                    D[:, :, i, j] = lam
        D[:, :, 3, 3] = mu
        D[:, :, 4, 4] = mu
        D[:, :, 5, 5] = mu
        return D
    raise ValueError(f"Unsupported spatial_dim={dim} for elasticity.")


class LinearElasticityForm(WeakForm):
    """Small-strain isotropic linear elasticity weak form in 2D or 3D.

    Material properties queried from ``MaterialDB``:
        - ``E``: Young's modulus (may depend on fields such as temperature ``T``).
        - ``nu``: Poisson's ratio.
        - ``rho`` (optional, default 1.0): mass density for consistent mass matrix.
        - ``body_force`` (optional, default 0): vector ``(d,)`` body force per unit volume.
    """

    def __init__(
        self,
        field_name: str,
        domains: Sequence[TagIdentifier],
        name: str = "elasticity",
        plane_stress: bool = False,
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize small-strain isotropic linear elasticity weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.field_name = field_name
        self.plane_stress = bool(plane_stress)

    def _eval_D(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate Voigt elasticity tensor D from ``E`` and ``nu``."""
        E = ctx.material.evaluate(
            "E", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        nu = ctx.material.evaluate(
            "nu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        return _isotropic_elasticity_tensor(E, nu, dim=ctx.spatial_dim, plane_stress=self.plane_stress)

    def _eval_strain(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute Voigt engineering strain vector (with shear gamma_ij = u_{i,j} + u_{j,i})."""
        grad_u = ctx.field_gradients[self.field_name]  # (E, Q, d, d)
        dim = ctx.spatial_dim
        if dim == 2:
            eps = np.empty((ctx.n_elem, ctx.n_qp, 3), dtype=np.float64)
            eps[:, :, 0] = grad_u[:, :, 0, 0]
            eps[:, :, 1] = grad_u[:, :, 1, 1]
            eps[:, :, 2] = grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0]
            return eps
        eps = np.empty((ctx.n_elem, ctx.n_qp, 6), dtype=np.float64)
        eps[:, :, 0] = grad_u[:, :, 0, 0]
        eps[:, :, 1] = grad_u[:, :, 1, 1]
        eps[:, :, 2] = grad_u[:, :, 2, 2]
        eps[:, :, 3] = grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0]
        eps[:, :, 4] = grad_u[:, :, 1, 2] + grad_u[:, :, 2, 1]
        eps[:, :, 5] = grad_u[:, :, 0, 2] + grad_u[:, :, 2, 0]
        return eps

    def _eval_body_force(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Evaluate volumetric body force vector ``body_force`` (zeros if omitted)."""
        if ctx.material.has("body_force"):
            bf = ctx.material.evaluate(
                "body_force",
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            if bf.ndim == 2:
                raise ValueError("body_force must be a vector of length spatial_dim.")
            return bf
        return np.zeros((ctx.n_elem, ctx.n_qp, ctx.spatial_dim), dtype=np.float64)

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute element equilibrium residual ``int (B^T sigma - N^T b) dOmega``."""
        if ctx.grad_N is None:
            raise ValueError("LinearElasticityForm requires volume gradients grad_N.")
        B = _build_strain_displacement_B(ctx.grad_N)
        D = self._eval_D(ctx)
        eps = self._eval_strain(ctx)
        sigma = np.einsum("eqij,eqj->eqi", D, eps)
        r_int = np.einsum("eqia,eqi,eq->ea", B, sigma, ctx.jxw)

        bf = self._eval_body_force(ctx)
        r_ext_nodal = np.einsum("qa,eqd,eq->ead", ctx.N, bf, ctx.jxw)
        r_ext = r_ext_nodal.reshape(ctx.n_elem, ctx.n_nodes * ctx.spatial_dim)
        return r_int - r_ext

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute element elastic stiffness matrix ``int B^T D B dOmega``."""
        if ctx.grad_N is None:
            raise ValueError("LinearElasticityForm requires volume gradients grad_N.")
        B = _build_strain_displacement_B(ctx.grad_N)
        D = self._eval_D(ctx)
        return np.einsum("eqia,eqij,eqjb,eq->eab", B, D, B, ctx.jxw)

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute vector consistent mass matrix ``int rho * N^T N dOmega``."""
        rho = ctx.material.evaluate(
            "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        m_scalar = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho, ctx.jxw)  # (E, N, N)
        dim = ctx.spatial_dim
        M = np.zeros((ctx.n_elem, ctx.n_nodes * dim, ctx.n_nodes * dim), dtype=np.float64)
        for c in range(dim):
            M[:, c::dim, c::dim] = m_scalar
        return M


class ThermoElasticityForm(WeakForm):
    """Monolithic coupled thermo-elasticity weak form on fields ``(disp_field, temp_field)``.

    Solves mechanical equilibrium with thermal strain ``eps_th = alpha * (T - T_ref) * I``
    simultaneously with steady/transient heat conduction ``-div(k grad(T)) = Q``.

    Material properties queried from ``MaterialDB``:
        - ``E``, ``nu``, ``alpha``, ``T_ref`` (optional, default 0.0)
        - ``k``, ``Q`` (optional, default 0.0)
        - ``rho``, ``cp`` (optional, default 1.0)
        - ``body_force`` (optional, default 0.0)
    """

    def __init__(
        self,
        disp_field: str,
        temp_field: str,
        domains: Sequence[TagIdentifier],
        name: str = "thermo_elasticity",
        plane_stress: bool = False,
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize monolithic thermo-elasticity coupling displacement and temperature."""
        super().__init__(
            name=name,
            fields=(disp_field, temp_field),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.disp_field = disp_field
        self.temp_field = temp_field
        self.plane_stress = bool(plane_stress)
        self._elast = LinearElasticityForm(
            field_name=disp_field, domains=domains, name=name, plane_stress=plane_stress
        )

    def _thermal_modulus_vector(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return thermal stress coupling vector ``C_th`` of shape ``(E, Q, n_voigt)`` such that
        ``sigma_th = C_th * (T - T_ref)``, and ``alpha`` of shape ``(E, Q)``.
        """
        E = ctx.material.evaluate(
            "E", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        nu = ctx.material.evaluate(
            "nu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        alpha = ctx.material.evaluate(
            "alpha", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        dim = ctx.spatial_dim
        if dim == 2:
            # Plane strain includes out-of-plane constraint eps_zz=0 -> beta = E/(1-2*nu);
            # plane stress enforces sigma_zz=0 -> beta = E/(1-nu).
            beta = E / (1.0 - nu) if self.plane_stress else E / (1.0 - 2.0 * nu)
            c_th = np.zeros((ctx.n_elem, ctx.n_qp, 3), dtype=np.float64)
            c_th[:, :, 0] = beta * alpha
            c_th[:, :, 1] = beta * alpha
            return c_th, alpha
        beta = E / (1.0 - 2.0 * nu)
        c_th = np.zeros((ctx.n_elem, ctx.n_qp, 6), dtype=np.float64)
        c_th[:, :, 0] = beta * alpha
        c_th[:, :, 1] = beta * alpha
        c_th[:, :, 2] = beta * alpha
        return c_th, alpha

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute coupled ``[R_u, R_T]`` element residual vector."""
        if ctx.grad_N is None:
            raise ValueError("ThermoElasticityForm requires volume gradients grad_N.")
        n_u = ctx.n_nodes * ctx.spatial_dim
        n_t = ctx.n_nodes
        Re = np.empty((ctx.n_elem, n_u + n_t), dtype=np.float64)

        # Mechanical part
        B = _build_strain_displacement_B(ctx.grad_N)
        D = self._elast._eval_D(ctx)
        eps = self._elast._eval_strain(ctx)
        T = ctx.field_values[self.temp_field]
        T_ref = ctx.material.evaluate(
            "T_ref", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )
        c_th, _ = self._thermal_modulus_vector(ctx)
        sigma = np.einsum("eqij,eqj->eqi", D, eps) - c_th * (T - T_ref)[..., None]
        r_int_u = np.einsum("eqia,eqi,eq->ea", B, sigma, ctx.jxw)
        bf = self._elast._eval_body_force(ctx)
        r_ext_u = np.einsum("qa,eqd,eq->ead", ctx.N, bf, ctx.jxw).reshape(ctx.n_elem, n_u)
        Re[:, :n_u] = r_int_u - r_ext_u

        # Thermal part
        grad_T = ctx.field_gradients[self.temp_field]
        k = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        Q = ctx.material.evaluate(
            "Q", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
        )
        flux = k[..., None] * grad_T if k.ndim == 2 else np.einsum("eqij,eqj->eqi", k, grad_T)
        r_diff = np.einsum("eqad,eqd,eq->ea", ctx.grad_N, flux, ctx.jxw)
        r_src = np.einsum("qa,eq,eq->ea", ctx.N, Q, ctx.jxw)
        Re[:, n_u:] = r_diff - r_src
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute monolithic 2x2 block element Jacobian ``[[K_uu, K_uT], [0, K_TT]]``."""
        if ctx.grad_N is None:
            raise ValueError("ThermoElasticityForm requires volume gradients grad_N.")
        n_u = ctx.n_nodes * ctx.spatial_dim
        n_t = ctx.n_nodes
        Ke = np.zeros((ctx.n_elem, n_u + n_t, n_u + n_t), dtype=np.float64)

        B = _build_strain_displacement_B(ctx.grad_N)
        D = self._elast._eval_D(ctx)
        Ke[:, :n_u, :n_u] = np.einsum("eqia,eqij,eqjb,eq->eab", B, D, B, ctx.jxw)

        c_th, _ = self._thermal_modulus_vector(ctx)
        Ke[:, :n_u, n_u:] = -np.einsum("eqia,eqi,qb,eq->eab", B, c_th, ctx.N, ctx.jxw)

        k = ctx.material.evaluate(
            "k", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        if k.ndim == 2:
            Ke[:, n_u:, n_u:] = np.einsum("eq,eqad,eqbd,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)
        else:
            Ke[:, n_u:, n_u:] = np.einsum("eqij,eqai,eqbj,eq->eab", k, ctx.grad_N, ctx.grad_N, ctx.jxw)

        if ctx.material.is_field_dependent("k"):
            grad_T = ctx.field_gradients[self.temp_field]
            dk = ctx.material.evaluate_derivative(
                "k",
                wrt_field=self.temp_field,
                n_elem=ctx.n_elem,
                n_qp=ctx.n_qp,
                fields=ctx.field_values,
                coords=ctx.coords,
                time=ctx.time,
            )
            dflux = dk[..., None] * grad_T if dk.ndim == 2 else np.einsum("eqij,eqj->eqi", dk, grad_T)
            Ke[:, n_u:, n_u:] += np.einsum("eqad,eqd,qb,eq->eab", ctx.grad_N, dflux, ctx.N, ctx.jxw)

        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute block-diagonal mechanical inertial + thermal capacity mass matrix."""
        n_u = ctx.n_nodes * ctx.spatial_dim
        n_t = ctx.n_nodes
        M = np.zeros((ctx.n_elem, n_u + n_t, n_u + n_t), dtype=np.float64)
        M[:, :n_u, :n_u] = self._elast.compute_element_mass(ctx)

        rho = ctx.material.evaluate(
            "rho", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        cp = ctx.material.evaluate(
            "cp", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=1.0
        )
        M[:, n_u:, n_u:] = np.einsum("qa,qb,eq,eq->eab", ctx.N, ctx.N, rho * cp, ctx.jxw)
        return M
