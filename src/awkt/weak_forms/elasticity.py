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

"""Linear elasticity, Neo-Hookean hyperelasticity, thermo-elasticity, and stress recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext, WeakForm, project_element_qp_to_nodes

if TYPE_CHECKING:
    from awkt.dof.dof_manager import DOFManager
    from awkt.materials.material_db import MaterialDB
    from awkt.mesh.geometry import Geometry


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

        # Include dE/dT and dalpha/dT sensitivities in K_uT when E or alpha depends on T
        e_dep = ctx.material.is_field_dependent("E")
        a_dep = ctx.material.has("alpha") and ctx.material.is_field_dependent("alpha")
        if e_dep or a_dep:
            T = ctx.field_values[self.temp_field]
            T_ref = ctx.material.evaluate(
                "T_ref", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time, default=0.0
            )
            dT = T - T_ref
            E_mod = ctx.material.evaluate(
                "E", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
            )
            inv_E = 1.0 / np.maximum(np.abs(E_mod), 1e-30)
            if e_dep:
                dE_dT = ctx.material.evaluate_derivative(
                    "E",
                    wrt_field=self.temp_field,
                    n_elem=ctx.n_elem,
                    n_qp=ctx.n_qp,
                    fields=ctx.field_values,
                    coords=ctx.coords,
                    time=ctx.time,
                )
                grad_u = ctx.field_gradients[self.disp_field]
                if ctx.spatial_dim == 2:
                    eps = np.stack(
                        (grad_u[:, :, 0, 0], grad_u[:, :, 1, 1], grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0]),
                        axis=-1,
                    )
                else:
                    eps = np.stack(
                        (
                            grad_u[:, :, 0, 0],
                            grad_u[:, :, 1, 1],
                            grad_u[:, :, 2, 2],
                            grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0],
                            grad_u[:, :, 1, 2] + grad_u[:, :, 2, 1],
                            grad_u[:, :, 0, 2] + grad_u[:, :, 2, 0],
                        ),
                        axis=-1,
                    )
                sigma_mech = np.einsum("eqij,eqj->eqi", D, eps)
                dsigma_dT = (dE_dT * inv_E)[..., None] * (sigma_mech - c_th * dT[..., None])
                Ke[:, :n_u, n_u:] += np.einsum("eqia,eqi,qb,eq->eab", B, dsigma_dT, ctx.N, ctx.jxw)
            if a_dep:
                alpha = ctx.material.evaluate(
                    "alpha", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
                )
                dalpha_dT = ctx.material.evaluate_derivative(
                    "alpha",
                    wrt_field=self.temp_field,
                    n_elem=ctx.n_elem,
                    n_qp=ctx.n_qp,
                    fields=ctx.field_values,
                    coords=ctx.coords,
                    time=ctx.time,
                )
                nu = ctx.material.evaluate(
                    "nu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
                )
                if ctx.spatial_dim == 2:
                    beta = E_mod / (1.0 - nu) if self._elast.plane_stress else E_mod / (1.0 - 2.0 * nu)
                    dc_th = np.zeros_like(c_th)
                    dc_th[:, :, 0] = beta * dalpha_dT
                    dc_th[:, :, 1] = beta * dalpha_dT
                else:
                    beta = E_mod / (1.0 - 2.0 * nu)
                    dc_th = np.zeros_like(c_th)
                    dc_th[:, :, 0] = beta * dalpha_dT
                    dc_th[:, :, 1] = beta * dalpha_dT
                    dc_th[:, :, 2] = beta * dalpha_dT
                Ke[:, :n_u, n_u:] -= np.einsum("eqia,eqi,eq,qb,eq->eab", B, dc_th, dT, ctx.N, ctx.jxw)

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


class NeoHookeanForm(WeakForm):
    """Total-Lagrangian compressible Neo-Hookean hyperelasticity in 2D (plane strain) and 3D.

    Minimizes strain energy:

        Psi(F) = 0.5 * mu * (tr(F^T F) - 3) - mu * ln(J) + 0.5 * lam * (ln J)^2

    with exact first Piola-Kirchhoff stress ``P = mu F + (lam ln J - mu) F^{-T}`` and
    exact consistent 4th-order tangent modulus ``A = dP/dF``.

    Material properties queried from ``MaterialDB``:
        - ``E``: Young's modulus
        - ``nu``: Poisson's ratio
        - ``rho`` (optional, default 1.0): mass density
        - ``body_force`` (optional, default 0): vector ``(d,)``
    """

    def __init__(
        self,
        field_name: str = "u",
        domains: Sequence[TagIdentifier] = (),
        name: str = "neohookean",
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize finite-strain Neo-Hookean hyperelasticity weak form."""
        super().__init__(
            name=name,
            fields=(field_name,),
            domains=domains,
            is_boundary=False,
            quadrature_order=quadrature_order,
            requires_material=True,
        )
        self.field_name = field_name
        self._elast = LinearElasticityForm(field_name=field_name, domains=domains, name=name)

    def _lame_params(self, ctx: ElementEvalContext) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate Lame parameters ``(lam, mu)`` at quadrature points."""
        E = ctx.material.evaluate(
            "E", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        nu = ctx.material.evaluate(
            "nu", n_elem=ctx.n_elem, n_qp=ctx.n_qp, fields=ctx.field_values, coords=ctx.coords, time=ctx.time
        )
        mu = 0.5 * E / (1.0 + nu)
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return lam, mu

    def _assemble_system(
        self, ctx: ElementEvalContext, compute_jacobian: bool
    ) -> Tuple[Optional[NDArray[np.float64]], NDArray[np.float64]]:
        """Assemble Total-Lagrangian Neo-Hookean residual and consistent tangent."""
        if ctx.grad_N is None:
            raise ValueError("NeoHookeanForm requires volume gradients grad_N.")
        d = ctx.spatial_dim
        if d not in (2, 3):
            raise ValueError(f"NeoHookeanForm supports 2D and 3D only, got spatial_dim={d}.")

        grad_u = ctx.field_gradients[self.field_name]  # (E, Q, d, d)
        F = np.broadcast_to(np.eye(d, dtype=np.float64), grad_u.shape) + grad_u
        detF = np.linalg.det(F)
        if np.any(detF <= 0.0):
            raise ValueError("Inverted element detected in NeoHookeanForm (det(F) <= 0).")
        logJ = np.log(detF)
        F_inv = np.linalg.inv(F)
        F_inv_T = np.swapaxes(F_inv, -1, -2)

        lam, mu = self._lame_params(ctx)
        c = lam * logJ - mu
        P = mu[..., None, None] * F + c[..., None, None] * F_inv_T  # (E, Q, d, d)

        r_int = np.einsum("eqaj,eqij,eq->eai", ctx.grad_N, P, ctx.jxw).reshape(
            ctx.n_elem, ctx.n_nodes * d
        )
        bf = self._elast._eval_body_force(ctx)
        r_ext = np.einsum("qa,eqi,eq->eai", ctx.N, bf, ctx.jxw).reshape(ctx.n_elem, ctx.n_nodes * d)
        Re = r_int - r_ext

        if not compute_jacobian:
            return None, Re

        eye = np.eye(d, dtype=np.float64)
        # A_{i J k L} = mu * d_{ik} d_{JL} + lam * F^{-T}_{iJ} F^{-T}_{kL} - c * F^{-T}_{iL} F^{-T}_{kJ}
        A = (
            mu[..., None, None, None, None] * np.einsum("ik,jl->ijkl", eye, eye)[None, None, ...]
            + lam[..., None, None, None, None] * np.einsum("eqij,eqkl->eqijkl", F_inv_T, F_inv_T)
            - c[..., None, None, None, None] * np.einsum("eqil,eqkj->eqijkl", F_inv_T, F_inv_T)
        )
        Ke = np.einsum("eqaj,eqijkl,eqbl,eq->eaibk", ctx.grad_N, A, ctx.grad_N, ctx.jxw).reshape(
            ctx.n_elem, ctx.n_nodes * d, ctx.n_nodes * d
        )
        return Ke, Re

    def compute_element_system(
        self, ctx: ElementEvalContext
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(Ke, Re)`` simultaneously for Neo-Hookean hyperelasticity."""
        Ke, Re = self._assemble_system(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke, Re

    def compute_element_residual(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute Total-Lagrangian internal minus external nodal force residual."""
        _, Re = self._assemble_system(ctx, compute_jacobian=False)
        return Re

    def compute_element_jacobian(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent Total-Lagrangian tangent stiffness matrix."""
        Ke, _ = self._assemble_system(ctx, compute_jacobian=True)
        assert Ke is not None
        return Ke

    def compute_element_mass(self, ctx: ElementEvalContext) -> NDArray[np.float64]:
        """Compute consistent mass matrix reusing ``LinearElasticityForm``."""
        return self._elast.compute_element_mass(ctx)


def _stress_invariants(
    sigma: NDArray[np.float64],
    dim: int,
    sigma_zz: Optional[NDArray[np.float64]] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute ``(von_mises, principal_stresses)`` from Voigt stress ``(..., n_voigt)``."""
    if dim == 2:
        sxx = sigma[..., 0]
        syy = sigma[..., 1]
        sxy = sigma[..., 2]
        szz = sigma_zz if sigma_zz is not None else np.zeros_like(sxx)
        vm = np.sqrt(
            np.maximum(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * sxy * sxy,
                0.0,
            )
        )
        mats = np.zeros((*sxx.shape, 2, 2), dtype=np.float64)
        mats[..., 0, 0] = sxx
        mats[..., 1, 1] = syy
        mats[..., 0, 1] = mats[..., 1, 0] = sxy
        prin = np.linalg.eigvalsh(mats)[..., ::-1]
        return vm, np.ascontiguousarray(prin)

    sxx, syy, szz = sigma[..., 0], sigma[..., 1], sigma[..., 2]
    sxy, syz, sxz = sigma[..., 3], sigma[..., 4], sigma[..., 5]
    vm = np.sqrt(
        np.maximum(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy * sxy + syz * syz + sxz * sxz),
            0.0,
        )
    )
    mats = np.zeros((*sxx.shape, 3, 3), dtype=np.float64)
    mats[..., 0, 0], mats[..., 1, 1], mats[..., 2, 2] = sxx, syy, szz
    mats[..., 0, 1] = mats[..., 1, 0] = sxy
    mats[..., 1, 2] = mats[..., 2, 1] = syz
    mats[..., 0, 2] = mats[..., 2, 0] = sxz
    prin = np.linalg.eigvalsh(mats)[..., ::-1]
    return vm, np.ascontiguousarray(prin)


def compute_stress_strain(
    geometry: "Geometry",
    dof_manager: "DOFManager",
    solution: NDArray[np.float64],
    material_db: "MaterialDB",
    field_name: str = "u",
    domains: Optional[Sequence[TagIdentifier]] = None,
    plane_stress: bool = False,
    temp_field: Optional[str] = None,
    weak_form: Optional[WeakForm] = None,
    quadrature_order: Optional[int] = None,
) -> Dict[str, NDArray[np.float64]]:
    """Recover L2-projected nodal strain, Cauchy stress, von Mises stress, and principal stresses.

    Supports both purely mechanical elasticity and coupled thermo-elasticity (when
    ``temp_field`` is supplied and the material defines thermal expansion ``alpha``).

    Returns:
        Dictionary containing nodal arrays (ready for ``write_vtu(..., point_data=...)``):
        ``"strain"``, ``"stress"``, ``"von_mises"``, and ``"principal_stresses"``.
    """
    from awkt.assembly.numba_kernels import compute_volume_kinematics_numba
    from awkt.mesh.quadrature import get_quadrature
    from awkt.mesh.reference_elements import get_reference_element

    dim = geometry.spatial_dim
    if dim not in (2, 3):
        raise ValueError(f"compute_stress_strain supports 2D and 3D only, got spatial_dim={dim}.")
    n_voigt = 3 if dim == 2 else 6

    u_nodal = dof_manager.extract_field(solution, field_name)
    T_nodal = dof_manager.extract_field(solution, temp_field) if temp_field is not None else None

    lump_mass = np.zeros(geometry.n_nodes, dtype=np.float64)
    strain_acc = np.zeros((geometry.n_nodes, n_voigt), dtype=np.float64)
    stress_acc = np.zeros((geometry.n_nodes, n_voigt), dtype=np.float64)
    szz_acc = np.zeros(geometry.n_nodes, dtype=np.float64) if dim == 2 else None

    vol_blocks = geometry.get_blocks_by_dim(geometry.topological_dim)
    tag_filter = set(geometry.resolve_tags(domains, dim=geometry.topological_dim)) if domains else None
    wf_ref = weak_form if weak_form is not None else LinearElasticityForm(
        field_name=field_name, domains=domains or (), plane_stress=plane_stress
    )

    for _blk_idx, blk in vol_blocks:
        ref = get_reference_element(blk.cell_type)
        order = (
            quadrature_order
            if quadrature_order is not None
            else max(ref.default_quadrature_order, 2 * ref.polynomial_order)
        )
        quad = get_quadrature(blk.cell_type, order)
        N_ref = np.ascontiguousarray(ref.shape_functions(quad.points), dtype=np.float64)
        dN_ref = np.ascontiguousarray(ref.shape_gradients(quad.points), dtype=np.float64)
        w_ref = np.ascontiguousarray(quad.weights, dtype=np.float64)

        for tag_id in np.unique(blk.physical_tags):
            tid = int(tag_id)
            if tag_filter is not None and tid not in tag_filter:
                continue
            elem_ids = np.flatnonzero(blk.physical_tags == tid)
            if elem_ids.size == 0:
                continue
            conn = np.ascontiguousarray(blk.connectivity[elem_ids], dtype=np.int64)
            grad_N, jxw, qp_coords = compute_volume_kinematics_numba(
                geometry.coords, conn, N_ref, dN_ref, w_ref
            )
            u_el = u_nodal[conn]  # (E, N, d)
            grad_u = np.einsum("eai,eqaj->eqij", u_el, grad_N)

            f_vals: Dict[str, NDArray[np.float64]] = {
                field_name: np.einsum("qa,eai->eqi", N_ref, u_el)
            }
            if T_nodal is not None:
                f_vals[temp_field] = np.einsum("qa,ea->eq", N_ref, T_nodal[conn])  # type: ignore[index]

            mat = material_db.resolve(tid, wf_ref, geometry=geometry)
            E_mod = mat.evaluate("E", conn.shape[0], N_ref.shape[0], fields=f_vals, coords=qp_coords)
            nu = mat.evaluate("nu", conn.shape[0], N_ref.shape[0], fields=f_vals, coords=qp_coords)
            D = _isotropic_elasticity_tensor(E_mod, nu, dim=dim, plane_stress=plane_stress)

            if dim == 2:
                eps = np.stack(
                    (grad_u[:, :, 0, 0], grad_u[:, :, 1, 1], grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0]),
                    axis=-1,
                )
            else:
                eps = np.stack(
                    (
                        grad_u[:, :, 0, 0],
                        grad_u[:, :, 1, 1],
                        grad_u[:, :, 2, 2],
                        grad_u[:, :, 0, 1] + grad_u[:, :, 1, 0],
                        grad_u[:, :, 1, 2] + grad_u[:, :, 2, 1],
                        grad_u[:, :, 0, 2] + grad_u[:, :, 2, 0],
                    ),
                    axis=-1,
                )

            sigma = np.einsum("eqij,eqj->eqi", D, eps)
            thermal_szz: Optional[NDArray[np.float64]] = None

            if T_nodal is not None and mat.has("alpha"):
                alpha = mat.evaluate("alpha", conn.shape[0], N_ref.shape[0], fields=f_vals, coords=qp_coords)
                T_ref = mat.evaluate("T_ref", conn.shape[0], N_ref.shape[0], fields=f_vals, coords=qp_coords, default=0.0)
                dT = f_vals[temp_field] - T_ref  # type: ignore[index]
                if dim == 2:
                    beta = E_mod / (1.0 - nu) if plane_stress else E_mod / (1.0 - 2.0 * nu)
                    sigma[:, :, 0] -= beta * alpha * dT
                    sigma[:, :, 1] -= beta * alpha * dT
                    if not plane_stress:
                        thermal_szz = E_mod * alpha * dT
                else:
                    beta = E_mod / (1.0 - 2.0 * nu)
                    sigma[:, :, 0] -= beta * alpha * dT
                    sigma[:, :, 1] -= beta * alpha * dT
                    sigma[:, :, 2] -= beta * alpha * dT

            szz_qp: Optional[NDArray[np.float64]] = None
            if dim == 2:
                if plane_stress:
                    szz_qp = np.zeros_like(sigma[:, :, 0])
                else:
                    # Exact plane-strain constitutive relation: sigma_zz = nu*(sigma_xx + sigma_yy) - E*alpha*dT
                    szz_qp = nu * (sigma[:, :, 0] + sigma[:, :, 1])
                    if thermal_szz is not None:
                        szz_qp = szz_qp - thermal_szz

            # Consistent element-local L2 projection weighted by positive element volume
            if dim == 2 and szz_acc is not None and szz_qp is not None:
                w_ea, (eps_ea, sig_ea, szz_ea) = project_element_qp_to_nodes(N_ref, jxw, eps, sigma, szz_qp)
                np.add.at(szz_acc, conn, szz_ea * w_ea)
            else:
                w_ea, (eps_ea, sig_ea) = project_element_qp_to_nodes(N_ref, jxw, eps, sigma)
            np.add.at(lump_mass, conn, w_ea)
            np.add.at(strain_acc, conn, eps_ea * w_ea[..., None])
            np.add.at(stress_acc, conn, sig_ea * w_ea[..., None])

    active = lump_mass > 0.0
    strain_nodal = np.zeros_like(strain_acc)
    stress_nodal = np.zeros_like(stress_acc)
    strain_nodal[active] = strain_acc[active] / lump_mass[active, None]
    stress_nodal[active] = stress_acc[active] / lump_mass[active, None]

    szz_nodal: Optional[NDArray[np.float64]] = None
    if dim == 2 and szz_acc is not None:
        szz_nodal = np.zeros(geometry.n_nodes, dtype=np.float64)
        szz_nodal[active] = szz_acc[active] / lump_mass[active]

    vm_nodal, prin_nodal = _stress_invariants(stress_nodal, dim=dim, sigma_zz=szz_nodal)
    return {
        "strain": strain_nodal,
        "stress": stress_nodal,
        "von_mises": vm_nodal,
        "principal_stresses": prin_nodal,
    }
