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

"""Steady Multiple Reference Frame (MRF) weak forms via base frame-kinematics hooks."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier
from awkt.weak_forms.base import ElementEvalContext
from awkt.weak_forms.euler import IncompressibleEulerForm
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm

AngularVelocityInput = Union[float, Sequence[float], NDArray[np.float64]]
CenterInput = Optional[Union[Sequence[float], NDArray[np.float64]]]


def _resolve_spin_and_center(
    spatial_dim: int,
    angular_velocity: AngularVelocityInput,
    center: CenterInput,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build skew-symmetric spin tensor ``W`` ``(d, d)`` and center ``x_c`` ``(d,)``."""
    if spatial_dim not in (2, 3):
        raise ValueError(f"MRF weak forms require 2D or 3D meshes, got spatial_dim={spatial_dim}.")

    if np.ndim(angular_velocity) == 0:
        if spatial_dim != 2:
            raise ValueError("Scalar angular_velocity is only unambiguous in 2D; pass a 3-vector in 3D.")
        omega_z = float(angular_velocity)
        W = np.array([[0.0, -omega_z], [omega_z, 0.0]], dtype=np.float64)
    else:
        w = np.asarray(angular_velocity, dtype=np.float64).ravel()
        if w.size != 3:
            raise ValueError(f"Vector angular_velocity must have 3 components (wx, wy, wz), got {w.size}.")
        if spatial_dim == 2:
            if abs(w[0]) > 1e-14 or abs(w[1]) > 1e-14:
                raise ValueError("2D MRF rotation only supports out-of-plane rotation (0, 0, omega_z).")
            W = np.array([[0.0, -w[2]], [w[2], 0.0]], dtype=np.float64)
        else:
            wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
            W = np.array(
                [
                    [0.0, -wz, wy],
                    [wz, 0.0, -wx],
                    [-wy, wx, 0.0],
                ],
                dtype=np.float64,
            )

    if center is None:
        xc = np.zeros(spatial_dim, dtype=np.float64)
    else:
        c = np.asarray(center, dtype=np.float64).ravel()
        if c.size < spatial_dim:
            raise ValueError(f"Rotation center must have at least {spatial_dim} coordinates, got {c.size}.")
        xc = c[:spatial_dim].astype(np.float64, copy=True)
    return W, xc


def _compute_mrf_kinematics(
    coords: NDArray[np.float64],
    angular_velocity: AngularVelocityInput,
    center: CenterInput,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute rigid-frame velocity ``u_frame = Omega x (x - x_c)`` and spin tensor ``W``."""
    c_arr = np.asarray(coords, dtype=np.float64)
    spatial_dim = c_arr.shape[-1]
    W, xc = _resolve_spin_and_center(spatial_dim, angular_velocity, center)
    rel_pos = c_arr - xc
    u_frame = rel_pos @ W.T
    return u_frame, W


class MRFEulerForm(IncompressibleEulerForm):
    """Steady Moving Reference Frame (MRF) incompressible Euler weak form in absolute velocity.

    Formulates rotating-frame inviscid flow in terms of absolute velocity ``v`` and
    pressure ``p`` so conformal rotor/stator interfaces remain continuous:

        rho * ((v - u_frame) . grad) v + rho * (Omega x v) + grad(p) = f
        div(v) = 0

    where ``u_frame(x) = Omega x (x - center)``. Steady-state only.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        angular_velocity: AngularVelocityInput = 0.0,
        center: CenterInput = None,
        name: str = "mrf_euler",
        stabilization: bool = True,
        supg_scale: float = 1.0,
        pspg_scale: float = 1.0,
        lsic_scale: float = 0.5,
        v_ref: float = 1e-3,
        pressure_penalty: float = 0.0,
        quadrature_order: Optional[int] = None,
    ) -> None:
        """Initialize steady MRF Euler weak form on ``domains`` rotating at ``angular_velocity``."""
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
        )
        self.supports_transient = False
        self.angular_velocity = angular_velocity
        self.center = center

    def frame_velocity(
        self, coords: NDArray[np.float64], time: float = 0.0
    ) -> NDArray[np.float64]:
        """Evaluate rigid frame velocity ``Omega x (x - center)`` (e.g. for rotor wall DirichletBC)."""
        _ = time
        u_frame, _ = _compute_mrf_kinematics(coords, self.angular_velocity, self.center)
        return u_frame

    def _eval_frame_kinematics(
        self, ctx: ElementEvalContext
    ) -> Optional[Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]]:
        """Supply rotating-frame ``(u_frame, W)`` to base ``IncompressibleEulerForm`` assembly."""
        if ctx.dt is not None:
            raise NotImplementedError(
                "Transient MRF is not implemented yet (requires sliding/non-conformal mesh integration); "
                "use Steady MRF with NewtonRaphsonSolver."
            )
        return _compute_mrf_kinematics(ctx.coords, self.angular_velocity, self.center)


class MRFNavierStokesForm(IncompressibleNavierStokesForm):
    """Steady Moving Reference Frame (MRF) incompressible Navier-Stokes weak form in absolute velocity.

    Formulates rotating-frame viscous flow in terms of continuous absolute ``(v, p)``:

        rho * ((v - u_frame) . grad) v + rho * (Omega x v) + grad(p) - div(2 * mu * eps(v)) = f
        div(v) = 0

    where ``u_frame(x) = Omega x (x - center)``. Steady-state only.
    """

    def __init__(
        self,
        vel_field: str = "v",
        pres_field: str = "p",
        domains: Sequence[TagIdentifier] = (),
        angular_velocity: AngularVelocityInput = 0.0,
        center: CenterInput = None,
        name: str = "mrf_navier_stokes",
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
        """Initialize steady MRF Navier-Stokes weak form on rotating ``domains``."""
        super().__init__(
            vel_field=vel_field,
            pres_field=pres_field,
            domains=domains,
            name=name,
            mu=mu,
            stabilization=stabilization,
            supg_scale=supg_scale,
            pspg_scale=pspg_scale,
            lsic_scale=lsic_scale,
            v_ref=v_ref,
            pressure_penalty=pressure_penalty,
            quadrature_order=quadrature_order,
            variable_viscosity_stabilization=variable_viscosity_stabilization,
        )
        self.supports_transient = False
        self.angular_velocity = angular_velocity
        self.center = center

    def frame_velocity(
        self, coords: NDArray[np.float64], time: float = 0.0
    ) -> NDArray[np.float64]:
        """Evaluate rigid frame velocity ``Omega x (x - center)`` (e.g. for rotor wall DirichletBC)."""
        _ = time
        u_frame, _ = _compute_mrf_kinematics(coords, self.angular_velocity, self.center)
        return u_frame

    def _eval_frame_kinematics(
        self, ctx: ElementEvalContext
    ) -> Optional[Tuple[NDArray[np.float64], Optional[NDArray[np.float64]]]]:
        """Supply rotating-frame ``(u_frame, W)`` to base assembly."""
        if ctx.dt is not None:
            raise NotImplementedError(
                "Transient MRF is not implemented yet (requires sliding/non-conformal mesh integration); "
                "use Steady MRF with NewtonRaphsonSolver."
            )
        return _compute_mrf_kinematics(ctx.coords, self.angular_velocity, self.center)
