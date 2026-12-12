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

"""High-level solver regimes: linear static, nonlinear Newton-Raphson, transient, and eigen."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.assembly.assembler import Assembler
from awkt.dof.fields import DirichletBC
from awkt.solvers.backends import LinearBackend, SciPyBackend


@dataclass
class NewtonInfo:
    """Convergence diagnostics from a Newton-Raphson solve."""

    converged: bool
    iterations: int
    residual_norms: List[float] = field(default_factory=list)
    jacobian_builds: int = 0


class LinearStaticSolver:
    """Solves steady linear problems ``K u = f`` via symmetric Dirichlet elimination."""

    def __init__(
        self,
        assembler: Assembler,
        backend: Optional[LinearBackend] = None,
    ) -> None:
        """Initialize linear static solver with an ``Assembler`` and ``LinearBackend``."""
        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()

    def solve(
        self,
        bcs: Sequence[DirichletBC] = (),
        time: float = 0.0,
    ) -> NDArray[np.float64]:
        """Assemble at ``u = 0``, eliminate Dirichlet DOFs, and solve."""
        u0 = np.zeros(self.assembler.dof_manager.n_dofs, dtype=np.float64)
        K, R = self.assembler.assemble_system(u=u0, time=time)
        K_ff, rhs_eff, free_dofs, d_dofs, d_vals = self.assembler.apply_dirichlet_elimination(
            K, -R, bcs=bcs, time=time, lifting=True
        )
        u_free = self.backend.solve_linear(K_ff, rhs_eff)
        return self.assembler.reconstruct_solution(u_free, free_dofs, d_dofs, d_vals)


class NewtonRaphsonSolver:
    """Solves nonlinear steady problems ``R(u) = 0`` with full or modified Newton-Raphson.

    Setting ``jacobian_rebuild_freq > 1`` enables Shamanskii / modified-Newton
    iterations: the tangent matrix is assembled and LU-factorized once every
    ``jacobian_rebuild_freq`` iterations and reused across intermediate residual
    updates when using a factorizable backend (``SciPyBackend`` with ``spsolve``
    or ``splu``).
    """

    def __init__(
        self,
        assembler: Assembler,
        backend: Optional[LinearBackend] = None,
        max_iter: int = 25,
        rtol: float = 1e-8,
        atol: float = 1e-10,
        line_search: bool = False,
        jacobian_rebuild_freq: int = 1,
        verbose: bool = True,
    ) -> None:
        """Configure Newton-Raphson tolerances, iteration limit, line search, LU reuse, and logging."""
        if jacobian_rebuild_freq < 1:
            raise ValueError(f"jacobian_rebuild_freq must be >= 1, got {jacobian_rebuild_freq}.")
        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.line_search = bool(line_search)
        self.jacobian_rebuild_freq = int(jacobian_rebuild_freq)
        self.verbose = bool(verbose)
        self.last_info: Optional[NewtonInfo] = None

    def solve(
        self,
        bcs: Sequence[DirichletBC] = (),
        u0: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        callback: Optional[Callable[[int, float, NDArray[np.float64]], None]] = None,
    ) -> NDArray[np.float64]:
        """Run Newton-Raphson starting from ``u0`` until ``||R_F||`` converges."""
        n_dofs = self.assembler.dof_manager.n_dofs
        u = np.zeros(n_dofs, dtype=np.float64) if u0 is None else np.array(u0, dtype=np.float64, copy=True)

        d_dofs, d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=time)
        # Enforce Dirichlet values upfront so every Newton increment has du_D = 0
        if d_dofs.size > 0:
            u[d_dofs] = d_vals

        norms: List[float] = []
        ref_norm: Optional[float] = None
        cached_lu = None
        cached_J_ff = None
        jacobian_builds = 0
        can_factorize = isinstance(self.backend, SciPyBackend) and self.backend.method in ("spsolve", "splu")

        for it in range(self.max_iter):
            rebuild = (it % self.jacobian_rebuild_freq == 0) or (cached_J_ff is None and cached_lu is None)
            if rebuild:
                J, R = self.assembler.assemble_system(u=u, time=time)
                jacobian_builds += 1
            else:
                R = self.assembler.assemble_residual(u=u, time=time)
                J = None

            r_free = R[free_dofs]
            res_norm = float(np.linalg.norm(r_free))
            norms.append(res_norm)
            if ref_norm is None:
                ref_norm = max(res_norm, 1e-16)
            rel_norm = res_norm / ref_norm

            if callback is not None:
                callback(it, res_norm, u)

            if res_norm <= self.atol or res_norm <= self.rtol * ref_norm:
                if self.verbose:
                    print(
                        f"Newton iter {it:3d}: ||R|| = {res_norm:.3e} "
                        f"(rel = {rel_norm:.3e}) [converged]"
                    )
                self.last_info = NewtonInfo(
                    converged=True,
                    iterations=it,
                    residual_norms=norms,
                    jacobian_builds=jacobian_builds,
                )
                return u

            if free_dofs.size == 0:
                du_free = np.empty(0, dtype=np.float64)
            elif rebuild:
                J_ff = J[free_dofs, :][:, free_dofs].tocsr() if d_dofs.size > 0 else J
                if self.jacobian_rebuild_freq > 1 and can_factorize:
                    cached_lu = self.backend.factorize(J_ff)  # type: ignore[attr-defined]
                    du_free = np.asarray(cached_lu.solve(-r_free), dtype=np.float64)
                else:
                    cached_J_ff = J_ff
                    du_free = self.backend.solve_linear(J_ff, -r_free)
            elif cached_lu is not None:
                du_free = np.asarray(cached_lu.solve(-r_free), dtype=np.float64)
            else:
                assert cached_J_ff is not None
                du_free = self.backend.solve_linear(cached_J_ff, -r_free)

            alpha = 1.0
            if self.line_search:
                for _ in range(8):
                    u_try = u.copy()
                    u_try[free_dofs] += alpha * du_free
                    R_try = self.assembler.assemble_residual(u=u_try, time=time)
                    if float(np.linalg.norm(R_try[free_dofs])) < res_norm:
                        break
                    alpha *= 0.5

            if self.verbose:
                mode_tag = "J" if rebuild else "LU-reuse"
                print(
                    f"Newton iter {it:3d}: ||R|| = {res_norm:.3e} "
                    f"(rel = {rel_norm:.3e}) alpha={alpha:.3g} [{mode_tag}]"
                )

            u[free_dofs] += alpha * du_free

        # Final check after last update
        R_final = self.assembler.assemble_residual(u=u, time=time)
        final_norm = float(np.linalg.norm(R_final[free_dofs]))
        norms.append(final_norm)
        final_rel = final_norm / ref_norm if ref_norm is not None else final_norm
        if callback is not None:
            callback(self.max_iter, final_norm, u)
        converged = final_norm <= self.atol or (ref_norm is not None and final_norm <= self.rtol * ref_norm)
        if self.verbose:
            status = "converged" if converged else "FAILED"
            print(
                f"Newton iter {self.max_iter:3d}: ||R|| = {final_norm:.3e} "
                f"(rel = {final_rel:.3e}) [{status}]"
            )
        self.last_info = NewtonInfo(
            converged=converged,
            iterations=self.max_iter,
            residual_norms=norms,
            jacobian_builds=jacobian_builds,
        )
        if not converged:
            raise RuntimeError(
                f"Newton-Raphson failed to converge in {self.max_iter} iterations "
                f"(final residual={final_norm:.3e})."
            )
        return u


class TransientSolver:
    """First-order transient theta-method solver for ``M du/dt + R(u, t) = 0``.

    Supports linear and nonlinear problems (e.g., ``theta=1.0`` Backward Euler,
    ``theta=0.5`` Crank-Nicolson).
    """

    def __init__(
        self,
        assembler: Assembler,
        backend: Optional[LinearBackend] = None,
        theta: float = 1.0,
        nonlinear: bool = False,
        max_newton_iter: int = 20,
        rtol: float = 1e-8,
        atol: float = 1e-10,
        verbose: bool = True,
    ) -> None:
        """Configure theta-method integration (1.0=Backward Euler, 0.5=Crank-Nicolson) and logging."""
        if not (0.0 < theta <= 1.0):
            raise ValueError(f"theta must be in (0, 1], got {theta}.")
        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.theta = float(theta)
        self.nonlinear = bool(nonlinear)
        self.max_newton_iter = int(max_newton_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)

    def solve(
        self,
        u0: NDArray[np.float64],
        t_end: float,
        dt: float,
        bcs: Sequence[DirichletBC] = (),
        t0: float = 0.0,
        callback: Optional[Callable[[int, float, NDArray[np.float64]], None]] = None,
    ) -> Tuple[NDArray[np.float64], List[NDArray[np.float64]]]:
        """Integrate from ``t0`` to ``t_end`` with fixed time step ``dt``.

        Returns:
            ``(times, snapshots)`` including the initial state at ``t0``.
        """
        if dt <= 0.0 or t_end <= t0:
            raise ValueError("Require dt > 0 and t_end > t0.")
        n_steps = int(np.ceil((t_end - t0) / dt))
        actual_dt = (t_end - t0) / n_steps

        M = self.assembler.assemble_mass()
        u_curr = np.array(u0, dtype=np.float64, copy=True)
        d0, v0, _ = self.assembler.dof_manager.collect_dirichlet(bcs, time=t0)
        if d0.size > 0:
            u_curr[d0] = v0

        times = [float(t0)]
        snapshots = [u_curr.copy()]
        if callback is not None:
            callback(0, float(t0), u_curr)

        inv_dt = 1.0 / actual_dt
        theta = self.theta

        for step_idx in range(1, n_steps + 1):
            t_old = t0 + (step_idx - 1) * actual_dt
            t_new = t0 + step_idx * actual_dt

            R_old = self.assembler.assemble_residual(u=u_curr, time=t_old) if theta < 1.0 else None
            d_dofs, d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=t_new)

            if not self.nonlinear:
                # Linear theta-step: evaluate J_new and R_new(0) = -f_ext(t_new) to build (M/dt + theta*J) u_new = rhs
                J_new, R_new0 = self.assembler.assemble_system(u=np.zeros_like(u_curr), time=t_new)
                # G(u_new) = (1/dt) M (u_new - u_curr) + theta (J_new u_new + R_new0) + (1-theta) R_old = 0
                A = (inv_dt * M + theta * J_new).tocsr()
                rhs = inv_dt * (M @ u_curr) - theta * R_new0
                if R_old is not None:
                    rhs -= (1.0 - theta) * R_old

                A_ff, rhs_eff, _, _, _ = self.assembler.apply_dirichlet_elimination(
                    A, rhs, bcs=bcs, time=t_new, lifting=True
                )
                u_free = self.backend.solve_linear(A_ff, rhs_eff)
                u_next = self.assembler.reconstruct_solution(u_free, free_dofs, d_dofs, d_vals)
                if self.verbose:
                    print(f"Step {step_idx:4d}/{n_steps}: t = {t_new:.4g}")
            else:
                u_next = u_curr.copy()
                # Enforce Dirichlet values at t_new before Newton iterations so du_D = 0
                if d_dofs.size > 0:
                    u_next[d_dofs] = d_vals
                ref_norm: Optional[float] = None
                gnorm = 0.0
                newton_iters = 0
                for it in range(self.max_newton_iter):
                    J_new, R_new = self.assembler.assemble_system(
                        u=u_next, time=t_new, u_prev=u_curr, dt=actual_dt
                    )
                    G = inv_dt * (M @ (u_next - u_curr)) + theta * R_new
                    if R_old is not None:
                        G += (1.0 - theta) * R_old
                    g_free = G[free_dofs]
                    gnorm = float(np.linalg.norm(g_free))
                    newton_iters = it
                    if ref_norm is None:
                        ref_norm = max(gnorm, 1e-16)
                    if gnorm <= self.atol or gnorm <= self.rtol * ref_norm:
                        break
                    J_G = (inv_dt * M + theta * J_new).tocsr()
                    J_ff = J_G[free_dofs, :][:, free_dofs].tocsr() if d_dofs.size > 0 else J_G
                    du_free = self.backend.solve_linear(J_ff, -g_free)
                    u_next[free_dofs] += du_free
                if self.verbose:
                    print(
                        f"Step {step_idx:4d}/{n_steps}: t = {t_new:.4g} | "
                        f"Newton iters = {newton_iters}, ||G|| = {gnorm:.3e}"
                    )

            u_curr = u_next
            times.append(float(t_new))
            snapshots.append(u_curr.copy())
            if callback is not None:
                callback(step_idx, float(t_new), u_curr)

        return np.array(times, dtype=np.float64), snapshots


class EigenSolver:
    """Solves generalized eigenvalue / modal problems ``K phi = lambda M phi``."""

    def __init__(
        self,
        assembler: Assembler,
        backend: Optional[LinearBackend] = None,
    ) -> None:
        """Initialize generalized eigenvalue solver with an ``Assembler`` and ``LinearBackend``."""
        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()

    def solve(
        self,
        n_modes: int = 6,
        bcs: Sequence[DirichletBC] = (),
        sigma: Optional[float] = 0.0,
        time: float = 0.0,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Assemble ``K`` and ``M``, restrict to free DOFs, and compute lowest modes.

        Returns:
            ``(eigenvalues, modes)`` where ``modes`` has shape ``(n_dofs, n_modes)``
            with zeros at Dirichlet DOFs.
        """
        K = self.assembler.assemble_jacobian(u=None, time=time)
        M = self.assembler.assemble_mass(u=None, time=time)
        d_dofs, _d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=time)
        # Restrict both K and M to free DOFs so Dirichlet constraints do not introduce spurious lambda=1 modes
        if d_dofs.size > 0:
            K_ff = K[free_dofs, :][:, free_dofs].tocsr()
            M_ff = M[free_dofs, :][:, free_dofs].tocsr()
        else:
            K_ff = K
            M_ff = M

        evals, evecs_ff = self.backend.solve_eigen(K_ff, M_ff, n_modes=n_modes, sigma=sigma)
        modes = np.zeros((self.assembler.dof_manager.n_dofs, evals.size), dtype=np.float64)
        modes[free_dofs, :] = evecs_ff
        return evals, modes
