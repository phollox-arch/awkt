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
import logging
from pathlib import Path
from typing import Any, Callable, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import warnings
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from awkt.assembly.assembler import Assembler
from awkt.dof.fields import DirichletBC
from awkt.solvers.backends import LinearBackend, SciPyBackend
from awkt.solvers.continuation import ContinuationController
from awkt.solvers.monitor import SolverMonitor, TelemetryFormat, resolve_monitor

_SOLVER_LOGGER = logging.getLogger("awkt.solvers")
_SOLVER_LOGGER.addHandler(logging.NullHandler())


def _emit_solver_log(message: str, verbose: bool) -> None:
    """Record solver progress via ``awkt.solvers`` logger and print if no user handler emits."""
    _SOLVER_LOGGER.info(message)
    if not verbose:
        return
    # NullHandler and pytest's internal LogCaptureHandler do not echo to user stdout/stderr;
    # only suppress direct console printing when an actual user-configured handler is active.
    cur: Optional[logging.Logger] = _SOLVER_LOGGER
    has_user_handler = False
    while cur is not None:
        if any(
            not isinstance(h, logging.NullHandler) and not type(h).__module__.startswith("_pytest")
            for h in cur.handlers
        ):
            has_user_handler = True
            break
        cur = cur.parent if cur.propagate else None
    if not has_user_handler:
        print(message)


def _check_pressure_nullspace_warning(assembler: Assembler, bcs: Sequence[DirichletBC]) -> None:
    """Warn if an incompressible flow form has neither pressure Dirichlet BCs nor pressure_penalty."""
    from awkt.weak_forms.euler import IncompressibleEulerForm

    incomp_forms = [wf for wf in assembler.weak_forms if isinstance(wf, IncompressibleEulerForm)]
    if not incomp_forms:
        return
    if any(getattr(wf, "pressure_penalty", 0.0) > 0.0 for wf in incomp_forms):
        return
    pres_fields = {wf.pres_field for wf in incomp_forms}
    if any(bc.field_name in pres_fields for bc in bcs):
        return
    _SOLVER_LOGGER.warning(
        "Incompressible flow solve has no pressure DirichletBC and pressure_penalty=0.0; "
        "the pressure gauge may be singular."
    )


@dataclass
class LinearStaticInfo:
    """Diagnostics from a ``LinearStaticSolver`` solve."""

    converged: bool
    n_free_dofs: int
    n_dirichlet_dofs: int
    residual_norm: float


@dataclass
class NewtonInfo:
    """Convergence diagnostics from a Newton-Raphson solve."""

    converged: bool
    iterations: int
    residual_norms: List[float] = field(default_factory=list)
    jacobian_builds: int = 0
    stopped_gracefully: bool = False


@dataclass
class TransientInfo:
    """Convergence diagnostics from a ``TransientSolver`` trajectory."""

    converged: bool
    step_iterations: List[int] = field(default_factory=list)
    step_residuals: List[float] = field(default_factory=list)
    step_dts: List[float] = field(default_factory=list)
    step_errors: List[float] = field(default_factory=list)
    n_rejected_steps: int = 0
    failed_step: Optional[int] = None
    stopped_gracefully: bool = False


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
        self.last_info: Optional[LinearStaticInfo] = None

    def solve(
        self,
        bcs: Sequence[DirichletBC] = (),
        time: float = 0.0,
    ) -> NDArray[np.float64]:
        """Assemble at ``u = 0``, eliminate Dirichlet DOFs, and solve."""
        _check_pressure_nullspace_warning(self.assembler, bcs)
        u0 = np.zeros(self.assembler.dof_manager.n_dofs, dtype=np.float64)
        K, R = self.assembler.assemble_system(u=u0, time=time)
        K_ff, rhs_eff, free_dofs, d_dofs, d_vals = self.assembler.apply_dirichlet_elimination(
            K, -R, bcs=bcs, time=time, lifting=True
        )
        u_free = self.backend.solve_linear(K_ff, rhs_eff)
        if not np.all(np.isfinite(u_free)):
            self.last_info = LinearStaticInfo(
                converged=False,
                n_free_dofs=int(free_dofs.size),
                n_dirichlet_dofs=int(d_dofs.size),
                residual_norm=float("nan"),
            )
            raise RuntimeError(
                "LinearStaticSolver failed: linear solve produced non-finite values "
                "(matrix may be singular or ill-conditioned)."
            )
        res_norm = float(np.linalg.norm(K_ff @ u_free - rhs_eff)) if free_dofs.size > 0 else 0.0
        self.last_info = LinearStaticInfo(
            converged=bool(np.isfinite(res_norm)),
            n_free_dofs=int(free_dofs.size),
            n_dirichlet_dofs=int(d_dofs.size),
            residual_norm=res_norm,
        )
        return self.assembler.reconstruct_solution(u_free, free_dofs, d_dofs, d_vals)


def _is_residual_converged(
    res_norm: float,
    ref_norm: Optional[float],
    atol: float,
    rtol: float,
    iteration: int,
) -> bool:
    """Scale-safe convergence check preventing false iter-0 exit when ``||R(u0)|| < atol``."""
    if not np.isfinite(res_norm):
        return False
    if res_norm == 0.0:
        return True
    if iteration == 0:
        return False
    if ref_norm is not None and res_norm <= rtol * ref_norm:
        return True
    return ref_norm is not None and ref_norm > atol and res_norm <= atol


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
        pseudo_dt: Optional[Union[float, Literal["auto"]]] = None,
        monitor: Optional[SolverMonitor] = None,
        monitor_dir: Optional[Union[str, Path]] = None,
        telemetry_format: TelemetryFormat = "both",
        qoi_fn: Optional[Callable[[NDArray[np.float64]], Mapping[str, float]]] = None,
        checkpoint_fn: Optional[Callable[[NDArray[np.float64], int], None]] = None,
        verbose: bool = True,
    ) -> None:
        """Configure Newton-Raphson tolerances, PTC continuation, monitoring, and logging."""
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"rtol and atol must be > 0, got rtol={rtol}, atol={atol}.")
        if jacobian_rebuild_freq < 1:
            raise ValueError(f"jacobian_rebuild_freq must be >= 1, got {jacobian_rebuild_freq}.")
        auto_pdt = False
        pdt_val: Optional[float] = None
        if isinstance(pseudo_dt, str):
            if pseudo_dt.lower() != "auto":
                raise ValueError(f"pseudo_dt string must be 'auto', got {pseudo_dt!r}.")
            auto_pdt = True
        elif pseudo_dt is not None:
            pdt_val = float(pseudo_dt)
            if pdt_val <= 0.0:
                raise ValueError(f"pseudo_dt must be > 0, got {pdt_val}.")
        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.line_search = bool(line_search)
        self.jacobian_rebuild_freq = int(jacobian_rebuild_freq)
        self.pseudo_dt = pdt_val
        self._auto_pdt = auto_pdt
        self.monitor = monitor
        self.monitor_dir = monitor_dir
        self.telemetry_format: TelemetryFormat = telemetry_format
        self.qoi_fn = qoi_fn
        self.checkpoint_fn = checkpoint_fn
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
        _check_pressure_nullspace_warning(self.assembler, bcs)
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

        use_ptc = (self.pseudo_dt is not None) or self._auto_pdt
        ctrl = ContinuationController(
            n_groups=1,
            pseudo_dts=[self.pseudo_dt],
            relaxations=[1.0],
            auto_init=[self._auto_pdt],
        )
        M_ff: Optional[sp.csr_matrix] = None
        if use_ptc and free_dofs.size > 0:
            M_full = self.assembler.assemble_mass(u=u, time=time)
            M_sub = M_full[free_dofs, :][:, free_dofs].tocsr() if d_dofs.size > 0 else M_full
            M_ff = M_sub if M_sub.nnz > 0 else sp.eye(free_dofs.size, format="csr")

        mon = resolve_monitor(
            self.monitor,
            self.monitor_dir,
            self.telemetry_format,
            self.qoi_fn,
            self.checkpoint_fn,
            solver_name="NewtonRaphsonSolver",
        )
        active_max_iter = self.max_iter
        active_rtol = self.rtol
        active_atol = self.atol
        stopped_gracefully = False
        prev_res_norm: Optional[float] = None

        it = 0
        while it < active_max_iter:
            if mon is not None:
                overrides = mon.poll_controls()
                if overrides:
                    if "pseudo_dt" in overrides:
                        ctrl.apply_overrides(pseudo_dts=[overrides["pseudo_dt"]])
                        use_ptc = ctrl.pseudo_dts[0] is not None
                        if use_ptc and M_ff is None and free_dofs.size > 0:
                            M_full = self.assembler.assemble_mass(u=u, time=time)
                            M_sub = M_full[free_dofs, :][:, free_dofs].tocsr() if d_dofs.size > 0 else M_full
                            M_ff = M_sub if M_sub.nnz > 0 else sp.eye(free_dofs.size, format="csr")
                    if "max_iter" in overrides:
                        active_max_iter = max(1, int(overrides["max_iter"]))
                    if "rtol" in overrides:
                        active_rtol = float(overrides["rtol"])
                    if "atol" in overrides:
                        active_atol = float(overrides["atol"])
                    mon.maybe_checkpoint(u, it, overrides)
                    _emit_solver_log(f"  [control] applied live overrides: {sorted(overrides.keys())}", self.verbose)
                    if overrides.get("stop_gracefully"):
                        stopped_gracefully = True
                        break

            rebuild = use_ptc or (it % self.jacobian_rebuild_freq == 0) or (cached_J_ff is None and cached_lu is None)
            if rebuild:
                J, R = self.assembler.assemble_system(u=u, time=time)
                jacobian_builds += 1
            else:
                R = self.assembler.assemble_residual(u=u, time=time)
                J = None

            r_free = R[free_dofs]
            res_norm = float(np.linalg.norm(r_free))
            norms.append(res_norm)
            if not np.isfinite(res_norm):
                if mon is not None:
                    mon.finalize(state="failed", iteration=it, residual=res_norm, rel_residual=float("nan"), note="non-finite residual")
                self.last_info = NewtonInfo(
                    converged=False,
                    iterations=it,
                    residual_norms=norms,
                    jacobian_builds=jacobian_builds,
                )
                raise RuntimeError(
                    f"Newton-Raphson aborted at iteration {it}: residual norm is non-finite ({res_norm})."
                )
            if ref_norm is None:
                ref_norm = res_norm
            rel_norm = res_norm / max(ref_norm, 1e-30)

            if use_ptc and prev_res_norm is not None:
                ctrl.on_nonlinear_step(prev_res_norm, res_norm, [self.backend.last_solve_stats])
            prev_res_norm = res_norm

            if callback is not None:
                callback(it, res_norm, u.copy())

            if _is_residual_converged(res_norm, ref_norm, active_atol, active_rtol, it):
                _emit_solver_log(
                    f"Newton iter {it:3d}: ||R|| = {res_norm:.3e} "
                    f"(rel = {rel_norm:.3e}) [converged]",
                    self.verbose,
                )
                if mon is not None:
                    mon.finalize(state="converged", iteration=it, residual=res_norm, rel_residual=rel_norm, u=u)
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
                if use_ptc and M_ff is not None:
                    pdt_cur = ctrl.initialize_group_dt(0, J_ff, M_ff)
                    du_free_try: Optional[NDArray[np.float64]] = None
                    for attempt in range(4):
                        J_eff = (J_ff + (1.0 / pdt_cur) * M_ff).tocsr() if (pdt_cur is not None and pdt_cur > 0.0) else J_ff
                        try:
                            du_free_try = self.backend.solve_linear(J_eff, -r_free)
                            if not np.all(np.isfinite(du_free_try)):
                                raise RuntimeError("Non-finite Newton PTC update.")
                            ctrl.on_linear_success(0, self.backend.last_solve_stats)
                            break
                        except RuntimeError:
                            new_dt, can_retry = ctrl.on_linear_failure(0)
                            if attempt + 1 < 4 and can_retry and new_dt is not None:
                                pdt_cur = new_dt
                                continue
                            raise
                    assert du_free_try is not None
                    du_free = du_free_try
                elif self.jacobian_rebuild_freq > 1 and can_factorize:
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

            if not np.all(np.isfinite(du_free)):
                if mon is not None:
                    mon.finalize(state="failed", iteration=it, residual=res_norm, rel_residual=rel_norm, note="non-finite update")
                self.last_info = NewtonInfo(
                    converged=False,
                    iterations=it,
                    residual_norms=norms,
                    jacobian_builds=jacobian_builds,
                )
                raise RuntimeError(
                    f"Newton-Raphson aborted at iteration {it}: linear solve produced non-finite update."
                )

            # Machine-precision initial guess guard: if u0 is already at the exact root up to roundoff
            du_norm = float(np.linalg.norm(du_free)) if du_free.size > 0 else 0.0
            u_scale = max(float(np.linalg.norm(u[free_dofs])) if free_dofs.size > 0 else 0.0, 1.0)
            if du_norm <= 1e-14 * u_scale and res_norm <= active_atol:
                u[free_dofs] += du_free
                _emit_solver_log(
                    f"Newton iter {it:3d}: ||R|| = {res_norm:.3e} "
                    f"(||du|| = {du_norm:.3e}) [converged]",
                    self.verbose,
                )
                if mon is not None:
                    mon.finalize(state="converged", iteration=it, residual=res_norm, rel_residual=rel_norm, u=u)
                self.last_info = NewtonInfo(
                    converged=True,
                    iterations=it,
                    residual_norms=norms,
                    jacobian_builds=jacobian_builds,
                )
                return u

            alpha = 1.0
            if self.line_search:
                improved = False
                for _ in range(8):
                    u_try = u.copy()
                    u_try[free_dofs] += alpha * du_free
                    R_try = self.assembler.assemble_residual(u=u_try, time=time)
                    if float(np.linalg.norm(R_try[free_dofs])) < res_norm:
                        improved = True
                        break
                    alpha *= 0.5
                if not improved:
                    _SOLVER_LOGGER.warning(
                        f"NewtonRaphsonSolver line search did not decrease ||R|| at iter {it} "
                        f"(continuing with damped step alpha={alpha:.3g})."
                    )

            mode_tag = "PTC" if use_ptc else ("J" if rebuild else "LU-reuse")
            _emit_solver_log(
                f"Newton iter {it:3d}: ||R|| = {res_norm:.3e} "
                f"(rel = {rel_norm:.3e}) alpha={alpha:.3g} [{mode_tag}]",
                self.verbose,
            )

            u[free_dofs] += alpha * du_free
            if mon is not None:
                mon.record(
                    iteration=it,
                    phase="newton_ptc" if use_ptc else "newton",
                    residual=res_norm,
                    rel_residual=rel_norm,
                    delta_u_rel=(alpha * du_norm) / u_scale,
                    pseudo_dts=ctrl.pseudo_dts if use_ptc else None,
                    relaxations=[alpha],
                    linear_stats=[self.backend.last_solve_stats],
                    u=u,
                )
            it += 1

        if stopped_gracefully:
            R_stop = self.assembler.assemble_residual(u=u, time=time)
            final_norm = float(np.linalg.norm(R_stop[free_dofs]))
            norms.append(final_norm)
            final_rel = final_norm / max(ref_norm or final_norm, 1e-30)
            if mon is not None:
                mon.finalize(
                    state="stopped_gracefully",
                    iteration=it,
                    residual=final_norm,
                    rel_residual=final_rel,
                    u=u,
                    note="control.json stop_gracefully",
                )
            self.last_info = NewtonInfo(
                converged=False,
                iterations=it,
                residual_norms=norms,
                jacobian_builds=jacobian_builds,
                stopped_gracefully=True,
            )
            return u

        # Final check after last update
        R_final = self.assembler.assemble_residual(u=u, time=time)
        final_norm = float(np.linalg.norm(R_final[free_dofs]))
        norms.append(final_norm)
        final_rel = final_norm / ref_norm if ref_norm is not None else final_norm
        if callback is not None:
            callback(active_max_iter, final_norm, u.copy())
        converged = _is_residual_converged(final_norm, ref_norm, active_atol, active_rtol, active_max_iter)
        status = "converged" if converged else "FAILED"
        _emit_solver_log(
            f"Newton iter {active_max_iter:3d}: ||R|| = {final_norm:.3e} "
            f"(rel = {final_rel:.3e}) [{status}]",
            self.verbose,
        )
        if mon is not None:
            mon.finalize(
                state="converged" if converged else "failed",
                iteration=active_max_iter,
                residual=final_norm,
                rel_residual=final_rel,
                u=u,
            )
        self.last_info = NewtonInfo(
            converged=converged,
            iterations=active_max_iter,
            residual_norms=norms,
            jacobian_builds=jacobian_builds,
        )
        if not converged:
            raise RuntimeError(
                f"Newton-Raphson failed to converge in {active_max_iter} iterations "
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
        line_search: bool = False,
        strict_convergence: bool = True,
        adaptive: bool = False,
        dt_min: Optional[float] = None,
        dt_max: Optional[float] = None,
        time_rtol: float = 1e-3,
        time_atol: float = 1e-6,
        error_estimator: Literal["predictor_corrector", "step_doubling"] = "predictor_corrector",
        error_fields: Optional[Sequence[str]] = None,
        max_rejections: int = 12,
        monitor: Optional[SolverMonitor] = None,
        monitor_dir: Optional[Union[str, Path]] = None,
        telemetry_format: TelemetryFormat = "both",
        qoi_fn: Optional[Callable[[NDArray[np.float64]], Mapping[str, float]]] = None,
        checkpoint_fn: Optional[Callable[[NDArray[np.float64], int], None]] = None,
        verbose: bool = True,
    ) -> None:
        """Configure theta-method integration, optional adaptive time-stepping, and monitoring."""
        if not (0.0 < theta <= 1.0):
            raise ValueError(f"theta must be in (0, 1], got {theta}.")
        if max_newton_iter < 1:
            raise ValueError(f"max_newton_iter must be >= 1, got {max_newton_iter}.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"rtol and atol must be > 0, got rtol={rtol}, atol={atol}.")
        if time_rtol <= 0.0 or time_atol <= 0.0:
            raise ValueError(f"time_rtol and time_atol must be > 0, got {time_rtol}, {time_atol}.")
        if dt_min is not None and dt_min <= 0.0:
            raise ValueError(f"dt_min must be > 0, got {dt_min}.")
        if dt_max is not None and dt_max <= 0.0:
            raise ValueError(f"dt_max must be > 0, got {dt_max}.")
        if dt_min is not None and dt_max is not None and dt_min > dt_max:
            raise ValueError(f"dt_min ({dt_min}) must be <= dt_max ({dt_max}).")
        est_norm = error_estimator.lower()
        if est_norm not in ("predictor_corrector", "step_doubling"):
            raise ValueError(
                f"error_estimator must be 'predictor_corrector' or 'step_doubling'; got {error_estimator!r}."
            )
        if max_rejections < 1:
            raise ValueError(f"max_rejections must be >= 1, got {max_rejections}.")
        if error_fields is not None:
            known = set(assembler.dof_manager.fields.keys())
            for fname in error_fields:
                if fname not in known:
                    raise ValueError(f"Unknown field {fname!r} in error_fields; available: {sorted(known)}.")

        self.assembler = assembler
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.theta = float(theta)
        self.nonlinear = bool(nonlinear)
        self.max_newton_iter = int(max_newton_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.line_search = bool(line_search)
        self.strict_convergence = bool(strict_convergence)
        self.adaptive = bool(adaptive)
        self.dt_min = None if dt_min is None else float(dt_min)
        self.dt_max = None if dt_max is None else float(dt_max)
        self.time_rtol = float(time_rtol)
        self.time_atol = float(time_atol)
        self.error_estimator: str = est_norm
        self.error_fields: Optional[Tuple[str, ...]] = None if error_fields is None else tuple(error_fields)
        self.max_rejections = int(max_rejections)
        self.monitor = monitor
        self.monitor_dir = monitor_dir
        self.telemetry_format: TelemetryFormat = telemetry_format
        self.qoi_fn = qoi_fn
        self.checkpoint_fn = checkpoint_fn
        self.verbose = bool(verbose)
        self.last_info: Optional[TransientInfo] = None

    def _take_single_step(
        self,
        u_curr: NDArray[np.float64],
        t_old: float,
        step_dt: float,
        M: sp.csr_matrix,
        mass_is_dynamic: bool,
        bcs: Sequence[DirichletBC],
        *,
        step_label: str = "",
        u_guess: Optional[NDArray[np.float64]] = None,
        allow_linear_failure: bool = False,
    ) -> Tuple[NDArray[np.float64], int, float, bool, sp.csr_matrix]:
        """Advance one implicit theta-step from ``t_old`` to ``t_old + step_dt``."""
        theta = self.theta
        inv_dt = 1.0 / step_dt
        t_new = t_old + step_dt
        if mass_is_dynamic:
            t_mass = t_old + theta * step_dt
            M = self.assembler.assemble_mass(u=u_curr, time=t_mass)

        R_old = self.assembler.assemble_residual(u=u_curr, time=t_old) if theta < 1.0 else None
        d_dofs, d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=t_new)

        if not self.nonlinear:
            J_new, R_new0 = self.assembler.assemble_system(u=np.zeros_like(u_curr), time=t_new)
            A = (inv_dt * M + theta * J_new).tocsr()
            rhs = inv_dt * (M @ u_curr) - theta * R_new0
            if R_old is not None:
                rhs -= (1.0 - theta) * R_old

            A_ff, rhs_eff, _, _, _ = self.assembler.apply_dirichlet_elimination(
                A, rhs, bcs=bcs, time=t_new, lifting=True
            )
            try:
                u_free = self.backend.solve_linear(A_ff, rhs_eff)
            except RuntimeError:
                if allow_linear_failure:
                    return u_curr.copy(), 1, float("nan"), False, M
                raise
            if not np.all(np.isfinite(u_free)):
                if allow_linear_failure:
                    return u_curr.copy(), 1, float("nan"), False, M
                raise RuntimeError(
                    f"TransientSolver {step_label} (t={t_new:.6g}) failed: "
                    "linear solve produced non-finite values."
                )
            u_next = self.assembler.reconstruct_solution(u_free, free_dofs, d_dofs, d_vals)
            lin_res = float(np.linalg.norm(A_ff @ u_free - rhs_eff)) if free_dofs.size > 0 else 0.0
            return u_next, 1, lin_res, True, M

        u_next = u_curr.copy() if u_guess is None else u_guess.copy()
        if d_dofs.size > 0:
            u_next[d_dofs] = d_vals
        ref_norm: Optional[float] = None
        gnorm = 0.0
        newton_iters = 0
        step_converged = False
        for it in range(self.max_newton_iter):
            J_new, R_new = self.assembler.assemble_system(
                u=u_next, time=t_new, u_prev=u_curr, dt=step_dt
            )
            G = inv_dt * (M @ (u_next - u_curr)) + theta * R_new
            if R_old is not None:
                G += (1.0 - theta) * R_old
            g_free = G[free_dofs]
            gnorm = float(np.linalg.norm(g_free))
            newton_iters = it
            if not np.isfinite(gnorm):
                step_converged = False
                break
            if ref_norm is None:
                ref_norm = gnorm
            if _is_residual_converged(gnorm, ref_norm, self.atol, self.rtol, it):
                step_converged = True
                break
            J_G = (inv_dt * M + theta * J_new).tocsr()
            J_ff = J_G[free_dofs, :][:, free_dofs].tocsr() if d_dofs.size > 0 else J_G
            try:
                du_free = self.backend.solve_linear(J_ff, -g_free)
            except RuntimeError:
                if allow_linear_failure:
                    return u_curr.copy(), it + 1, float("nan"), False, M
                raise
            if not np.all(np.isfinite(du_free)):
                gnorm = float("nan")
                step_converged = False
                break
            du_norm = float(np.linalg.norm(du_free)) if du_free.size > 0 else 0.0
            u_scale = max(float(np.linalg.norm(u_next[free_dofs])) if free_dofs.size > 0 else 0.0, 1.0)
            if du_norm <= 1e-14 * u_scale and gnorm <= self.atol:
                u_next[free_dofs] += du_free
                step_converged = True
                break
            alpha = 1.0
            if self.line_search:
                improved = False
                for _ in range(8):
                    u_try = u_next.copy()
                    u_try[free_dofs] += alpha * du_free
                    R_try = self.assembler.assemble_residual(
                        u=u_try, time=t_new, u_prev=u_curr, dt=step_dt
                    )
                    G_try = inv_dt * (M @ (u_try - u_curr)) + theta * R_try
                    if R_old is not None:
                        G_try += (1.0 - theta) * R_old
                    if float(np.linalg.norm(G_try[free_dofs])) < gnorm:
                        improved = True
                        break
                    alpha *= 0.5
                if not improved:
                    _SOLVER_LOGGER.warning(
                        f"TransientSolver line search did not decrease ||G|| at {step_label}, "
                        f"Newton iter {it} (continuing with damped step alpha={alpha:.3g})."
                    )
            u_next[free_dofs] += alpha * du_free

        if not step_converged and np.isfinite(gnorm):
            R_final = self.assembler.assemble_residual(
                u=u_next, time=t_new, u_prev=u_curr, dt=step_dt
            )
            G_final = inv_dt * (M @ (u_next - u_curr)) + theta * R_final
            if R_old is not None:
                G_final += (1.0 - theta) * R_old
            gnorm = float(np.linalg.norm(G_final[free_dofs]))
            newton_iters = self.max_newton_iter
            step_converged = _is_residual_converged(
                gnorm, ref_norm, self.atol, self.rtol, self.max_newton_iter
            )
        return u_next, newton_iters, gnorm, step_converged, M

    def _compute_temporal_error_norm(
        self,
        err_vec: NDArray[np.float64],
        u_prev: NDArray[np.float64],
        u_next: NDArray[np.float64],
        diff_mask: NDArray[np.bool_],
        time_rtol: float,
    ) -> float:
        """Weighted RMS temporal error norm restricted to differential DOFs."""
        if not np.any(diff_mask):
            return 0.0
        scale = self.time_atol + time_rtol * np.maximum(np.abs(u_prev[diff_mask]), np.abs(u_next[diff_mask]))
        ratio = err_vec[diff_mask] / np.maximum(scale, 1e-30)
        return float(np.sqrt(np.mean(ratio * ratio)))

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
        for wf in self.assembler.weak_forms:
            if not getattr(wf, "supports_transient", True):
                raise NotImplementedError(
                    f"WeakForm '{wf.name}' has supports_transient=False and cannot be used with TransientSolver."
                )
        _check_pressure_nullspace_warning(self.assembler, bcs)
        if self.theta < 1.0:
            from awkt.weak_forms.euler import IncompressibleEulerForm

            if any(
                isinstance(wf, IncompressibleEulerForm) and getattr(wf, "stabilization", False)
                for wf in self.assembler.weak_forms
            ):
                _SOLVER_LOGGER.warning(
                    "TransientSolver with theta < 1.0 and stabilized IncompressibleEulerForm / "
                    "IncompressibleNavierStokesForm uses Backward-Euler SUPG/PSPG residual terms; "
                    "theta=1.0 is recommended for stabilized incompressible flow."
                )
        if dt <= 0.0 or t_end <= t0:
            raise ValueError("Require dt > 0 and t_end > t0.")
        raw_steps = (t_end - t0) / dt
        n_steps = max(1, int(np.ceil(raw_steps - 1e-12 * max(1.0, raw_steps))))
        actual_dt = (t_end - t0) / n_steps

        u_curr = np.array(u0, dtype=np.float64, copy=True)
        d0, v0, _ = self.assembler.dof_manager.collect_dirichlet(bcs, time=t0)
        if d0.size > 0:
            u_curr[d0] = v0

        # Evaluate initial mass matrix at (u_curr, t0); reassemble per step for dynamic mass properties
        M = self.assembler.assemble_mass(u=u_curr, time=t0)
        _mass_props = ("rho", "cp", "thickness", "area", "I_z", "I_y", "J", "eps_r")
        mass_is_dynamic = any(
            batch.material.is_field_dependent(prop)
            for batch in self.assembler._batches
            for prop in _mass_props
        )

        times = [float(t0)]
        snapshots = [u_curr.copy()]
        step_iterations: List[int] = []
        step_residuals: List[float] = []
        step_dts: List[float] = []
        step_errors: List[float] = []
        n_rejected_steps = 0
        all_converged = True
        first_failed_step: Optional[int] = None
        stopped_gracefully = False
        mon = resolve_monitor(
            self.monitor,
            self.monitor_dir,
            self.telemetry_format,
            self.qoi_fn,
            self.checkpoint_fn,
            solver_name="TransientSolver",
        )
        if callback is not None:
            callback(0, float(t0), u_curr.copy())

        if not self.adaptive:
            for step_idx in range(1, n_steps + 1):
                t_old = t0 + (step_idx - 1) * actual_dt
                t_new = t0 + step_idx * actual_dt
                u_next, n_it, gnorm, step_converged, M = self._take_single_step(
                    u_curr, t_old, actual_dt, M, mass_is_dynamic, bcs,
                    step_label=f"step {step_idx}/{n_steps}",
                )
                step_iterations.append(n_it)
                step_residuals.append(gnorm)
                step_dts.append(float(actual_dt))
                if not self.nonlinear:
                    _emit_solver_log(f"Step {step_idx:4d}/{n_steps}: t = {t_new:.4g}", self.verbose)
                else:
                    status = "converged" if step_converged else "FAILED"
                    _emit_solver_log(
                        f"Step {step_idx:4d}/{n_steps}: t = {t_new:.4g} | "
                        f"Newton iters = {n_it}, ||G|| = {gnorm:.3e} [{status}]",
                        self.verbose,
                    )
                if not step_converged:
                    all_converged = False
                    if first_failed_step is None:
                        first_failed_step = step_idx
                if not step_converged and self.strict_convergence:
                    self.last_info = TransientInfo(
                        converged=False,
                        step_iterations=step_iterations,
                        step_residuals=step_residuals,
                        step_dts=step_dts,
                        failed_step=step_idx,
                    )
                    raise RuntimeError(
                        f"TransientSolver failed to converge at step {step_idx}/{n_steps} "
                        f"(t={t_new:.4g}) in {self.max_newton_iter} Newton iterations "
                        f"(final ||G||={gnorm:.3e})."
                    )

                u_curr = u_next
                times.append(float(t_new))
                snapshots.append(u_curr.copy())
                if callback is not None:
                    callback(step_idx, float(t_new), u_curr.copy())
                if mon is not None:
                    mon.record(
                        iteration=step_idx,
                        phase="transient",
                        residual=gnorm,
                        rel_residual=gnorm / max(step_residuals[0] if step_residuals else 1.0, 1e-30),
                        sim_time=float(t_new),
                        dt=float(actual_dt),
                        linear_stats=[self.backend.last_solve_stats],
                        u=u_curr,
                    )
                    overrides = mon.poll_controls()
                    if overrides:
                        mon.maybe_checkpoint(u_curr, step_idx, overrides)
                        _emit_solver_log(f"  [control] applied live overrides: {sorted(overrides.keys())}", self.verbose)
                        if overrides.get("stop_gracefully"):
                            stopped_gracefully = True
                            break
        else:
            # Adaptive time-stepping with PI controller & DAE-safe differential-DOF error norm
            dt_lo = self.dt_min if self.dt_min is not None else min(dt * 1e-4, 1e-8)
            dt_hi = self.dt_max if self.dt_max is not None else (t_end - t0)
            active_dt_max = dt_hi
            active_time_rtol = self.time_rtol
            cur_dt = float(np.clip(dt, dt_lo, active_dt_max))
            order_p = 2 if abs(self.theta - 0.5) < 1e-6 else 1
            k_i = 0.7 / (order_p + 1.0)
            k_p = 0.4 / (order_p + 1.0)

            # Differential-DOF mask: rows with non-zero mass (excludes algebraic pressure in NS)
            dm = self.assembler.dof_manager
            m_row_norm = np.asarray(np.abs(M).sum(axis=1)).ravel()
            base_diff_mask = m_row_norm > 1e-30
            if self.error_fields is not None:
                field_mask = np.zeros(dm.n_dofs, dtype=bool)
                for fname in self.error_fields:
                    field_mask[dm.field_slices[fname]] = True
                base_diff_mask = base_diff_mask & field_mask

            t_curr = float(t0)
            step_idx = 0
            u_dot_prev: Optional[NDArray[np.float64]] = None
            dt_prev: Optional[float] = None
            err_prev: Optional[float] = None

            while t_curr < t_end - 1e-12 * max(1.0, abs(t_end - t0)):
                remaining = t_end - t_curr
                # Snap cleanly to t_end to avoid tiny sliver steps
                if remaining <= 1.05 * cur_dt:
                    try_dt = remaining
                else:
                    try_dt = min(cur_dt, active_dt_max)

                consec_rej = 0
                while True:
                    t_new = t_curr + try_dt
                    _, _, free_dofs = dm.collect_dirichlet(bcs, time=t_new)
                    free_mask = np.zeros(dm.n_dofs, dtype=bool)
                    free_mask[free_dofs] = True
                    diff_mask = base_diff_mask & free_mask

                    u_pred: Optional[NDArray[np.float64]] = None
                    if self.error_estimator == "predictor_corrector" and u_dot_prev is not None:
                        u_pred = u_curr + try_dt * u_dot_prev

                    if self.error_estimator == "step_doubling":
                        u_full, n_it_f, g_f, ok_f, M_f = self._take_single_step(
                            u_curr, t_curr, try_dt, M, mass_is_dynamic, bcs,
                            step_label=f"adaptive full (t={t_new:.4g})",
                            allow_linear_failure=True,
                        )
                        if ok_f:
                            half_dt = 0.5 * try_dt
                            u_mid, n_it_1, _, ok_1, M_1 = self._take_single_step(
                                u_curr, t_curr, half_dt, M, mass_is_dynamic, bcs,
                                step_label=f"adaptive half-1 (t={t_curr + half_dt:.4g})",
                                allow_linear_failure=True,
                            )
                        else:
                            ok_1 = False
                        if ok_f and ok_1:
                            u_half, n_it_2, g_2, ok_2, M_2 = self._take_single_step(
                                u_mid, t_curr + half_dt, half_dt, M_1, mass_is_dynamic, bcs,
                                step_label=f"adaptive half-2 (t={t_new:.4g})",
                                allow_linear_failure=True,
                            )
                        else:
                            ok_2 = False

                        step_ok = ok_f and ok_1 and ok_2
                        if step_ok:
                            u_cand = u_half
                            n_it = max(n_it_f, n_it_1, n_it_2)
                            gnorm = g_2
                            M_next = M_2
                            d_vec = (u_half - u_full) / float((2 ** order_p) - 1)
                            err_norm = self._compute_temporal_error_norm(
                                d_vec, u_curr, u_cand, diff_mask, active_time_rtol
                            )
                        else:
                            u_cand, n_it, gnorm, M_next, err_norm = u_curr, self.max_newton_iter, float("nan"), M, float("inf")
                    else:
                        u_cand, n_it, gnorm, step_ok, M_next = self._take_single_step(
                            u_curr, t_curr, try_dt, M, mass_is_dynamic, bcs,
                            step_label=f"adaptive step (t={t_new:.4g})",
                            u_guess=u_pred,
                            allow_linear_failure=True,
                        )
                        if step_ok:
                            if u_pred is not None:
                                if order_p == 2 and dt_prev is not None:
                                    denom = 3.0 * (1.0 + dt_prev / max(try_dt, 1e-30))
                                else:
                                    denom = 2.0
                                d_vec = (u_cand - u_pred) / denom
                                err_norm = self._compute_temporal_error_norm(
                                    d_vec, u_curr, u_cand, diff_mask, active_time_rtol
                                )
                            else:
                                # Startup step 1 (no previous u_dot yet): accept with neutral error
                                err_norm = 0.5
                        else:
                            err_norm = float("inf")

                    # Check acceptance: nonlinear/linear converged AND temporal error <= 1.0 (or at dt_lo)
                    accepted = step_ok and (err_norm <= 1.0 or try_dt <= dt_lo * (1.0 + 1e-9))
                    if accepted:
                        step_idx += 1
                        M = M_next
                        u_dot_prev = (u_cand - u_curr) / max(try_dt, 1e-30)
                        dt_prev = try_dt
                        u_curr = u_cand
                        t_curr = t_new

                        times.append(float(t_curr))
                        snapshots.append(u_curr.copy())
                        step_iterations.append(n_it)
                        step_residuals.append(gnorm)
                        step_dts.append(float(try_dt))
                        step_errors.append(float(err_norm))

                        _emit_solver_log(
                            f"Step {step_idx:4d}: t = {t_curr:.5g} (dt = {try_dt:.3e}) | "
                            f"err = {err_norm:.3e}, iters = {n_it}, ||G|| = {gnorm:.3e}",
                            self.verbose,
                        )

                        # Gustafsson PI step-size update
                        safe_err = max(err_norm, 1e-6)
                        if err_prev is not None:
                            fac = 0.9 * (safe_err ** (-k_i)) * (max(err_prev, 1e-6) ** k_p)
                        else:
                            fac = 0.9 * (safe_err ** (-1.0 / (order_p + 1.0)))
                        fac = float(np.clip(fac, 0.25, 2.0))

                        # Suppress growth when nonlinear or linear solver is straining
                        lin_st = self.backend.last_solve_stats
                        lin_strain = (lin_st is not None and lin_st.is_iterative and lin_st.effort_ratio > 0.60)
                        nl_strain = (self.nonlinear and n_it > int(0.6 * self.max_newton_iter))
                        if lin_strain or nl_strain:
                            fac = min(fac, 1.0)

                        cur_dt = float(np.clip(try_dt * fac, dt_lo, active_dt_max))
                        err_prev = safe_err

                        if callback is not None:
                            callback(step_idx, float(t_curr), u_curr.copy())
                        if mon is not None:
                            mon.record(
                                iteration=step_idx,
                                phase="transient_adaptive",
                                residual=gnorm,
                                rel_residual=gnorm / max(step_residuals[0] if step_residuals else 1.0, 1e-30),
                                sim_time=float(t_curr),
                                dt=float(try_dt),
                                time_error=float(err_norm),
                                linear_stats=[self.backend.last_solve_stats],
                                u=u_curr,
                            )
                            overrides = mon.poll_controls()
                            if overrides:
                                if "dt_max" in overrides:
                                    active_dt_max = max(dt_lo, float(overrides["dt_max"]))
                                if "time_rtol" in overrides:
                                    active_time_rtol = max(1e-12, float(overrides["time_rtol"]))
                                mon.maybe_checkpoint(u_curr, step_idx, overrides)
                                _emit_solver_log(
                                    f"  [control] applied live overrides: {sorted(overrides.keys())}",
                                    self.verbose,
                                )
                                if overrides.get("stop_gracefully"):
                                    stopped_gracefully = True
                        break

                    # Rejected step: halve dt (or PI shrink) and retry
                    n_rejected_steps += 1
                    consec_rej += 1
                    if consec_rej > self.max_rejections or try_dt <= dt_lo * (1.0 + 1e-9):
                        all_converged = False
                        first_failed_step = step_idx + 1
                        if mon is not None:
                            mon.finalize(
                                state="failed",
                                iteration=step_idx,
                                residual=gnorm,
                                rel_residual=1.0,
                                u=u_curr,
                                note=f"adaptive step rejected {consec_rej} times at t={t_curr:.4g}",
                            )
                        self.last_info = TransientInfo(
                            converged=False,
                            step_iterations=step_iterations,
                            step_residuals=step_residuals,
                            step_dts=step_dts,
                            step_errors=step_errors,
                            n_rejected_steps=n_rejected_steps,
                            failed_step=first_failed_step,
                        )
                        raise RuntimeError(
                            f"TransientSolver adaptive stepping failed at t={t_curr:.5g} "
                            f"after {consec_rej} consecutive rejections (dt={try_dt:.3e}, err={err_norm:.3e})."
                        )
                    shrink = 0.5 if not step_ok else float(np.clip(0.85 * (err_norm ** (-1.0 / (order_p + 1.0))), 0.25, 0.6))
                    try_dt = max(dt_lo, try_dt * shrink)
                    _emit_solver_log(
                        f"  [adaptive-dt] rejected step at t={t_curr:.5g} (err={err_norm:.3e}, ok={step_ok}); "
                        f"retrying with dt={try_dt:.3e}",
                        self.verbose,
                    )

                if stopped_gracefully:
                    break

        if mon is not None:
            last_r = step_residuals[-1] if step_residuals else 0.0
            mon.finalize(
                state="stopped_gracefully" if stopped_gracefully else ("converged" if all_converged else "failed"),
                iteration=len(step_residuals),
                residual=last_r,
                rel_residual=last_r / max(step_residuals[0] if step_residuals else 1.0, 1e-30),
                u=u_curr,
            )
        self.last_info = TransientInfo(
            converged=all_converged and not stopped_gracefully,
            step_iterations=step_iterations,
            step_residuals=step_residuals,
            step_dts=step_dts,
            step_errors=step_errors,
            n_rejected_steps=n_rejected_steps,
            failed_step=first_failed_step,
            stopped_gracefully=stopped_gracefully,
        )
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
        sigma: Optional[Union[float, complex]] = 0.0,
        time: float = 0.0,
        u0: Optional[NDArray[np.float64]] = None,
        symmetric: Optional[bool] = None,
        sign: float = 1.0,
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Assemble ``sign * J(u0)`` and ``M(u0)``, restrict to free DOFs, and compute modes.

        Args:
            n_modes: Number of eigenmodes to compute.
            bcs: Homogeneous Dirichlet boundary conditions defining constrained DOFs.
            sigma: Shift-invert target (real or complex).
            time: Evaluation time for time-dependent operators/BCs.
            u0: Optional linearization base state (e.g. steady flow solution for linear
                stability analysis). Defaults to ``None`` (linearized around zero).
            symmetric: If ``True``, use symmetric real solvers (`eigh`/`eigsh`); if
                ``False``, use non-symmetric complex shift-invert solvers (`eig`/`eigs`).
                When ``None`` (default), auto-detects symmetry from ``K_ff``.
            sign: Multiplier on the assembled Jacobian (`1.0` for modal `K phi = lambda M phi`,
                `-1.0` for stability `(-J(u0)) phi = lambda M phi`).

        Returns:
            ``(eigenvalues, modes)`` where ``modes`` has shape ``(n_dofs, n_conv)``
            with zeros at Dirichlet DOFs.
        """
        K = self.assembler.assemble_jacobian(u=u0, time=time)
        if sign != 1.0:
            K = sign * K
        M = self.assembler.assemble_mass(u=u0, time=time)
        d_dofs, _d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=time)
        # Restrict both K and M to free DOFs so Dirichlet constraints do not introduce spurious lambda=1 modes
        if d_dofs.size > 0:
            K_ff = K[free_dofs, :][:, free_dofs].tocsr()
            M_ff = M[free_dofs, :][:, free_dofs].tocsr()
        else:
            K_ff = K
            M_ff = M

        if symmetric is None:
            k_scale = float(np.max(np.abs(K_ff.data))) if K_ff.nnz > 0 else 0.0
            diff = (K_ff - K_ff.T).tocsr()
            diff.eliminate_zeros()
            asym = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
            is_sym = True if k_scale == 0.0 else (asym <= 1e-10 * k_scale)
        else:
            is_sym = bool(symmetric)

        evals, evecs_ff = self.backend.solve_eigen(
            K_ff, M_ff, n_modes=n_modes, sigma=sigma, symmetric=is_sym
        )
        modes = np.zeros((self.assembler.dof_manager.n_dofs, evals.size), dtype=evecs_ff.dtype)
        if evals.size > 0:
            modes[free_dofs, :] = evecs_ff
        return evals, modes

    def solve_stability(
        self,
        u0: NDArray[np.float64],
        n_modes: int = 6,
        bcs: Sequence[DirichletBC] = (),
        sigma: Optional[Union[float, complex]] = 0.0,
        sigmas: Optional[Sequence[Union[float, complex]]] = None,
        time: float = 0.0,
        max_abs_eig: float = 1e6,
    ) -> Tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """Linear stability analysis around steady state ``u0``: ``(-J(u0)) phi = lambda M phi``.

        Computes complex growth-rate eigenvalues ``lambda = Re(lambda) + i Im(lambda)``
        of perturbations ``u(t) = u0 + eps * phi * exp(lambda * t)``:
        - ``Re(lambda) < 0``: perturbations decay (linearly stable).
        - ``Re(lambda) > 0``: perturbations grow (unstable; ``Im(lambda) != 0`` marks a Hopf bifurcation).

        Supports scanning multiple complex shift targets ``sigmas`` (for example
        ``(0.0j, omega_est * 1j)``) in a single Jacobian/mass assembly pass and returns
        modes sorted by **descending real growth rate ``Re(lambda)``** so ``evals[0]``
        is always the most critical eigenvalue.
        """
        shift_list: Sequence[Optional[Union[float, complex]]] = (
            tuple(sigmas) if sigmas is not None else (sigma,)
        )
        from awkt.weak_forms.euler import IncompressibleEulerForm

        pspg_forms = [
            wf.name
            for wf in self.assembler.weak_forms
            if isinstance(wf, IncompressibleEulerForm)
            and getattr(wf, "stabilization", False)
            and getattr(wf, "pspg_scale", 0.0) > 0.0
        ]
        if pspg_forms:
            msg = (
                f"EigenSolver.solve_stability() detected PSPG-stabilized incompressible flow form(s) "
                f"{pspg_forms}. Equal-order PSPG adds artificial pressure-diffusion terms that can "
                "distort linear stability eigenvalues and critical Reynolds numbers; LBB-stable "
                "Taylor-Hood elements (e.g. Q2-Q1 / P2-P1 via Field('p', 1, order=1) with "
                "stabilization=False) are strongly recommended for hydrodynamic LSA."
            )
            _SOLVER_LOGGER.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        K = -self.assembler.assemble_jacobian(u=u0, time=time)
        M = self.assembler.assemble_mass(u=u0, time=time)
        d_dofs, _d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=time)
        if d_dofs.size > 0:
            K_ff = K[free_dofs, :][:, free_dofs].tocsr()
            M_ff = M[free_dofs, :][:, free_dofs].tocsr()
        else:
            K_ff = K
            M_ff = M

        collected_vals: List[complex] = []
        collected_vecs: List[NDArray[np.complex128]] = []
        for sig in shift_list:
            evals, evecs_ff = self.backend.solve_eigen(
                K_ff, M_ff, n_modes=n_modes, sigma=sig, symmetric=False
            )
            for j in range(evals.size):
                val = complex(evals[j])
                if not np.isfinite(val) or abs(val) >= max_abs_eig:
                    continue
                full_vec = np.zeros(self.assembler.dof_manager.n_dofs, dtype=np.complex128)
                full_vec[free_dofs] = evecs_ff[:, j]
                vec_norm = float(np.linalg.norm(full_vec))
                # Deduplicate only when both eigenvalue and eigenvector match (preserves degenerate modes)
                is_dup = False
                for existing_val, existing_vec in zip(collected_vals, collected_vecs):
                    if abs(val - existing_val) < 1e-5 * max(1.0, abs(val)):
                        ex_norm = float(np.linalg.norm(existing_vec))
                        if vec_norm > 0.0 and ex_norm > 0.0:
                            cos_sim = abs(np.vdot(existing_vec, full_vec)) / (ex_norm * vec_norm)
                            if cos_sim > 1.0 - 1e-3:
                                is_dup = True
                                break
                if is_dup:
                    continue
                collected_vals.append(val)
                collected_vecs.append(full_vec)

        if not collected_vals:
            return np.empty(0, dtype=np.complex128), np.empty(
                (self.assembler.dof_manager.n_dofs, 0), dtype=np.complex128
            )

        vals_arr = np.asarray(collected_vals, dtype=np.complex128)
        vecs_arr = np.column_stack(collected_vecs)
        order = np.argsort(np.real(vals_arr))[::-1]
        return vals_arr[order], vecs_arr[:, order]
