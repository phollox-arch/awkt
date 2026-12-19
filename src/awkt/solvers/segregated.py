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

"""Segregated block-iterative coupled solver for multiphysics / RANS turbulence systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.assembly.assembler import Assembler
from awkt.dof.fields import DirichletBC
from awkt.solvers.backends import LinearBackend, LinearSolveStats, SciPyBackend
from awkt.solvers.continuation import ContinuationController
from awkt.solvers.monitor import SolverMonitor, TelemetryFormat, resolve_monitor
from awkt.solvers.problem import (
    _check_pressure_nullspace_warning,
    _emit_solver_log,
    _is_residual_converged,
)


@dataclass
class SegregatedInfo:
    """Convergence diagnostics returned by :class:`SegregatedCoupledSolver`."""

    converged: bool
    iterations: int
    residual_norms: List[float] = field(default_factory=list)
    stopped_gracefully: bool = False


class SegregatedCoupledSolver:
    """Block Gauss-Seidel / segregated Newton solver over coupled field groups.

    Shares one monolithic :class:`Assembler` and :class:`DOFManager`, updating each
    ``field_group`` (e.g., ``("v", "p")`` then ``("nu_tilde",)`` or ``("k", "omega")``)
    in turn with optional per-block under-relaxation, inner Newton sweeps, pseudo-time
    mass damping ``M / pseudo_dt``, and post-update field clipping bounds.
    """

    def __init__(
        self,
        assembler: Assembler,
        field_groups: Sequence[Sequence[str]],
        backend: Optional[LinearBackend] = None,
        backends: Optional[Sequence[Optional[LinearBackend]]] = None,
        max_iter: int = 50,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        relaxations: Optional[Sequence[float]] = None,
        pseudo_dts: Optional[Union[Literal["auto"], Sequence[Optional[Union[float, Literal["auto"]]]]]] = None,
        inner_iters: Optional[Sequence[int]] = None,
        field_bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
        adaptive_relaxation: bool = False,
        relaxation_ramp_iters: int = 0,
        growth_tol: float = 1.20,
        min_relaxation_scale: float = 0.15,
        warmup_groups: Optional[Sequence[int]] = None,
        warmup_iters: int = 0,
        monitor: Optional[SolverMonitor] = None,
        monitor_dir: Optional[Union[str, Path]] = None,
        telemetry_format: TelemetryFormat = "both",
        qoi_fn: Optional[Callable[[NDArray[np.float64]], Mapping[str, float]]] = None,
        checkpoint_fn: Optional[Callable[[NDArray[np.float64], int], None]] = None,
        verbose: bool = True,
    ) -> None:
        """Configure segregated field groups, per-group backends, relaxation, and damping."""
        if not field_groups:
            raise ValueError("field_groups must contain at least one group of field names.")
        n_grp = len(field_groups)
        known_fields = set(assembler.dof_manager.fields.keys())
        norm_groups = [tuple(g) for g in field_groups]
        for idx, grp in enumerate(norm_groups):
            if not grp:
                raise ValueError(f"field_groups[{idx}] must not be empty.")
            for fname in grp:
                if fname not in known_fields:
                    raise ValueError(
                        f"Unknown field {fname!r} in field_groups[{idx}]; available fields: {sorted(known_fields)}."
                    )

        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"rtol and atol must be > 0, got rtol={rtol}, atol={atol}.")
        if relaxation_ramp_iters < 0:
            raise ValueError(f"relaxation_ramp_iters must be >= 0, got {relaxation_ramp_iters}.")
        if growth_tol <= 1.0:
            raise ValueError(f"growth_tol must be > 1.0, got {growth_tol}.")
        if not (0.0 < min_relaxation_scale <= 1.0):
            raise ValueError(f"min_relaxation_scale must be in (0, 1], got {min_relaxation_scale}.")
        if warmup_iters < 0:
            raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters}.")

        default_backend: LinearBackend = backend if backend is not None else SciPyBackend()
        if backends is not None:
            if len(backends) != n_grp:
                raise ValueError(
                    f"Length of backends ({len(backends)}) must match field_groups ({n_grp})."
                )
            group_backends: List[LinearBackend] = [
                b if b is not None else default_backend for b in backends
            ]
        else:
            group_backends = [default_backend] * n_grp

        norm_warmup_groups: Tuple[int, ...] = ()
        if warmup_groups is not None:
            norm_warmup_groups = tuple(int(i) for i in warmup_groups)
            for idx in norm_warmup_groups:
                if idx < 0 or idx >= n_grp:
                    raise ValueError(
                        f"warmup_groups index {idx} out of range for {n_grp} field_groups."
                    )
        elif warmup_iters > 0:
            norm_warmup_groups = (0,)

        if relaxations is not None:
            if len(relaxations) != n_grp:
                raise ValueError(
                    f"Length of relaxations ({len(relaxations)}) must match field_groups ({n_grp})."
                )
            rel_list = [float(r) for r in relaxations]
            if any(r <= 0.0 for r in rel_list):
                raise ValueError(f"All relaxation factors must be > 0, got {rel_list}.")
        else:
            rel_list = [1.0] * n_grp

        auto_pdt_flags: List[bool] = [False] * n_grp
        if isinstance(pseudo_dts, str):
            if pseudo_dts.lower() != "auto":
                raise ValueError(f"pseudo_dts string must be 'auto', got {pseudo_dts!r}.")
            pdt_list: List[Optional[float]] = [None] * n_grp
            auto_pdt_flags = [True] * n_grp
        elif pseudo_dts is not None:
            if len(pseudo_dts) != n_grp:
                raise ValueError(
                    f"Length of pseudo_dts ({len(pseudo_dts)}) must match field_groups ({n_grp})."
                )
            pdt_list = []
            for idx, dt in enumerate(pseudo_dts):
                if isinstance(dt, str):
                    if dt.lower() != "auto":
                        raise ValueError(f"pseudo_dts[{idx}] string must be 'auto', got {dt!r}.")
                    pdt_list.append(None)
                    auto_pdt_flags[idx] = True
                elif dt is None:
                    pdt_list.append(None)
                else:
                    val = float(dt)
                    if val <= 0.0:
                        raise ValueError(f"All non-None pseudo_dts must be > 0, got {val}.")
                    pdt_list.append(val)
        else:
            pdt_list = [None] * n_grp

        if inner_iters is not None:
            if len(inner_iters) != n_grp:
                raise ValueError(
                    f"Length of inner_iters ({len(inner_iters)}) must match field_groups ({n_grp})."
                )
            in_list = [int(n) for n in inner_iters]
            if any(n < 1 for n in in_list):
                raise ValueError(f"All inner_iters entries must be >= 1, got {in_list}.")
        else:
            in_list = [1] * n_grp

        bounds_dict: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        if field_bounds is not None:
            for fname, (lo, hi) in field_bounds.items():
                if fname not in known_fields:
                    raise ValueError(
                        f"Unknown field {fname!r} in field_bounds; available fields: {sorted(known_fields)}."
                    )
                if lo is not None and hi is not None and float(lo) > float(hi):
                    raise ValueError(f"Invalid bounds for {fname!r}: lower={lo} > upper={hi}.")
                bounds_dict[fname] = (float(lo) if lo is not None else None, float(hi) if hi is not None else None)

        self.assembler = assembler
        self.field_groups = norm_groups
        self.backend: LinearBackend = default_backend
        self.backends: List[LinearBackend] = group_backends
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.relaxations = rel_list
        self.pseudo_dts = pdt_list
        self._auto_pdt_flags = auto_pdt_flags
        self.inner_iters = in_list
        self.field_bounds = bounds_dict
        self.adaptive_relaxation = bool(adaptive_relaxation)
        self.relaxation_ramp_iters = int(relaxation_ramp_iters)
        self.growth_tol = float(growth_tol)
        self.min_relaxation_scale = float(min_relaxation_scale)
        self.warmup_groups = norm_warmup_groups
        self.warmup_iters = int(warmup_iters)
        self.monitor = monitor
        self.monitor_dir = monitor_dir
        self.telemetry_format: TelemetryFormat = telemetry_format
        self.qoi_fn = qoi_fn
        self.checkpoint_fn = checkpoint_fn
        self.verbose = bool(verbose)
        self.last_info: Optional[SegregatedInfo] = None

    def _group_free_dofs(self, group: Sequence[str], free_mask: NDArray[np.bool_]) -> NDArray[np.int64]:
        """Collect sorted free global DOF indices belonging to fields in ``group``."""
        dm = self.assembler.dof_manager
        idx_chunks: list[NDArray[np.int64]] = []
        for fname in group:
            sl = dm.field_slices[fname]
            local = np.arange(sl.start, sl.stop, dtype=np.int64)
            idx_chunks.append(local[free_mask[local]])
        if not idx_chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(idx_chunks)

    def _apply_field_bounds(
        self, u: NDArray[np.float64], group: Sequence[str], free_mask: NDArray[np.bool_]
    ) -> None:
        """Enforce optional min/max clipping bounds on free DOFs in ``group``."""
        dm = self.assembler.dof_manager
        for fname in group:
            if fname not in self.field_bounds:
                continue
            lo, hi = self.field_bounds[fname]
            sl = dm.field_slices[fname]
            local = np.arange(sl.start, sl.stop, dtype=np.int64)
            f_idx = local[free_mask[local]]
            if lo is not None:
                u[f_idx] = np.maximum(u[f_idx], float(lo))
            if hi is not None:
                u[f_idx] = np.minimum(u[f_idx], float(hi))

    def solve(
        self,
        bcs: Sequence[DirichletBC] = (),
        u0: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        callback: Optional[Callable[[int, float, NDArray[np.float64]], None]] = None,
    ) -> NDArray[np.float64]:
        """Run segregated Gauss-Seidel / pseudo-transient iterations until global residual converges."""
        _check_pressure_nullspace_warning(self.assembler, bcs)
        n_dofs = self.assembler.dof_manager.n_dofs
        u = np.zeros(n_dofs, dtype=np.float64) if u0 is None else np.array(u0, dtype=np.float64, copy=True)
        d_dofs, d_vals, free_dofs = self.assembler.dof_manager.collect_dirichlet(bcs, time=time)
        if d_dofs.size > 0:
            u[d_dofs] = d_vals

        free_mask = np.zeros(n_dofs, dtype=bool)
        free_mask[free_dofs] = True
        group_dofs = [self._group_free_dofs(grp, free_mask) for grp in self.field_groups]
        needs_mass = any(dt is not None for dt in self.pseudo_dts) or any(self._auto_pdt_flags)
        M_global = self.assembler.assemble_mass(u=u, time=time) if needs_mass else None

        ctrl = ContinuationController(
            n_groups=len(self.field_groups),
            pseudo_dts=list(self.pseudo_dts),
            relaxations=list(self.relaxations),
            auto_init=list(self._auto_pdt_flags),
            growth_tol=self.growth_tol,
            min_relaxation_scale=self.min_relaxation_scale,
        )
        mon = resolve_monitor(
            self.monitor,
            self.monitor_dir,
            self.telemetry_format,
            self.qoi_fn,
            self.checkpoint_fn,
            solver_name="SegregatedCoupledSolver",
        )

        ref_norm: Optional[float] = None
        history: List[float] = []
        converged = False
        stopped_gracefully = False
        active_max_iter = self.max_iter
        active_rtol = self.rtol
        active_atol = self.atol
        last_group_stats: List[Optional[LinearSolveStats]] = [None] * len(self.field_groups)

        def _apply_live_controls(u_vec: NDArray[np.float64], step_idx: int) -> bool:
            nonlocal active_max_iter, active_rtol, active_atol, M_global
            if mon is None:
                return False
            overrides = mon.poll_controls()
            if not overrides:
                return False
            if "pseudo_dts" in overrides and isinstance(overrides["pseudo_dts"], list):
                ctrl.apply_overrides(pseudo_dts=overrides["pseudo_dts"])
                if M_global is None and any(v is not None for v in ctrl.pseudo_dts):
                    M_global = self.assembler.assemble_mass(u=u_vec, time=time)
            elif "pseudo_dt" in overrides:
                ctrl.apply_overrides(pseudo_dts=[overrides["pseudo_dt"]])
                if M_global is None and any(v is not None for v in ctrl.pseudo_dts):
                    M_global = self.assembler.assemble_mass(u=u_vec, time=time)
            if "relaxations" in overrides and isinstance(overrides["relaxations"], list):
                ctrl.apply_overrides(relaxations=overrides["relaxations"])
            elif "relaxation" in overrides:
                ctrl.apply_overrides(relaxations=[overrides["relaxation"]])
            if "max_iter" in overrides:
                active_max_iter = max(1, int(overrides["max_iter"]))
            if "rtol" in overrides:
                active_rtol = float(overrides["rtol"])
            if "atol" in overrides:
                active_atol = float(overrides["atol"])
            mon.maybe_checkpoint(u_vec, step_idx, overrides)
            _emit_solver_log(f"  [control] applied live overrides: {sorted(overrides.keys())}", self.verbose)
            return bool(overrides.get("stop_gracefully", False))

        def _solve_group_step(
            u_vec: NDArray[np.float64],
            grp_idx: int,
            eff_relax: float,
        ) -> float:
            """Execute ``inner_iters[grp_idx]`` Newton updates for one field group."""
            grp = self.field_groups[grp_idx]
            g_dofs = group_dofs[grp_idx]
            n_in = self.inner_iters[grp_idx]
            grp_backend = self.backends[grp_idx]
            if g_dofs.size == 0:
                return 0.0
            sq = 0.0
            for _ in range(n_in):
                J_full, R_cur = self.assembler.assemble_system(u=u_vec, time=time, active_fields=grp)
                J_gg_base = J_full[g_dofs, :][:, g_dofs].tocsr()
                r_g = R_cur[g_dofs]
                M_gg = M_global[g_dofs, :][:, g_dofs] if M_global is not None else None

                p_dt_try = ctrl.initialize_group_dt(grp_idx, J_gg_base, M_gg)
                max_tries = 4 if (self.adaptive_relaxation and p_dt_try is not None and M_gg is not None) else 1
                du_g: Optional[NDArray[np.float64]] = None
                last_err: Optional[Exception] = None
                for attempt in range(max_tries):
                    J_gg = (
                        (J_gg_base + (1.0 / p_dt_try) * M_gg).tocsr()
                        if (p_dt_try is not None and p_dt_try > 0.0 and M_gg is not None)
                        else J_gg_base
                    )
                    try:
                        du_g = grp_backend.solve_linear(J_gg, -r_g)
                        if not np.all(np.isfinite(du_g)):
                            raise RuntimeError(f"Non-finite linear update in group {grp}.")
                        last_group_stats[grp_idx] = grp_backend.last_solve_stats
                        if self.adaptive_relaxation:
                            msg = ctrl.on_linear_success(grp_idx, grp_backend.last_solve_stats)
                            if msg:
                                _emit_solver_log(f"  [adaptive] {msg}", self.verbose)
                        break
                    except RuntimeError as exc:
                        last_err = exc
                        last_group_stats[grp_idx] = grp_backend.last_solve_stats
                        if attempt + 1 < max_tries and self.adaptive_relaxation:
                            new_dt, can_retry = ctrl.on_linear_failure(grp_idx)
                            if can_retry and new_dt is not None:
                                p_dt_try = new_dt
                                _emit_solver_log(
                                    f"  [adaptive] group {grp} linear solve failed; retrying with persistent pseudo_dt={p_dt_try:.3e}",
                                    self.verbose,
                                )
                                continue
                        raise
                if du_g is None:
                    assert last_err is not None
                    raise last_err

                u_vec[g_dofs] += eff_relax * du_g
                sq += float(np.dot(du_g, du_g))
                self._apply_field_bounds(u_vec, grp, free_mask)
            return sq

        # Optional frozen-field warm-up sweeps (e.g., relax (v, p) into refined no-slip walls first)
        if self.warmup_iters > 0 and self.warmup_groups:
            for w_it in range(self.warmup_iters):
                if _apply_live_controls(u, w_it):
                    stopped_gracefully = True
                    break
                for g_idx in self.warmup_groups:
                    _solve_group_step(u, g_idx, ctrl.effective_relaxation(g_idx, 1.0))
                R_w = self.assembler.assemble_residual(u=u, time=time)
                rw_norm = float(np.linalg.norm(R_w[free_dofs]))
                _emit_solver_log(
                    f"Segregated warmup {w_it:2d}: ||R|| = {rw_norm:.3e}",
                    self.verbose,
                )
                if mon is not None:
                    mon.record(
                        iteration=w_it,
                        phase="warmup",
                        residual=rw_norm,
                        rel_residual=1.0,
                        pseudo_dts=ctrl.pseudo_dts,
                        relaxations=[ctrl.effective_relaxation(g) for g in range(len(self.field_groups))],
                        linear_stats=last_group_stats,
                        u=u,
                    )

        it = 0
        while (not stopped_gracefully) and (it < active_max_iter):
            if _apply_live_controls(u, it):
                stopped_gracefully = True
                break

            R_full = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_full[free_dofs]))
            if not np.isfinite(rnorm):
                history.append(rnorm)
                if mon is not None:
                    mon.finalize(state="failed", iteration=it, residual=rnorm, rel_residual=float("nan"), note="non-finite residual")
                self.last_info = SegregatedInfo(converged=False, iterations=it, residual_norms=history)
                raise RuntimeError(
                    f"SegregatedCoupledSolver aborted at iteration {it}: residual norm is non-finite ({rnorm})."
                )
            if ref_norm is None:
                ref_norm = rnorm
            history.append(rnorm)
            if callback is not None:
                callback(it, rnorm, u.copy())

            if _is_residual_converged(rnorm, ref_norm, active_atol, active_rtol, it):
                converged = True
                _emit_solver_log(
                    f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / max(ref_norm, 1e-30):.3e}) [converged]",
                    self.verbose,
                )
                if mon is not None:
                    mon.finalize(
                        state="converged",
                        iteration=it,
                        residual=rnorm,
                        rel_residual=rnorm / max(ref_norm, 1e-30),
                        u=u,
                    )
                break

            ramp = (
                0.35 + 0.65 * (it / self.relaxation_ramp_iters)
                if (self.relaxation_ramp_iters > 0 and it < self.relaxation_ramp_iters)
                else 1.0
            )
            u_saved = u.copy()

            step_norm_sq = 0.0
            for g_idx in range(len(self.field_groups)):
                eff_rel = ctrl.effective_relaxation(g_idx, ramp)
                step_norm_sq += _solve_group_step(u, g_idx, eff_rel)

            note = ""
            # Adaptive overshoot backtracking & SER continuation
            if self.adaptive_relaxation:
                R_trial = self.assembler.assemble_residual(u=u, time=time)
                r_trial = float(np.linalg.norm(R_trial[free_dofs]))
                if (not np.isfinite(r_trial)) or (r_trial > self.growth_tol * rnorm):
                    du_outer = u - u_saved
                    accepted = False
                    best_u = u_saved.copy()
                    best_r = rnorm
                    for bt in range(1, 5):
                        bt_scale = 0.5 ** bt
                        u_cand = u_saved + bt_scale * du_outer
                        if d_dofs.size > 0:
                            u_cand[d_dofs] = d_vals
                        for grp in self.field_groups:
                            self._apply_field_bounds(u_cand, grp, free_mask)
                        R_cand = self.assembler.assemble_residual(u=u_cand, time=time)
                        r_cand = float(np.linalg.norm(R_cand[free_dofs]))
                        if np.isfinite(r_cand) and r_cand < best_r:
                            best_r = r_cand
                            best_u = u_cand
                        if np.isfinite(r_cand) and r_cand <= self.growth_tol * rnorm:
                            u = u_cand
                            accepted = True
                            break
                    if not accepted:
                        u = best_u
                    ctrl.on_nonlinear_step(rnorm, r_trial, last_group_stats)
                    note = f"overshoot_damped(trial={r_trial:.3e})"
                    _emit_solver_log(
                        f"  [adaptive] overshoot damped (trial={r_trial:.3e} > {self.growth_tol:.2f}*{rnorm:.3e}); "
                        f"relax_scale={ctrl.relax_scale:.2f}, pseudo_dts={ctrl.pseudo_dts}",
                        self.verbose,
                    )
                else:
                    status_tag = ctrl.on_nonlinear_step(rnorm, r_trial, last_group_stats)
                    note = status_tag

            u_scale = max(float(np.linalg.norm(u[free_dofs])) if free_dofs.size > 0 else 0.0, 1.0)
            du_rel = float(np.linalg.norm(u[free_dofs] - u_saved[free_dofs])) / u_scale if free_dofs.size > 0 else 0.0

            if mon is not None:
                mon.record(
                    iteration=it,
                    phase="coupled",
                    residual=rnorm,
                    rel_residual=rnorm / max(ref_norm, 1e-30),
                    delta_u_rel=du_rel,
                    pseudo_dts=ctrl.pseudo_dts,
                    relaxations=[ctrl.effective_relaxation(g, ramp) for g in range(len(self.field_groups))],
                    linear_stats=last_group_stats,
                    u=u,
                    note=note,
                )

            if np.sqrt(step_norm_sq) <= 1e-14 * u_scale and rnorm <= active_atol:
                converged = True
                if mon is not None:
                    mon.finalize(
                        state="converged",
                        iteration=it,
                        residual=rnorm,
                        rel_residual=rnorm / max(ref_norm, 1e-30),
                        u=u,
                    )
                break

            _emit_solver_log(
                f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / max(ref_norm, 1e-30):.3e})",
                self.verbose,
            )
            it += 1

        if stopped_gracefully:
            R_stop = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_stop[free_dofs]))
            history.append(rnorm)
            if mon is not None:
                mon.finalize(
                    state="stopped_gracefully",
                    iteration=it,
                    residual=rnorm,
                    rel_residual=rnorm / max(ref_norm or rnorm, 1e-30),
                    u=u,
                    note="control.json stop_gracefully",
                )
            self.last_info = SegregatedInfo(
                converged=False,
                iterations=len(history) - 1,
                residual_norms=history,
                stopped_gracefully=True,
            )
            return u

        if not converged:
            R_final = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_final[free_dofs]))
            history.append(rnorm)
            assert ref_norm is not None
            if _is_residual_converged(rnorm, ref_norm, active_atol, active_rtol, active_max_iter):
                converged = True
                if mon is not None:
                    mon.finalize(
                        state="converged",
                        iteration=active_max_iter,
                        residual=rnorm,
                        rel_residual=rnorm / max(ref_norm, 1e-30),
                        u=u,
                    )
            else:
                if mon is not None:
                    mon.finalize(
                        state="failed",
                        iteration=active_max_iter,
                        residual=rnorm,
                        rel_residual=rnorm / max(ref_norm, 1e-30),
                        u=u,
                        note="max_iter reached",
                    )
                self.last_info = SegregatedInfo(converged=False, iterations=active_max_iter, residual_norms=history)
                raise RuntimeError(
                    f"SegregatedCoupledSolver failed to converge in {active_max_iter} iterations "
                    f"(final residual={rnorm:.3e})."
                )

        self.last_info = SegregatedInfo(converged=True, iterations=len(history) - 1, residual_norms=history)
        return u
