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

"""Unified Pseudo-Transient Continuation (PTC) & Switched Evolution Relaxation (SER) controller.

Shared across ``SegregatedCoupledSolver`` (per-group ``(pseudo_dt, relaxation)``)
and ``NewtonRaphsonSolver`` (monolithic PTC / Levenberg-Marquardt damping),
combining:
- Automatic matrix-norm initial step estimation (``estimate_auto_pseudo_dt``),
- Persistent per-group pseudo-time shrinking on linear-solver failure,
- Pre-emptive diagonal-dominance tightening when iterative solvers consume a
  high fraction of their iteration budget (``LinearSolveStats.effort_ratio``),
- Switched Evolution Relaxation (SER; Kelley & Keyes, 1998) growth when both
  nonlinear residual and linear solver effort are healthy, and
- Overshoot backtracking & limit-cycle / stagnation diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from awkt.solvers.backends import LinearSolveStats


def estimate_auto_pseudo_dt(
    J: sp.csr_matrix,
    M: Optional[sp.csr_matrix] = None,
    *,
    c0: float = 0.5,
    dt_min: float = 1e-8,
    dt_max: float = 1e4,
) -> float:
    """Estimate a dimensionally consistent initial pseudo-time step ``dt_0``.

    Matches the added diagonal mass shift ``(1 / dt_0) * ||M||_inf`` to
    ``(1 / c0) * ||J||_inf``, giving ``dt_0 = c0 * ||M||_inf / ||J||_inf``.
    When ``M`` is ``None`` or empty (zero norm), falls back to diagonal scaling
    using ``c0 / ||J||_inf`` (for identity/diagonal damping).
    """
    if J.shape[0] == 0:
        return 1.0
    j_norm = float(sp.linalg.norm(J, ord=np.inf)) if J.nnz > 0 else 0.0
    if not np.isfinite(j_norm) or j_norm <= 1e-30:
        return float(np.clip(1.0, dt_min, dt_max))

    if M is not None and M.nnz > 0:
        m_norm = float(sp.linalg.norm(M, ord=np.inf))
        if np.isfinite(m_norm) and m_norm > 1e-30:
            return float(np.clip(c0 * m_norm / j_norm, dt_min, dt_max))

    return float(np.clip(c0 / j_norm, dt_min, dt_max))


@dataclass
class ContinuationController:
    """Stateful per-group PTC/SER controller driven by linear & nonlinear feedback.

    Parameters
    ----------
    n_groups : int
        Number of field groups (1 for monolithic ``NewtonRaphsonSolver``).
    pseudo_dts : sequence of Optional[float]
        Initial per-group pseudo-time steps (``None`` disables PTC for that group;
        updated automatically if ``auto_init[g]`` is True).
    relaxations : sequence of float
        Base per-group under-relaxation factors in ``(0, 1]``.
    auto_init : sequence of bool, optional
        If True for group ``g``, ``initialize_group_dt`` computes ``dt_0`` from
        the first assembled ``(J, M)`` matrices.
    dt_min : float, default=1e-8
        Lower floor on ``pseudo_dt``; shrinking below this signals stagnation.
    dt_max : float, default=1e4
        Upper cap on SER pseudo-time growth.
    strain_effort_threshold : float, default=0.60
        If an iterative linear solver uses more than this fraction of ``max_it``,
        pre-emptively tighten ``pseudo_dt`` for the next sweep.
    easy_effort_threshold : float, default=0.35
        Allow SER growth only when iterative linear effort is below this fraction
        (always satisfied for direct solvers, whose ``effort_ratio == 0``).
    ser_growth_cap : float, default=2.0
        Maximum single-sweep SER growth factor on ``pseudo_dt``.
    growth_tol : float, default=1.20
        Outer-sweep residual ratio above which overshoot damping triggers.
    min_relaxation_scale : float, default=0.15
        Floor on the adaptive relaxation multiplier.
    """

    n_groups: int
    pseudo_dts: List[Optional[float]]
    relaxations: List[float]
    auto_init: List[bool] = field(default_factory=list)
    dt_min: float = 1e-8
    dt_max: float = 1e4
    strain_effort_threshold: float = 0.60
    easy_effort_threshold: float = 0.35
    ser_growth_cap: float = 2.0
    growth_tol: float = 1.20
    min_relaxation_scale: float = 0.15

    # Internal adaptive state
    relax_scale: float = 1.0
    _residual_history: List[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.pseudo_dts = [None if v is None else float(v) for v in self.pseudo_dts]
        self.relaxations = [float(v) for v in self.relaxations]
        if not self.auto_init:
            self.auto_init = [False] * self.n_groups
        else:
            self.auto_init = [bool(v) for v in self.auto_init]
        if len(self.pseudo_dts) != self.n_groups or len(self.relaxations) != self.n_groups:
            raise ValueError("pseudo_dts and relaxations lengths must match n_groups.")

    def initialize_group_dt(
        self,
        group_idx: int,
        J: sp.csr_matrix,
        M: Optional[sp.csr_matrix] = None,
        c0: float = 0.5,
    ) -> Optional[float]:
        """Auto-initialize ``pseudo_dts[group_idx]`` on first assembly if requested."""
        if self.auto_init[group_idx]:
            dt0 = estimate_auto_pseudo_dt(J, M, c0=c0, dt_min=self.dt_min, dt_max=self.dt_max)
            self.pseudo_dts[group_idx] = dt0
            self.auto_init[group_idx] = False
        return self.pseudo_dts[group_idx]

    def effective_relaxation(self, group_idx: int, ramp_factor: float = 1.0) -> float:
        """Return active under-relaxation factor for ``group_idx``."""
        return float(
            np.clip(self.relaxations[group_idx] * ramp_factor * self.relax_scale, 0.05, 1.0)
        )

    def on_linear_failure(self, group_idx: int) -> Tuple[Optional[float], bool]:
        """Persistently shrink ``pseudo_dts[group_idx]`` after a linear-solver failure.

        Returns ``(new_dt, can_retry)``. If ``new_dt`` hits ``dt_min``, returns
        ``can_retry=False``.
        """
        cur = self.pseudo_dts[group_idx]
        if cur is None:
            new_dt = max(self.dt_min, 1e-2)
            self.pseudo_dts[group_idx] = new_dt
            return new_dt, True
        new_dt = cur * 0.25
        if new_dt < self.dt_min:
            self.pseudo_dts[group_idx] = self.dt_min
            return self.dt_min, False
        self.pseudo_dts[group_idx] = new_dt
        return new_dt, True

    def on_linear_success(
        self, group_idx: int, stats: Optional[LinearSolveStats]
    ) -> Optional[str]:
        """Pre-emptively tighten ``pseudo_dts[group_idx]`` if iterative effort is high."""
        if stats is None or not stats.is_iterative:
            return None
        cur = self.pseudo_dts[group_idx]
        if cur is None:
            return None
        if stats.effort_ratio > self.strain_effort_threshold:
            new_dt = max(self.dt_min, cur * 0.70)
            self.pseudo_dts[group_idx] = new_dt
            return (
                f"group {group_idx} linear effort {stats.iterations}/{stats.max_iterations} "
                f"({100.0 * stats.effort_ratio:.0f}%); tightened pseudo_dt -> {new_dt:.3e}"
            )
        return None

    def on_nonlinear_step(
        self,
        prev_res: float,
        new_res: float,
        group_stats: Sequence[Optional[LinearSolveStats]],
    ) -> str:
        """Update SER ``pseudo_dts`` and ``relax_scale`` from outer residual progress.

        Returns a short status tag: ``"grow"``, ``"steady"``, ``"overshoot"``, or ``"stagnated"``.
        """
        self._residual_history.append(float(new_res))
        ratio = new_res / max(prev_res, 1e-30)

        if not np.isfinite(new_res) or ratio > self.growth_tol:
            self.relax_scale = max(self.min_relaxation_scale, 0.5 * self.relax_scale)
            for g in range(self.n_groups):
                if self.pseudo_dts[g] is not None:
                    self.pseudo_dts[g] = max(self.dt_min, 0.5 * float(self.pseudo_dts[g]))  # type: ignore[arg-type]
            return "overshoot"

        if ratio < 0.85:
            self.relax_scale = min(1.0, self.relax_scale * 1.15)
            ser_factor = min(self.ser_growth_cap, max(1.0, 1.0 / max(ratio, 1e-6)))
            for g in range(self.n_groups):
                if self.pseudo_dts[g] is None:
                    continue
                st = group_stats[g] if g < len(group_stats) else None
                if st is None or not st.is_iterative or st.effort_ratio < self.easy_effort_threshold:
                    self.pseudo_dts[g] = min(self.dt_max, float(self.pseudo_dts[g]) * ser_factor)  # type: ignore[arg-type]
            return "grow"

        return "steady"

    def detect_limit_cycle(self, window: int = 5, band_rel: float = 0.08) -> bool:
        """Return True if the last ``window`` residuals oscillate within a narrow band."""
        if len(self._residual_history) < window:
            return False
        recent = np.asarray(self._residual_history[-window:], dtype=np.float64)
        mean_r = float(np.mean(recent))
        if mean_r <= 0.0:
            return False
        spread = float(np.max(recent) - np.min(recent)) / mean_r
        return spread < band_rel

    def apply_overrides(
        self,
        *,
        pseudo_dts: Optional[Sequence[Optional[float]]] = None,
        relaxations: Optional[Sequence[float]] = None,
    ) -> None:
        """Apply live user overrides from ``control.json`` or a Python callback."""
        if pseudo_dts is not None:
            if len(pseudo_dts) == 1 and self.n_groups > 1:
                val = None if pseudo_dts[0] is None else float(pseudo_dts[0])
                self.pseudo_dts = [val] * self.n_groups
                self.auto_init = [False] * self.n_groups
            elif len(pseudo_dts) == self.n_groups:
                self.pseudo_dts = [None if v is None else float(v) for v in pseudo_dts]
                self.auto_init = [False] * self.n_groups
        if relaxations is not None:
            if len(relaxations) == 1 and self.n_groups > 1:
                self.relaxations = [float(relaxations[0])] * self.n_groups
                self.relax_scale = 1.0
            elif len(relaxations) == self.n_groups:
                self.relaxations = [float(v) for v in relaxations]
                self.relax_scale = 1.0
