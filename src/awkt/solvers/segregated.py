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
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from numpy.typing import NDArray

from awkt.assembly.assembler import Assembler
from awkt.dof.fields import DirichletBC
from awkt.solvers.backends import LinearBackend, SciPyBackend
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
        max_iter: int = 50,
        rtol: float = 1e-7,
        atol: float = 1e-9,
        relaxations: Optional[Sequence[float]] = None,
        pseudo_dts: Optional[Sequence[Optional[float]]] = None,
        inner_iters: Optional[Sequence[int]] = None,
        field_bounds: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None,
        verbose: bool = True,
    ) -> None:
        """Configure segregated field groups, relaxation factors, and tolerances."""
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

        if pseudo_dts is not None:
            if len(pseudo_dts) != n_grp:
                raise ValueError(
                    f"Length of pseudo_dts ({len(pseudo_dts)}) must match field_groups ({n_grp})."
                )
            pdt_list = [float(dt) if dt is not None else None for dt in pseudo_dts]
            if any(dt is not None and dt <= 0.0 for dt in pdt_list):
                raise ValueError(f"All non-None pseudo_dts must be > 0, got {pdt_list}.")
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
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.relaxations = rel_list
        self.pseudo_dts = pdt_list
        self.inner_iters = in_list
        self.field_bounds = bounds_dict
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
        M_global = (
            self.assembler.assemble_mass(u=u, time=time)
            if any(dt is not None for dt in self.pseudo_dts)
            else None
        )

        ref_norm: Optional[float] = None
        history: List[float] = []
        converged = False

        for it in range(self.max_iter):
            R_full = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_full[free_dofs]))
            if not np.isfinite(rnorm):
                history.append(rnorm)
                self.last_info = SegregatedInfo(converged=False, iterations=it, residual_norms=history)
                raise RuntimeError(
                    f"SegregatedCoupledSolver aborted at iteration {it}: residual norm is non-finite ({rnorm})."
                )
            if ref_norm is None:
                ref_norm = rnorm
            history.append(rnorm)
            if callback is not None:
                callback(it, rnorm, u.copy())

            if _is_residual_converged(rnorm, ref_norm, self.atol, self.rtol, it):
                converged = True
                _emit_solver_log(
                    f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / max(ref_norm, 1e-30):.3e}) [converged]",
                    self.verbose,
                )
                break

            step_norm_sq = 0.0
            for grp, g_dofs, relax, p_dt, n_in in zip(
                self.field_groups, group_dofs, self.relaxations, self.pseudo_dts, self.inner_iters
            ):
                if g_dofs.size == 0:
                    continue
                for _ in range(n_in):
                    J_full, R_cur = self.assembler.assemble_system(u=u, time=time, active_fields=grp)
                    J_gg = J_full[g_dofs, :][:, g_dofs].tocsr()
                    if p_dt is not None and p_dt > 0.0 and M_global is not None:
                        J_gg = (J_gg + (1.0 / p_dt) * M_global[g_dofs, :][:, g_dofs]).tocsr()
                    r_g = R_cur[g_dofs]
                    du_g = self.backend.solve_linear(J_gg, -r_g)
                    if not np.all(np.isfinite(du_g)):
                        self.last_info = SegregatedInfo(converged=False, iterations=it, residual_norms=history)
                        raise RuntimeError(
                            f"SegregatedCoupledSolver aborted at iteration {it}: non-finite update in group {grp}."
                        )
                    u[g_dofs] += relax * du_g
                    step_norm_sq += float(np.dot(du_g, du_g))
                    self._apply_field_bounds(u, grp, free_mask)

            u_scale = max(float(np.linalg.norm(u[free_dofs])) if free_dofs.size > 0 else 0.0, 1.0)
            if np.sqrt(step_norm_sq) <= 1e-14 * u_scale and rnorm <= self.atol:
                converged = True
                break

            _emit_solver_log(
                f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / max(ref_norm, 1e-30):.3e})",
                self.verbose,
            )

        if not converged:
            R_final = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_final[free_dofs]))
            history.append(rnorm)
            assert ref_norm is not None
            if _is_residual_converged(rnorm, ref_norm, self.atol, self.rtol, self.max_iter):
                converged = True
            else:
                self.last_info = SegregatedInfo(converged=False, iterations=self.max_iter, residual_norms=history)
                raise RuntimeError(
                    f"SegregatedCoupledSolver failed to converge in {self.max_iter} iterations "
                    f"(final residual={rnorm:.3e})."
                )

        self.last_info = SegregatedInfo(converged=True, iterations=len(history) - 1, residual_norms=history)
        return u
