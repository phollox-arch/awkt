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
        self.assembler = assembler
        self.field_groups = [tuple(g) for g in field_groups]
        self.backend: LinearBackend = backend if backend is not None else SciPyBackend()
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.relaxations = (
            [float(r) for r in relaxations] if relaxations is not None else [1.0] * n_grp
        )
        self.pseudo_dts = (
            [float(dt) if dt is not None else None for dt in pseudo_dts]
            if pseudo_dts is not None
            else [None] * n_grp
        )
        self.inner_iters = (
            [int(n) for n in inner_iters] if inner_iters is not None else [1] * n_grp
        )
        self.field_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = (
            dict(field_bounds) if field_bounds is not None else {}
        )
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
            if ref_norm is None:
                ref_norm = max(rnorm, 1e-16)
            history.append(rnorm)
            if callback is not None:
                callback(it, rnorm, u)

            if rnorm <= self.atol or rnorm <= self.rtol * ref_norm:
                converged = True
                if self.verbose:
                    print(f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / ref_norm:.3e}) [converged]")
                break

            for grp, g_dofs, relax, p_dt, n_in in zip(
                self.field_groups, group_dofs, self.relaxations, self.pseudo_dts, self.inner_iters
            ):
                if g_dofs.size == 0:
                    continue
                for _ in range(n_in):
                    J_full, R_cur = self.assembler.assemble_system(u=u, time=time)
                    J_gg = J_full[g_dofs, :][:, g_dofs].tocsr()
                    if p_dt is not None and p_dt > 0.0 and M_global is not None:
                        J_gg = (J_gg + (1.0 / p_dt) * M_global[g_dofs, :][:, g_dofs]).tocsr()
                    r_g = R_cur[g_dofs]
                    du_g = self.backend.solve_linear(J_gg, -r_g)
                    u[g_dofs] += relax * du_g
                    self._apply_field_bounds(u, grp, free_mask)

            if self.verbose:
                print(f"Segregated iter {it:3d}: ||R|| = {rnorm:.3e} (rel = {rnorm / ref_norm:.3e})")

        if not converged:
            R_final = self.assembler.assemble_residual(u=u, time=time)
            rnorm = float(np.linalg.norm(R_final[free_dofs]))
            history.append(rnorm)
            assert ref_norm is not None
            if rnorm <= self.atol or rnorm <= self.rtol * ref_norm:
                converged = True
            else:
                self.last_info = SegregatedInfo(converged=False, iterations=self.max_iter, residual_norms=history)
                raise RuntimeError(
                    f"SegregatedCoupledSolver failed to converge in {self.max_iter} iterations "
                    f"(final residual={rnorm:.3e})."
                )

        self.last_info = SegregatedInfo(converged=True, iterations=len(history) - 1, residual_norms=history)
        return u
