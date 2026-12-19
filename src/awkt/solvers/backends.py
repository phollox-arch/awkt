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

"""Linear algebra solver backends for SciPy and PETSc (petsc4py)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Dict, Literal, Mapping, Optional, Tuple, Union
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray


@dataclass
class LinearSolveStats:
    """Lightweight diagnostic summary recorded by ``LinearBackend.solve_linear``."""

    backend: str
    method: str
    converged: bool
    iterations: int
    max_iterations: int
    reason: str
    solve_time_s: float
    is_iterative: bool = False
    residual_norm: Optional[float] = None

    @property
    def effort_ratio(self) -> float:
        """Fraction of iterative budget consumed (0.0 for direct solvers)."""
        if not self.is_iterative or self.max_iterations <= 0:
            return 0.0
        return float(self.iterations) / float(self.max_iterations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "method": self.method,
            "converged": self.converged,
            "iterations": self.iterations,
            "max_iterations": self.max_iterations,
            "reason": self.reason,
            "solve_time_s": round(self.solve_time_s, 6),
            "is_iterative": self.is_iterative,
            "residual_norm": self.residual_norm,
        }


class LinearBackend(ABC):
    """Abstract linear system and eigenvalue solver backend."""

    last_solve_stats: Optional[LinearSolveStats] = None

    @abstractmethod
    def solve_linear(
        self, A: sp.csr_matrix, b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Solve ``A x = b`` and return ``x``."""

    @abstractmethod
    def solve_eigen(
        self,
        K: sp.csr_matrix,
        M: sp.csr_matrix,
        n_modes: int = 6,
        sigma: Optional[Union[float, complex]] = 0.0,
        symmetric: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Solve generalized eigenproblem ``K phi = lambda M phi``.

        Returns:
            ``(eigenvalues, eigenvectors)`` with eigenvectors of shape
            ``(n_free_dofs, n_modes)``. Returns real arrays when
            ``symmetric=True`` and complex arrays when ``symmetric=False``.
        """


SciPyMethod = Literal["spsolve", "splu", "cg", "gmres", "bicgstab"]
SciPyPreconditioner = Literal["none", "jacobi", "ilu"]
VALID_SCIPY_METHODS: Tuple[str, ...] = ("spsolve", "splu", "cg", "gmres", "bicgstab")
VALID_SCIPY_PRECONDITIONERS: Tuple[str, ...] = ("none", "jacobi", "ilu")


class SciPyBackend(LinearBackend):
    """SciPy sparse direct and iterative linear/eigenvalue backend."""

    def __init__(
        self,
        method: SciPyMethod = "spsolve",
        rtol: float = 1e-10,
        maxiter: int = 5000,
        preconditioner: SciPyPreconditioner = "jacobi",
    ) -> None:
        """Configure SciPy sparse solver (``'spsolve'``, ``'splu'``, ``'cg'``, ``'gmres'``, or ``'bicgstab'``)."""
        method_norm = method.lower()
        precond_norm = preconditioner.lower()
        if method_norm not in VALID_SCIPY_METHODS:
            raise ValueError(
                f"Unknown SciPy linear solver method {method!r}; expected one of {VALID_SCIPY_METHODS}."
            )
        if precond_norm not in VALID_SCIPY_PRECONDITIONERS:
            raise ValueError(
                f"Unknown SciPy preconditioner {preconditioner!r}; expected one of {VALID_SCIPY_PRECONDITIONERS}."
            )
        if rtol <= 0.0:
            raise ValueError(f"SciPyBackend rtol must be > 0, got {rtol}.")
        if maxiter < 1:
            raise ValueError(f"SciPyBackend maxiter must be >= 1, got {maxiter}.")
        self.method: str = method_norm
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.preconditioner: str = precond_norm
        self.last_solve_stats: Optional[LinearSolveStats] = None

    def _build_preconditioner(self, A: sp.csr_matrix) -> Optional[spla.LinearOperator]:
        """Construct a Jacobi or incomplete-LU preconditioner operator for iterative solvers."""
        n = A.shape[0]
        if self.preconditioner == "none":
            return None
        if self.preconditioner == "jacobi":
            diag = A.diagonal()
            inv_diag = np.where(np.abs(diag) > 1e-30, 1.0 / diag, 1.0)
            return spla.LinearOperator((n, n), matvec=lambda x: inv_diag * x, dtype=np.float64)
        if self.preconditioner == "ilu":
            ilu = spla.spilu(A.tocsc())
            return spla.LinearOperator((n, n), matvec=ilu.solve, dtype=np.float64)
        raise ValueError(f"Unknown preconditioner '{self.preconditioner}'.")

    def factorize(self, A: sp.csr_matrix) -> spla.SuperLU:
        """Compute a reusable SuperLU factorization of ``A`` for repeated back-solves."""
        return spla.splu(A.tocsc())

    def solve_linear(
        self, A: sp.csr_matrix, b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Solve ``A x = b`` using the configured SciPy sparse solver."""
        t0 = time.perf_counter()
        if A.shape[0] == 0:
            self.last_solve_stats = LinearSolveStats(
                backend="scipy",
                method=self.method,
                converged=True,
                iterations=0,
                max_iterations=1,
                reason="empty",
                solve_time_s=0.0,
                is_iterative=False,
            )
            return np.empty(0, dtype=np.float64)
        if self.method == "spsolve":
            x = np.asarray(spla.spsolve(A, b), dtype=np.float64)
            ok = bool(np.all(np.isfinite(x)))
            self.last_solve_stats = LinearSolveStats(
                backend="scipy",
                method="spsolve",
                converged=ok,
                iterations=1,
                max_iterations=1,
                reason="direct_ok" if ok else "non_finite",
                solve_time_s=time.perf_counter() - t0,
                is_iterative=False,
            )
            return x
        if self.method == "splu":
            x = np.asarray(self.factorize(A).solve(b), dtype=np.float64)
            ok = bool(np.all(np.isfinite(x)))
            self.last_solve_stats = LinearSolveStats(
                backend="scipy",
                method="splu",
                converged=ok,
                iterations=1,
                max_iterations=1,
                reason="direct_ok" if ok else "non_finite",
                solve_time_s=time.perf_counter() - t0,
                is_iterative=False,
            )
            return x

        M = self._build_preconditioner(A)
        iters = [0]

        def _count_cb(_arg: Any) -> None:
            iters[0] += 1

        if self.method == "cg":
            x, info = spla.cg(A, b, rtol=self.rtol, maxiter=self.maxiter, M=M, callback=_count_cb)
        elif self.method == "gmres":
            x, info = spla.gmres(
                A, b, rtol=self.rtol, maxiter=self.maxiter, M=M,
                callback=_count_cb, callback_type="pr_norm",
            )
        elif self.method == "bicgstab":
            x, info = spla.bicgstab(A, b, rtol=self.rtol, maxiter=self.maxiter, M=M, callback=_count_cb)
        else:
            raise ValueError(f"Unknown SciPy linear solver method '{self.method}'.")

        elapsed = time.perf_counter() - t0
        converged = info == 0 and bool(np.all(np.isfinite(x)))
        self.last_solve_stats = LinearSolveStats(
            backend="scipy",
            method=f"{self.method}+{self.preconditioner}",
            converged=converged,
            iterations=iters[0],
            max_iterations=self.maxiter,
            reason="converged" if converged else f"info={info}",
            solve_time_s=elapsed,
            is_iterative=True,
        )
        if info != 0:
            raise RuntimeError(f"SciPy {self.method} failed to converge (info={info}).")
        return np.asarray(x, dtype=np.float64)

    def solve_eigen(
        self,
        K: sp.csr_matrix,
        M: sp.csr_matrix,
        n_modes: int = 6,
        sigma: Optional[Union[float, complex]] = 0.0,
        symmetric: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Solve generalized eigenproblem ``K phi = lambda M phi`` (symmetric or non-symmetric)."""
        n = K.shape[0]
        if n == 0:
            raise ValueError("Cannot solve eigenproblem with 0 free DOFs.")
        k = min(int(n_modes), n)

        if symmetric:
            # For small matrices or k >= n - 1, dense generalized symmetric solver is exact & safe
            if n <= 128 or k >= n - 1:
                evals, evecs = la.eigh(K.toarray(), M.toarray())
                evals = np.asarray(np.real(evals), dtype=np.float64)
                evecs = np.asarray(np.real(evecs), dtype=np.float64)
                if sigma is not None:
                    sig_r = float(np.real(sigma))
                    nearest = np.argsort(np.abs(evals - sig_r))[:k]
                    idx = nearest[np.argsort(evals[nearest])]
                else:
                    idx = np.argsort(evals)[:k]
                return evals[idx], evecs[:, idx]

            # Symmetrize numerically before eigsh
            K_sym = 0.5 * (K + K.T)
            M_sym = 0.5 * (M + M.T)
            if sigma is not None:
                sigma_r = float(np.real(sigma))
                evals, evecs = spla.eigsh(K_sym, k=k, M=M_sym, sigma=sigma_r, which="LM")
            else:
                # Match dense/PETSc convention: return k smallest eigenvalues
                try:
                    evals, evecs = spla.eigsh(K_sym, k=k, M=M_sym, sigma=0.0, which="LM")
                except (RuntimeError, spla.ArpackError):
                    evals, evecs = spla.eigsh(K_sym, k=k, M=M_sym, which="SA")
            idx = np.argsort(evals)
            return np.asarray(evals[idx], dtype=np.float64), np.asarray(evecs[:, idx], dtype=np.float64)

        # Non-symmetric (possibly DAE-singular M) eigenproblem via QZ / shift-invert Arnoldi
        if n <= 256 or k >= n - 1:
            evals, evecs = la.eig(K.toarray(), M.toarray())
            evals = np.asarray(evals, dtype=np.complex128)
            evecs = np.asarray(evecs, dtype=np.complex128)
            finite_mask = np.isfinite(evals) & (np.abs(evals) < 1e12)
            evals = evals[finite_mask]
            evecs = evecs[:, finite_mask]
            if evals.size == 0:
                return np.empty(0, dtype=np.complex128), np.empty((n, 0), dtype=np.complex128)
            order = (
                np.argsort(np.abs(evals - complex(sigma)))
                if sigma is not None
                else np.argsort(np.real(evals))
            )
            sel = order[: min(k, evals.size)]
            return evals[sel], evecs[:, sel]

        if sigma is not None:
            sig = complex(sigma)
            if abs(sig.imag) < 1e-15:
                shift_mat = (K - float(sig.real) * M).tocsc()
                lu = spla.splu(shift_mat)
                linop = spla.LinearOperator(
                    (n, n), matvec=lambda x, lu=lu, M_op=M: lu.solve(M_op @ x), dtype=np.float64
                )
            else:
                shift_mat = (K.astype(np.complex128) - sig * M.astype(np.complex128)).tocsc()
                lu = spla.splu(shift_mat)
                linop = spla.LinearOperator(
                    (n, n), matvec=lambda x, lu=lu, M_op=M: lu.solve(M_op @ x), dtype=np.complex128
                )
            mu, evecs = spla.eigs(linop, k=k, which="LM")
            valid = np.isfinite(mu) & (np.abs(mu) > 1e-14)
            evals = sig + 1.0 / mu[valid]
            evecs = np.asarray(evecs[:, valid], dtype=np.complex128)
        else:
            evals, evecs = spla.eigs(K, k=k, M=M, which="LM")
            valid = np.isfinite(evals) & (np.abs(evals) < 1e12)
            evals = np.asarray(evals[valid], dtype=np.complex128)
            evecs = np.asarray(evecs[:, valid], dtype=np.complex128)

        return np.asarray(evals, dtype=np.complex128), np.asarray(evecs, dtype=np.complex128)


class PETScBackend(LinearBackend):
    """PETSc (petsc4py) linear solver and optional SLEPc eigenvalue backend."""

    def __init__(
        self,
        ksp_type: str = "gmres",
        pc_type: str = "ilu",
        rtol: float = 1e-10,
        atol: float = 1e-12,
        max_it: int = 5000,
        comm: Optional[Any] = None,
        petsc_options: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Configure PETSc KSP/PC options and MPI communicator (defaults to ``COMM_SELF``).

        Args:
            ksp_type: PETSc Krylov method (e.g. ``"gmres"``, ``"cg"``, ``"bcgs"``).
            pc_type: PETSc preconditioner (e.g. ``"ilu"``, ``"asm"``, ``"gamg"``, ``"lu"``).
            rtol: Relative residual tolerance.
            atol: Absolute residual tolerance.
            max_it: Maximum Krylov iterations.
            comm: Optional MPI communicator (defaults to ``PETSc.COMM_SELF``).
            petsc_options: Optional mapping of extra KSP/PC options (without leading
                ``-``), e.g. ``{"ksp_gmres_restart": 150, "pc_factor_levels": 1,
                "pc_factor_mat_ordering_type": "rcm", "pc_factor_shift_type": "nonzero"}``.
        """
        if not str(ksp_type).strip():
            raise ValueError("PETScBackend ksp_type must be a non-empty string.")
        if not str(pc_type).strip():
            raise ValueError("PETScBackend pc_type must be a non-empty string.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"PETScBackend rtol and atol must be > 0, got rtol={rtol}, atol={atol}.")
        if max_it < 1:
            raise ValueError(f"PETScBackend max_it must be >= 1, got {max_it}.")

        norm_opts: Dict[str, Any] = {}
        if petsc_options is not None:
            if not isinstance(petsc_options, Mapping):
                raise TypeError(f"petsc_options must be a mapping, got {type(petsc_options).__name__}.")
            for raw_k, val in petsc_options.items():
                key = str(raw_k).strip().lstrip("-")
                if not key:
                    raise ValueError("petsc_options keys must be non-empty strings.")
                norm_opts[key] = val

        try:
            from petsc4py import PETSc
        except ImportError as exc:
            raise ImportError(
                "petsc4py is required for PETScBackend. Install petsc4py "
                "(e.g., `pip install -e .[petsc]`)."
            ) from exc

        self._PETSc = PETSc
        self.ksp_type = ksp_type
        self.pc_type = pc_type
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_it = int(max_it)
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.petsc_options: Dict[str, Any] = norm_opts
        self.last_solve_stats: Optional[LinearSolveStats] = None

    def to_petsc_mat(self, A: sp.csr_matrix) -> Any:
        """Convert a SciPy CSR matrix into a ``PETSc.Mat``."""
        PETSc = self._PETSc
        A_csr = A.tocsr()
        indptr = np.ascontiguousarray(A_csr.indptr, dtype=PETSc.IntType)
        indices = np.ascontiguousarray(A_csr.indices, dtype=PETSc.IntType)
        data = np.ascontiguousarray(A_csr.data, dtype=PETSc.ScalarType)
        mat = PETSc.Mat().createAIJ(size=A_csr.shape, csr=(indptr, indices, data), comm=self.comm)
        mat.assemble()
        return mat

    def solve_linear(
        self, A: sp.csr_matrix, b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Solve ``A x = b`` using PETSc ``KSP``."""
        t0 = time.perf_counter()
        is_iter = self.ksp_type.lower() != "preonly"
        if A.shape[0] == 0:
            self.last_solve_stats = LinearSolveStats(
                backend="petsc",
                method=f"{self.ksp_type}+{self.pc_type}",
                converged=True,
                iterations=0,
                max_iterations=self.max_it if is_iter else 1,
                reason="empty",
                solve_time_s=0.0,
                is_iterative=is_iter,
            )
            return np.empty(0, dtype=np.float64)
        PETSc = self._PETSc
        mat = self.to_petsc_mat(A)
        rhs = PETSc.Vec().createWithArray(np.ascontiguousarray(b, dtype=PETSc.ScalarType), comm=self.comm)
        sol = mat.createVecRight()

        ksp = PETSc.KSP().create(comm=self.comm)
        try:
            ksp.setOperators(mat)
            ksp.setType(self.ksp_type)
            ksp.getPC().setType(self.pc_type)
            ksp.setTolerances(rtol=self.rtol, atol=self.atol, max_it=self.max_it)
            if self.petsc_options:
                prefix = f"awkt_{id(self)}_"
                ksp.setOptionsPrefix(prefix)
                opts = PETSc.Options(prefix)
                for opt_k, opt_v in self.petsc_options.items():
                    opts[opt_k] = opt_v
                try:
                    ksp.setFromOptions()
                finally:
                    for opt_k in self.petsc_options:
                        opts.delValue(opt_k)
            else:
                ksp.setFromOptions()
            ksp.solve(rhs, sol)

            reason = int(ksp.getConvergedReason())
            n_it = int(ksp.getIterationNumber())
            res_norm = float(ksp.getResidualNorm())
            elapsed = time.perf_counter() - t0
            self.last_solve_stats = LinearSolveStats(
                backend="petsc",
                method=f"{self.ksp_type}+{self.pc_type}",
                converged=(reason > 0),
                iterations=n_it if is_iter else 1,
                max_iterations=self.max_it if is_iter else 1,
                reason=f"ksp_{reason}",
                solve_time_s=elapsed,
                is_iterative=is_iter,
                residual_norm=res_norm,
            )
            if reason < 0:
                raise RuntimeError(f"PETSc KSP diverged with reason code {reason}.")
            result = np.array(sol.getArray(readonly=True), dtype=np.float64)
        finally:
            ksp.destroy()
            sol.destroy()
            rhs.destroy()
            mat.destroy()
        return result

    def _solve_eigen_real_complex_shift(
        self,
        K: sp.csr_matrix,
        M: sp.csr_matrix,
        n_modes: int,
        sigma: complex,
        symmetric: bool,
        SLEPc: Any,
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Solve ``K phi = lambda M phi`` near complex shift ``sigma`` using real-scalar PETSc/SLEPc.

        Maps ``(K - (sr + i*si)*M)(u + i*v) = (M u + i*M v) / mu`` onto the equivalent real
        ``2n x 2n`` block shift-invert operator ``[[K - sr*M, si*M], [-si*M, K - sr*M]]^{-1} diag(M, M)``.
        """
        PETSc = self._PETSc
        n = K.shape[0]
        if n == 0:
            out_dtype = np.float64 if symmetric else np.complex128
            return np.empty(0, dtype=out_dtype), np.empty((0, 0), dtype=out_dtype)

        sr = float(np.real(sigma))
        si = float(np.imag(sigma))
        K_sr = (K - sr * M).tocsr()
        siM = (si * M).tocsr()
        A_shift = sp.bmat([[K_sr, siM], [-siM, K_sr]], format="csr")
        M_2 = sp.bmat([[M, None], [None, M]], format="csr")

        A_p = self.to_petsc_mat(A_shift)
        M2_p = self.to_petsc_mat(M_2)
        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOperators(A_p)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.setFromOptions()
        ksp.setUp()
        tmp = A_p.createVecRight()

        class _BlockShiftInvCtx:
            """Apply real 2n x 2n shift-invert action y = A_shift^{-1} M_2 x."""

            def mult(self, _mat: Any, x: Any, y: Any) -> None:
                """Compute matrix-vector action inside Krylov iteration."""
                M2_p.mult(x, tmp)
                ksp.solve(tmp, y)

        T_p = PETSc.Mat().createPython([2 * n, 2 * n], context=_BlockShiftInvCtx(), comm=self.comm)
        T_p.setUp()

        eps = SLEPc.EPS().create(comm=self.comm)
        eps.setOperators(T_p)
        eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
        eps.setWhichEigenpairs(SLEPc.EPS.Which.LARGEST_MAGNITUDE)
        eps.setDimensions(nev=min(2 * n_modes + 4, 2 * n))
        eps.setFromOptions()
        eps.solve()

        n_conv = eps.getConverged()
        vr = T_p.createVecRight()
        vi = T_p.createVecRight()
        cands: list[Tuple[float, complex, NDArray[np.complex128]]] = []
        for i in range(n_conv):
            mu = complex(eps.getEigenpair(i, vr, vi))
            if abs(mu) <= 1e-14:
                continue
            z = vr.getArray(readonly=True) + 1j * vi.getArray(readonly=True)
            u_vec = z[:n]
            v_vec = z[n:]
            branches = (
                (sigma + 1.0 / mu, u_vec + 1j * v_vec),
                (sigma.conjugate() + 1.0 / mu, u_vec - 1j * v_vec),
            )
            best_res = np.inf
            best_pair: Optional[Tuple[complex, NDArray[np.complex128]]] = None
            for lam_try, w_try in branches:
                nw = float(np.linalg.norm(w_try))
                if nw <= 1e-14:
                    continue
                w_unit = w_try / nw
                Kw = K @ w_unit
                Mw = M @ w_unit
                denom = float(np.linalg.norm(Kw)) + abs(lam_try) * float(np.linalg.norm(Mw)) + 1e-16
                rel_res = float(np.linalg.norm(Kw - lam_try * Mw)) / denom
                if rel_res < best_res:
                    best_res = rel_res
                    best_pair = (complex(lam_try), w_unit)
            if best_pair is not None and best_res < 1e-5:
                lam_sel, w_sel = best_pair
                # Deduplicate identical eigenvalues (especially real modes hit on both conjugate branches)
                if any(abs(lam_sel - ex_lam) <= 1e-7 * max(1.0, abs(lam_sel)) for _, ex_lam, _ in cands):
                    continue
                cands.append((abs(lam_sel - sigma), lam_sel, w_sel))

        vr.destroy()
        vi.destroy()
        eps.destroy()
        T_p.destroy()
        tmp.destroy()
        ksp.destroy()
        M2_p.destroy()
        A_p.destroy()

        cands.sort(key=lambda item: item[0])
        selected = cands[:n_modes]
        if not selected:
            out_dtype = np.float64 if symmetric else np.complex128
            return np.empty(0, dtype=out_dtype), np.empty((n, 0), dtype=out_dtype)

        evals_c = np.array([item[1] for item in selected], dtype=np.complex128)
        evecs_c = np.column_stack([item[2] for item in selected]).astype(np.complex128, copy=False)
        order = np.argsort(np.real(evals_c))
        evals_c = evals_c[order]
        evecs_c = evecs_c[:, order]
        if symmetric:
            return np.real(evals_c), np.real(evecs_c)
        return evals_c, evecs_c

    def solve_eigen(
        self,
        K: sp.csr_matrix,
        M: sp.csr_matrix,
        n_modes: int = 6,
        sigma: Optional[Union[float, complex]] = 0.0,
        symmetric: bool = True,
    ) -> Tuple[NDArray[Any], NDArray[Any]]:
        """Solve generalized eigenproblem ``K phi = lambda M phi`` via SLEPc (Hermitian or non-Hermitian)."""
        try:
            from slepc4py import SLEPc
        except ImportError as exc:
            raise ImportError(
                "slepc4py is required for PETScBackend.solve_eigen. "
                "Use SciPyBackend for eigenvalues or install slepc4py (`pip install -e .[slepc]`)."
            ) from exc

        is_complex_petsc = np.issubdtype(self._PETSc.ScalarType, np.complexfloating)
        if sigma is not None and not is_complex_petsc and abs(float(np.imag(sigma))) > 0.0:
            return self._solve_eigen_real_complex_shift(
                K, M, n_modes=n_modes, sigma=complex(sigma), symmetric=symmetric, SLEPc=SLEPc
            )

        K_mat = self.to_petsc_mat(K)
        M_mat = self.to_petsc_mat(M)

        eps = SLEPc.EPS().create(comm=self.comm)
        eps.setOperators(K_mat, M_mat)
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP if symmetric else SLEPc.EPS.ProblemType.GNHEP)
        eps.setDimensions(nev=n_modes)
        if sigma is not None:
            eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
            eps.setTarget(complex(sigma) if (not symmetric and is_complex_petsc) else float(np.real(sigma)))
            st = eps.getST()
            st.setType(SLEPc.ST.Type.SINVERT)
        else:
            eps.setWhichEigenpairs(SLEPc.EPS.Which.SMALLEST_REAL)
        eps.setFromOptions()
        eps.solve()

        n_conv = min(eps.getConverged(), n_modes)
        out_dtype = np.float64 if symmetric else np.complex128
        evals = np.empty(n_conv, dtype=out_dtype)
        evecs = np.empty((K.shape[0], n_conv), dtype=out_dtype)
        vr = K_mat.createVecRight()
        vi = K_mat.createVecRight()
        for i in range(n_conv):
            val = eps.getEigenpair(i, vr, vi)
            if symmetric:
                evals[i] = float(np.real(val))
                evecs[:, i] = np.real(vr.getArray(readonly=True))
            else:
                evals[i] = complex(val)
                evecs[:, i] = vr.getArray(readonly=True) + 1j * vi.getArray(readonly=True)

        vr.destroy()
        vi.destroy()
        eps.destroy()
        K_mat.destroy()
        M_mat.destroy()
        idx = np.argsort(np.real(evals))
        return evals[idx], evecs[:, idx]
