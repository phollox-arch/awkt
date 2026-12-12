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
from typing import Any, Literal, Optional, Tuple, Union
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray


class LinearBackend(ABC):
    """Abstract linear system and eigenvalue solver backend."""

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
        if A.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.method == "spsolve":
            return np.asarray(spla.spsolve(A, b), dtype=np.float64)
        if self.method == "splu":
            return np.asarray(self.factorize(A).solve(b), dtype=np.float64)

        M = self._build_preconditioner(A)
        if self.method == "cg":
            x, info = spla.cg(A, b, rtol=self.rtol, maxiter=self.maxiter, M=M)
        elif self.method == "gmres":
            x, info = spla.gmres(A, b, rtol=self.rtol, maxiter=self.maxiter, M=M)
        elif self.method == "bicgstab":
            x, info = spla.bicgstab(A, b, rtol=self.rtol, maxiter=self.maxiter, M=M)
        else:
            raise ValueError(f"Unknown SciPy linear solver method '{self.method}'.")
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
                idx = np.argsort(np.real(evals))[:k]
                return np.real(evals[idx]), np.real(evecs[:, idx])

            # Symmetrize numerically before eigsh
            K_sym = 0.5 * (K + K.T)
            M_sym = 0.5 * (M + M.T)
            sigma_r = float(np.real(sigma)) if sigma is not None else None
            evals, evecs = spla.eigsh(K_sym, k=k, M=M_sym, sigma=sigma_r, which="LM")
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
    ) -> None:
        """Configure PETSc KSP/PC options and MPI communicator (defaults to ``COMM_SELF``)."""
        try:
            from petsc4py import PETSc
        except ImportError as exc:
            raise ImportError(
                "petsc4py is required for PETScBackend. Install petsc4py "
                "(e.g., `pip install -e .[petsc]`)."
            ) from exc

        if not str(ksp_type).strip():
            raise ValueError("PETScBackend ksp_type must be a non-empty string.")
        if not str(pc_type).strip():
            raise ValueError("PETScBackend pc_type must be a non-empty string.")
        if rtol <= 0.0 or atol <= 0.0:
            raise ValueError(f"PETScBackend rtol and atol must be > 0, got rtol={rtol}, atol={atol}.")
        if max_it < 1:
            raise ValueError(f"PETScBackend max_it must be >= 1, got {max_it}.")

        self._PETSc = PETSc
        self.ksp_type = ksp_type
        self.pc_type = pc_type
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_it = int(max_it)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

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
        if A.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        PETSc = self._PETSc
        mat = self.to_petsc_mat(A)
        rhs = PETSc.Vec().createWithArray(np.ascontiguousarray(b, dtype=PETSc.ScalarType), comm=self.comm)
        sol = mat.createVecRight()

        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOperators(mat)
        ksp.setType(self.ksp_type)
        ksp.getPC().setType(self.pc_type)
        ksp.setTolerances(rtol=self.rtol, atol=self.atol, max_it=self.max_it)
        ksp.setFromOptions()
        ksp.solve(rhs, sol)

        reason = ksp.getConvergedReason()
        if reason < 0:
            raise RuntimeError(f"PETSc KSP diverged with reason code {reason}.")
        result = np.array(sol.getArray(readonly=True), dtype=np.float64)

        ksp.destroy()
        sol.destroy()
        rhs.destroy()
        mat.destroy()
        return result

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

        K_mat = self.to_petsc_mat(K)
        M_mat = self.to_petsc_mat(M)

        eps = SLEPc.EPS().create(comm=self.comm)
        eps.setOperators(K_mat, M_mat)
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP if symmetric else SLEPc.EPS.ProblemType.GNHEP)
        eps.setDimensions(nev=n_modes)
        if sigma is not None:
            is_complex_petsc = np.issubdtype(self._PETSc.ScalarType, np.complexfloating)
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
