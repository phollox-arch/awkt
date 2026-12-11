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
from typing import Any, Optional, Tuple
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
        sigma: Optional[float] = 0.0,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve generalized eigenproblem ``K phi = lambda M phi``.

        Returns:
            ``(eigenvalues, eigenvectors)`` sorted in ascending order of
            eigenvalues, with eigenvectors of shape ``(n_free_dofs, n_modes)``.
        """


class SciPyBackend(LinearBackend):
    """SciPy sparse direct and iterative linear/eigenvalue backend."""

    def __init__(
        self,
        method: str = "spsolve",
        rtol: float = 1e-10,
        maxiter: int = 5000,
        preconditioner: str = "jacobi",
    ) -> None:
        """Configure SciPy sparse solver (``'spsolve'``, ``'splu'``, ``'cg'``, ``'gmres'``, or ``'bicgstab'``)."""
        self.method = method.lower()
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.preconditioner = preconditioner.lower()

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
        sigma: Optional[float] = 0.0,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve generalized symmetric eigenproblem ``K phi = lambda M phi`` via eigh/eigsh."""
        n = K.shape[0]
        if n == 0:
            raise ValueError("Cannot solve eigenproblem with 0 free DOFs.")
        k = min(int(n_modes), n)

        # For small matrices or k >= n - 1, dense generalized symmetric solver is exact & safe
        if n <= 128 or k >= n - 1:
            evals, evecs = la.eigh(K.toarray(), M.toarray())
            idx = np.argsort(np.real(evals))[:k]
            return np.real(evals[idx]), np.real(evecs[:, idx])

        # Symmetrize numerically before eigsh
        K_sym = 0.5 * (K + K.T)
        M_sym = 0.5 * (M + M.T)
        evals, evecs = spla.eigsh(K_sym, k=k, M=M_sym, sigma=sigma, which="LM")
        idx = np.argsort(evals)
        return np.asarray(evals[idx], dtype=np.float64), np.asarray(evecs[:, idx], dtype=np.float64)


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
                "petsc4py is required for PETScBackend. Install petsc4py and mpi4py "
                "(e.g., `pip install awkt[petsc]`)."
            ) from exc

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
        sigma: Optional[float] = 0.0,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve generalized Hermitian eigenproblem ``K phi = lambda M phi`` via SLEPc."""
        try:
            from slepc4py import SLEPc
        except ImportError as exc:
            raise ImportError(
                "slepc4py is required for PETScBackend.solve_eigen. "
                "Use SciPyBackend for eigenvalues or install slepc4py."
            ) from exc

        K_mat = self.to_petsc_mat(K)
        M_mat = self.to_petsc_mat(M)

        eps = SLEPc.EPS().create(comm=self.comm)
        eps.setOperators(K_mat, M_mat)
        eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
        eps.setDimensions(nev=n_modes)
        if sigma is not None:
            eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
            eps.setTarget(float(sigma))
            st = eps.getST()
            st.setType(SLEPc.ST.Type.SINVERT)
        else:
            eps.setWhichEigenpairs(SLEPc.EPS.Which.SMALLEST_REAL)
        eps.setFromOptions()
        eps.solve()

        n_conv = min(eps.getConverged(), n_modes)
        evals = np.empty(n_conv, dtype=np.float64)
        evecs = np.empty((K.shape[0], n_conv), dtype=np.float64)
        vr = K_mat.createVecRight()
        for i in range(n_conv):
            val = eps.getEigenpair(i, vr)
            evals[i] = float(np.real(val))
            evecs[:, i] = np.real(vr.getArray(readonly=True))

        vr.destroy()
        eps.destroy()
        K_mat.destroy()
        M_mat.destroy()
        idx = np.argsort(evals)
        return evals[idx], evecs[:, idx]
