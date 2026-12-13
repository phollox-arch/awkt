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

"""CSR sparsity pattern construction and race-free greedy element coloring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray


@dataclass(frozen=True)
class CSRSparsityPattern:
    """Precomputed global CSR sparsity graph shared across SciPy and PETSc backends."""

    n_dofs: int
    indptr: NDArray[np.int64]
    indices: NDArray[np.int64]

    @property
    def nnz(self) -> int:
        """Total number of structural nonzeros in the CSR graph."""
        return int(self.indices.shape[0])

    def make_csr_matrix(self, data: NDArray[np.float64]) -> sp.csr_matrix:
        """Wrap an assembled ``data`` buffer into a ``scipy.sparse.csr_matrix``."""
        return sp.csr_matrix(
            (data, self.indices, self.indptr),
            shape=(self.n_dofs, self.n_dofs),
            copy=False,
        )


def build_csr_pattern(
    n_dofs: int,
    elem_dofs_batches: Sequence[NDArray[np.int64]],
) -> CSRSparsityPattern:
    """Build sorted CSR ``(indptr, indices)`` from element DOF connectivity arrays."""
    if n_dofs == 0 or not elem_dofs_batches:
        return CSRSparsityPattern(
            n_dofs=n_dofs,
            indptr=np.zeros(n_dofs + 1, dtype=np.int64),
            indices=np.empty(0, dtype=np.int64),
        )

    rows_list = []
    cols_list = []
    for edofs in elem_dofs_batches:
        if edofs.size == 0:
            continue
        n_elem, n_edof = edofs.shape
        r = np.repeat(edofs, n_edof, axis=1).ravel()
        c = np.tile(edofs, (1, n_edof)).ravel()
        rows_list.append(r)
        cols_list.append(c)

    if not rows_list:
        return CSRSparsityPattern(
            n_dofs=n_dofs,
            indptr=np.zeros(n_dofs + 1, dtype=np.int64),
            indices=np.empty(0, dtype=np.int64),
        )

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    ones = np.ones(rows.shape[0], dtype=np.int8)
    graph = sp.coo_matrix((ones, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    graph.sum_duplicates()
    graph.sort_indices()
    return CSRSparsityPattern(
        n_dofs=n_dofs,
        indptr=np.ascontiguousarray(graph.indptr, dtype=np.int64),
        indices=np.ascontiguousarray(graph.indices, dtype=np.int64),
    )


from awkt.assembly.numba_kernels import njit


@njit(cache=True)
def _greedy_color_kernel(
    elem_dofs: NDArray[np.int64],
    dof_indptr: NDArray[np.int64],
    dof_elems: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Assign greedy graph colors in JIT-compiled code so same-color elements share zero DOFs."""
    n_elem = elem_dofs.shape[0]
    n_edof = elem_dofs.shape[1]
    elem_colors = np.full(n_elem, -1, dtype=np.int64)
    # Timestamp array avoids clearing a boolean mask for each element: forbidden[c] == e means color c is taken
    forbidden = np.full(n_elem, -1, dtype=np.int64)

    for e in range(n_elem):
        for k in range(n_edof):
            d = elem_dofs[e, k]
            start = dof_indptr[d]
            end = dof_indptr[d + 1]
            for ptr in range(start, end):
                nbr = dof_elems[ptr]
                c = elem_colors[nbr]
                if c >= 0:
                    forbidden[c] = e
        color = 0
        while forbidden[color] == e:
            color += 1
        elem_colors[e] = color
    return elem_colors


def greedy_element_coloring(
    elem_dofs: NDArray[np.int64],
    n_dofs: int,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Partition elements into color groups where no two elements in a group share a DOF.

    Returns:
        ``(color_offsets, color_elems)`` CSR-like index arrays for parallel assembly.
    """
    n_elem, n_edof = elem_dofs.shape
    if n_elem == 0:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Build DOF -> incident elements adjacency to color fast
    dof_to_elems = sp.csr_matrix(
        (
            np.ones(n_elem * n_edof, dtype=np.int8),
            (elem_dofs.ravel(), np.repeat(np.arange(n_elem, dtype=np.int64), n_edof)),
        ),
        shape=(n_dofs, n_elem),
    )
    dof_indptr = np.ascontiguousarray(dof_to_elems.indptr, dtype=np.int64)
    dof_elems = np.ascontiguousarray(dof_to_elems.indices, dtype=np.int64)
    elem_dofs_c = np.ascontiguousarray(elem_dofs, dtype=np.int64)

    elem_colors = _greedy_color_kernel(elem_dofs_c, dof_indptr, dof_elems)

    n_colors = int(elem_colors.max()) + 1
    order = np.argsort(elem_colors, kind="stable").astype(np.int64)
    counts = np.bincount(elem_colors, minlength=n_colors).astype(np.int64)
    offsets = np.zeros(n_colors + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets, order
