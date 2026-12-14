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

"""Field and essential (Dirichlet) boundary condition descriptors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier


DirichletValue = Union[float, int, Sequence[float], NDArray[np.float64], Callable]
FieldLocation = Literal["nodal", "element", "edge"]


@dataclass(frozen=True)
class Field:
    """Unknown solution field managed by ``DOFManager``.

    Attributes:
        name: Unique field name (e.g. ``'T'``, ``'u'``, ``'sigma'``).
        n_components: Number of scalar components per node/element
            (1 for scalar, 2 or 3 for vector, or ``d*d`` / Voigt for 2nd-order tensor).
        domains: Optional physical domain tags where this field is active.
            If ``None``, the field is active across all top-dimensional domain elements.
        location: DOF support location, ``'nodal'`` (continuous Lagrange) or
            ``'element'`` (piecewise-constant DG0 per volume element).
        tensor_shape: Optional tensor dimensions (e.g. ``(2, 2)`` or ``(3, 3)``).
        symmetric: Whether a 2nd-order tensor field uses symmetric Voigt storage
            (3 components in 2D: ``[xx, yy, xy]``; 6 in 3D: ``[xx, yy, zz, xy, yz, xz]``).
    """

    name: str
    n_components: int = 1
    domains: Optional[Tuple[TagIdentifier, ...]] = None
    location: FieldLocation = "nodal"
    tensor_shape: Optional[Tuple[int, ...]] = None
    symmetric: bool = False
    manifold_dim: Optional[int] = None
    order: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate component count, location, tensor metadata, order, and domain tags."""
        if self.location not in ("nodal", "element", "edge"):
            raise ValueError(
                f"Field '{self.name}' location must be 'nodal', 'element', or 'edge', got '{self.location}'."
            )
        if self.order is not None:
            if self.location != "nodal":
                raise ValueError(
                    f"Field '{self.name}' with explicit order={self.order} must have location='nodal'."
                )
            if self.order not in (1,):
                raise ValueError(
                    f"Field '{self.name}' order must be None (match mesh) or 1 (linear sub-basis for "
                    f"mixed-order Taylor-Hood elements), got {self.order}."
                )
        if self.tensor_shape is not None:
            tshape = tuple(int(s) for s in self.tensor_shape)
            if any(s < 1 for s in tshape):
                raise ValueError(f"Field '{self.name}' tensor_shape entries must be >= 1, got {tshape}.")
            object.__setattr__(self, "tensor_shape", tshape)
            if self.symmetric:
                if len(tshape) != 2 or tshape[0] != tshape[1] or tshape[0] not in (2, 3):
                    raise ValueError(
                        f"Symmetric tensor field '{self.name}' requires 2D/3D square tensor_shape, got {tshape}."
                    )
                expected = tshape[0] * (tshape[0] + 1) // 2
            else:
                expected = math.prod(tshape)
            if self.n_components == 1 and expected != 1:
                object.__setattr__(self, "n_components", expected)
            elif self.n_components != expected:
                raise ValueError(
                    f"Field '{self.name}' n_components={self.n_components} does not match "
                    f"tensor_shape={tshape} (symmetric={self.symmetric}, expected {expected})."
                )
        elif self.symmetric:
            raise ValueError(f"Field '{self.name}' with symmetric=True requires tensor_shape=(d, d).")

        if self.n_components < 1:
            raise ValueError(f"Field '{self.name}' must have n_components >= 1.")
        if self.domains is not None and not isinstance(self.domains, tuple):
            object.__setattr__(self, "domains", tuple(self.domains))

    @classmethod
    def tensor(
        cls,
        name: str,
        dim: int,
        location: FieldLocation = "element",
        symmetric: bool = False,
        domains: Optional[Sequence[TagIdentifier]] = None,
    ) -> "Field":
        """Create a 2nd-order tensor ``Field`` in ``dim`` spatial dimensions."""
        if dim not in (1, 2, 3):
            raise ValueError(f"Tensor spatial dimension must be 1, 2, or 3, got {dim}.")
        n_comp = (dim * (dim + 1) // 2) if symmetric else (dim * dim)
        dom_tuple = tuple(domains) if domains is not None else None
        return cls(
            name=name,
            n_components=n_comp,
            domains=dom_tuple,
            location=location,
            tensor_shape=(dim, dim),
            symmetric=symmetric,
        )

    @classmethod
    def edge(
        cls,
        name: str,
        n_components: int = 1,
        domains: Optional[Sequence[TagIdentifier]] = None,
        manifold_dim: Optional[int] = None,
    ) -> "Field":
        """Create an H(curl) Nedelec edge-circulation ``Field``."""
        dom_tuple = tuple(domains) if domains is not None else None
        return cls(
            name=name,
            n_components=n_components,
            domains=dom_tuple,
            location="edge",
            manifold_dim=manifold_dim,
        )


def flat_to_tensor(
    arr: NDArray[np.float64],
    dim: int,
    symmetric: bool = False,
) -> NDArray[np.float64]:
    """Unpack flattened 2nd-order tensor components ``(..., C)`` into ``(..., dim, dim)``.

    Symmetric Voigt component order:
        - 2D (3 components): ``[T_xx, T_yy, T_xy]``
        - 3D (6 components): ``[T_xx, T_yy, T_zz, T_xy, T_yz, T_xz]``
    """
    a = np.asarray(arr, dtype=np.float64)
    if not symmetric:
        if a.shape[-1] != dim * dim:
            raise ValueError(f"Expected {dim * dim} components for full {dim}x{dim} tensor, got {a.shape[-1]}.")
        return a.reshape(*a.shape[:-1], dim, dim)

    out = np.empty((*a.shape[:-1], dim, dim), dtype=np.float64)
    if dim == 2:
        if a.shape[-1] != 3:
            raise ValueError(f"Expected 3 components for symmetric 2D tensor, got {a.shape[-1]}.")
        out[..., 0, 0] = a[..., 0]
        out[..., 1, 1] = a[..., 1]
        out[..., 0, 1] = a[..., 2]
        out[..., 1, 0] = a[..., 2]
        return out
    if dim == 3:
        if a.shape[-1] != 6:
            raise ValueError(f"Expected 6 components for symmetric 3D tensor, got {a.shape[-1]}.")
        out[..., 0, 0] = a[..., 0]
        out[..., 1, 1] = a[..., 1]
        out[..., 2, 2] = a[..., 2]
        out[..., 0, 1] = out[..., 1, 0] = a[..., 3]
        out[..., 1, 2] = out[..., 2, 1] = a[..., 4]
        out[..., 0, 2] = out[..., 2, 0] = a[..., 5]
        return out
    raise ValueError(f"Symmetric 2nd-order tensor unpacking supports dim in (2, 3), got {dim}.")


def tensor_to_flat(
    tensor: NDArray[np.float64],
    symmetric: bool = False,
) -> NDArray[np.float64]:
    """Pack 2nd-order tensor ``(..., dim, dim)`` into flat component vector ``(..., C)``."""
    t = np.asarray(tensor, dtype=np.float64)
    if t.ndim < 2 or t.shape[-1] != t.shape[-2]:
        raise ValueError(f"Expected square trailing tensor axes (..., dim, dim), got shape {t.shape}.")
    dim = t.shape[-1]
    if not symmetric:
        return t.reshape(*t.shape[:-2], dim * dim)
    if dim == 2:
        out = np.empty((*t.shape[:-2], 3), dtype=np.float64)
        out[..., 0] = t[..., 0, 0]
        out[..., 1] = t[..., 1, 1]
        out[..., 2] = 0.5 * (t[..., 0, 1] + t[..., 1, 0])
        return out
    if dim == 3:
        out = np.empty((*t.shape[:-2], 6), dtype=np.float64)
        out[..., 0] = t[..., 0, 0]
        out[..., 1] = t[..., 1, 1]
        out[..., 2] = t[..., 2, 2]
        out[..., 3] = 0.5 * (t[..., 0, 1] + t[..., 1, 0])
        out[..., 4] = 0.5 * (t[..., 1, 2] + t[..., 2, 1])
        out[..., 5] = 0.5 * (t[..., 0, 2] + t[..., 2, 0])
        return out
    raise ValueError(f"Symmetric 2nd-order tensor packing supports dim in (2, 3), got {dim}.")


@dataclass(frozen=True)
class DirichletBC:
    """Essential (Dirichlet) boundary condition applied on boundary physical tags.

    Attributes:
        field_name: Name of the target ``Field``.
        boundaries: Physical group names or integer tags on which to constrain DOFs.
        value: Constant scalar/vector or callable ``fn(coords, time)`` returning
            values for the constrained nodes.
        components: Optional component indices to constrain (e.g. ``(0,)`` for u_x).
            Defaults to all components of ``field_name``.
    """

    field_name: str
    boundaries: Tuple[TagIdentifier, ...]
    value: DirichletValue = 0.0
    components: Optional[Tuple[int, ...]] = None

    def __post_init__(self) -> None:
        """Normalize boundary tags and component indices to immutable tuples."""
        if not isinstance(self.boundaries, tuple):
            object.__setattr__(self, "boundaries", tuple(self.boundaries))
        if self.components is not None and not isinstance(self.components, tuple):
            object.__setattr__(self, "components", tuple(self.components))
