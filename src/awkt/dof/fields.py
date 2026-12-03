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
from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import TagIdentifier


DirichletValue = Union[float, int, Sequence[float], NDArray[np.float64], Callable]


@dataclass(frozen=True)
class Field:
    """Unknown solution field managed by ``DOFManager``.

    Attributes:
        name: Unique field name (e.g. ``'T'``, ``'u'``).
        n_components: Number of components per node (1 for scalar, 2 or 3 for vector).
        domains: Optional physical domain tags where this field is active.
            If ``None``, the field is active across all top-dimensional domain elements.
    """

    name: str
    n_components: int = 1
    domains: Optional[Tuple[TagIdentifier, ...]] = None

    def __post_init__(self) -> None:
        """Validate component count and normalize domain tags to a tuple."""
        if self.n_components < 1:
            raise ValueError(f"Field '{self.name}' must have n_components >= 1.")
        if self.domains is not None and not isinstance(self.domains, tuple):
            object.__setattr__(self, "domains", tuple(self.domains))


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
