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

"""Mesh, element, and quadrature subpackage."""

from awkt.mesh.facets import (
    FacetBatchData,
    extract_boundary_facets,
    extract_interior_facets,
    get_cell_facets,
    orient_boundary_normals_outward,
)
from awkt.mesh.geometry import ElementBlock, Geometry, MeshQualityReport, TagIdentifier
from awkt.mesh.quadrature import (
    QuadratureRule,
    gauss_legendre_1d,
    gauss_lobatto_1d,
    get_quadrature,
)
from awkt.mesh.reference_elements import (
    ReferenceElement,
    get_reference_element,
    register_reference_element,
)

__all__ = [
    "ElementBlock",
    "FacetBatchData",
    "Geometry",
    "MeshQualityReport",
    "QuadratureRule",
    "ReferenceElement",
    "TagIdentifier",
    "extract_boundary_facets",
    "extract_interior_facets",
    "gauss_legendre_1d",
    "gauss_lobatto_1d",
    "get_cell_facets",
    "get_quadrature",
    "get_reference_element",
    "orient_boundary_normals_outward",
    "register_reference_element",
]
