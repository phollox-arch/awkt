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

"""I/O utilities for Gmsh mesh import and VTK/ParaView export."""

from awkt.io.field_transfer import (
    FieldInitSpec,
    MeshCorrelationReport,
    build_initial_solution,
    interpolate_field_between_meshes,
    read_vtu_fields,
    validate_mesh_correlation,
)
from awkt.io.gmsh_reader import AWKT_TO_MESHIO, MESHIO_TO_AWKT, read_gmsh
from awkt.io.vtk_writer import (
    append_vtu_fields,
    read_pvd,
    read_vtu_geometry,
    write_pvd,
    write_vtu,
)

__all__ = [
    "AWKT_TO_MESHIO",
    "FieldInitSpec",
    "MESHIO_TO_AWKT",
    "MeshCorrelationReport",
    "append_vtu_fields",
    "build_initial_solution",
    "interpolate_field_between_meshes",
    "read_gmsh",
    "read_pvd",
    "read_vtu_fields",
    "read_vtu_geometry",
    "validate_mesh_correlation",
    "write_pvd",
    "write_vtu",
]
