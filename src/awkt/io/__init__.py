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

from awkt.io.gmsh_reader import AWKT_TO_MESHIO, MESHIO_TO_AWKT, read_gmsh
from awkt.io.vtk_writer import write_pvd, write_vtu

__all__ = [
    "AWKT_TO_MESHIO",
    "MESHIO_TO_AWKT",
    "read_gmsh",
    "write_pvd",
    "write_vtu",
]
