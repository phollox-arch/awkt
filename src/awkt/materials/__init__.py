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

"""Material database subpackage."""

from awkt.materials.coolprop import (
    AWKT_TO_COOLPROP_PROP,
    coolprop_property,
    evaluate_boiling_diagnostics,
    make_coolprop_boiling_material,
    make_coolprop_material,
    two_phase_coolprop_property,
)
from awkt.materials.material_db import (
    Material,
    MaterialDB,
    MaterialPropertyProtocol,
    PropertyCallable,
    PropertyValue,
)
from awkt.materials.presets import (
    get_standard_material,
    list_standard_materials,
    register_standard_materials,
)
from awkt.materials.solids import (
    NDTabulatedProperty,
    SOLID_CATALOG,
    TabulatedProperty,
    add_solid_material,
    get_solid_material_info,
    list_solid_materials,
    load_solid_material_csv,
    load_tabulated_property_csv,
    make_solid_material,
)

__all__ = [
    "AWKT_TO_COOLPROP_PROP",
    "Material",
    "MaterialDB",
    "MaterialPropertyProtocol",
    "NDTabulatedProperty",
    "PropertyCallable",
    "PropertyValue",
    "SOLID_CATALOG",
    "TabulatedProperty",
    "add_solid_material",
    "coolprop_property",
    "evaluate_boiling_diagnostics",
    "get_solid_material_info",
    "get_standard_material",
    "list_solid_materials",
    "list_standard_materials",
    "load_solid_material_csv",
    "load_tabulated_property_csv",
    "make_coolprop_boiling_material",
    "make_coolprop_material",
    "make_solid_material",
    "register_standard_materials",
    "two_phase_coolprop_property",
]
