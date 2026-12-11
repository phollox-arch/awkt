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

"""Standard SI material presets (at 293.15 K, 1 atm) for fluids and solids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence, Tuple

from awkt.materials.material_db import Material, PropertyValue

if TYPE_CHECKING:
    from awkt.materials.material_db import MaterialDB


# All properties in SI units at T_ref = 293.15 K (20 C), 1 atm:
#   rho: density [kg/m^3]
#   mu: dynamic viscosity [Pa*s]
#   k: thermal conductivity [W/(m*K)]
#   cp: specific heat capacity [J/(kg*K)]
#   E: Young's modulus [Pa]
#   nu: Poisson's ratio [-]
#   alpha: linear thermal expansion coefficient [1/K]
#   T_ref: reference temperature [K]
_STANDARD_MATERIAL_DATA: Dict[str, Tuple[Dict[str, PropertyValue], Dict[str, object]]] = {
    "water": (
        {
            "rho": 998.2,
            "mu": 1.002e-3,
            "k": 0.598,
            "cp": 4184.0,
        },
        {"phase": "liquid", "temperature_K": 293.15, "units": "SI"},
    ),
    "air": (
        {
            "rho": 1.204,
            "mu": 1.825e-5,
            "k": 0.0257,
            "cp": 1005.0,
        },
        {"phase": "gas", "temperature_K": 293.15, "pressure_Pa": 101325.0, "units": "SI"},
    ),
    "steel": (
        {
            "rho": 7850.0,
            "k": 50.0,
            "cp": 490.0,
            "E": 200e9,
            "nu": 0.30,
            "alpha": 1.2e-5,
            "T_ref": 293.15,
        },
        {"phase": "solid", "grade": "structural_carbon_steel", "temperature_K": 293.15, "units": "SI"},
    ),
    "aluminum": (
        {
            "rho": 2700.0,
            "k": 205.0,
            "cp": 900.0,
            "E": 69e9,
            "nu": 0.33,
            "alpha": 2.3e-5,
            "T_ref": 293.15,
        },
        {"phase": "solid", "temperature_K": 293.15, "units": "SI"},
    ),
    "copper": (
        {
            "rho": 8960.0,
            "k": 398.0,
            "cp": 385.0,
            "E": 117e9,
            "nu": 0.34,
            "alpha": 1.65e-5,
            "T_ref": 293.15,
        },
        {"phase": "solid", "temperature_K": 293.15, "units": "SI"},
    ),
}


def list_standard_materials() -> Tuple[str, ...]:
    """Return the tuple of built-in standard material names."""
    return tuple(_STANDARD_MATERIAL_DATA.keys())


def get_standard_material(name: str) -> Material:
    """Return a fresh ``Material`` instance for a built-in preset name."""
    key = name.lower()
    if key not in _STANDARD_MATERIAL_DATA:
        raise KeyError(
            f"Unknown standard material '{name}'. Available: {list(_STANDARD_MATERIAL_DATA.keys())}"
        )
    props, meta = _STANDARD_MATERIAL_DATA[key]
    return Material(name=key, properties=dict(props), metadata=dict(meta))


def register_standard_materials(
    mdb: MaterialDB,
    names: Optional[Sequence[str]] = None,
) -> MaterialDB:
    """Populate ``mdb`` with all (or selected) standard material presets."""
    selected = list_standard_materials() if names is None else names
    for name in selected:
        mdb.add_material(get_standard_material(name))
    return mdb
