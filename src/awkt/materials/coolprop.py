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

"""Optional CoolProp integration for field-dependent thermodynamic and transport properties."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray

from awkt.materials.material_db import Material, PropertyCallable


# Canonical AWKT property names mapped to CoolProp PropsSI output keys
AWKT_TO_COOLPROP_PROP: Dict[str, str] = {
    "rho": "D",
    "mu": "V",
    "k": "L",
    "cp": "C",
    "cv": "O",
    "h": "H",
    "s": "S",
    "u": "U",
    "a": "A",
    "speed_of_sound": "A",
    "Pr": "PRANDTL",
    "beta": "isobaric_expansion_coefficient",
}

DEFAULT_COOLPROP_PROPERTIES: Tuple[str, ...] = ("rho", "mu", "k", "cp", "h")


def _import_props_si():
    """Lazily import ``CoolProp.CoolProp.PropsSI`` with an actionable error if missing."""
    try:
        from CoolProp.CoolProp import PropsSI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "CoolProp is required for CoolProp-backed materials. "
            "Install it with `pip install CoolProp`."
        ) from exc
    return PropsSI


def _resolve_fluid_name(fluid: str, backend: Optional[str]) -> str:
    """Format fluid identifier with optional CoolProp backend prefix (e.g. ``HEOS::Water``)."""
    if backend and "::" not in fluid:
        return f"{backend}::{fluid}"
    return fluid


def _resolve_coolprop_key(prop: str) -> str:
    """Map an AWKT property name to its CoolProp output key (or pass raw key through)."""
    return AWKT_TO_COOLPROP_PROP.get(prop, prop)


def coolprop_property(
    fluid: str,
    prop: str,
    temp_field: Optional[str] = "T",
    pres_field: Optional[str] = "p",
    default_temperature: float = 293.15,
    default_pressure: float = 101325.0,
    input_pair: Tuple[str, str] = ("T", "P"),
    state_fields: Optional[Tuple[Optional[str], Optional[str]]] = None,
    state_defaults: Optional[Tuple[float, float]] = None,
    temp_offset: float = 0.0,
    pressure_offset: float = 0.0,
    backend: Optional[str] = None,
) -> PropertyCallable:
    """Create a quadrature-point callable backed by ``CoolProp.CoolProp.PropsSI``.

    By default queries CoolProp using ``(T, P)`` where temperature comes from
    ``fields[temp_field]`` (falling back to ``default_temperature`` in K) and
    pressure comes from ``fields[pres_field]`` (falling back to ``default_pressure``
    in Pa). Custom thermodynamic input pairs such as ``("H", "P")`` can be
    specified via ``input_pair``, ``state_fields``, and ``state_defaults``.

    Args:
        fluid: CoolProp fluid name (e.g. ``"Water"``, ``"Air"``, ``"CO2"``).
        prop: AWKT property name (``"rho"``, ``"mu"``, ``"k"``, ``"cp"``, ``"h"``,
            ``"cv"``, ``"s"``, ``"u"``, ``"Pr"``, ``"beta"``, ``"a"``) or any raw
            CoolProp ``PropsSI`` output key.
        temp_field: Field name for temperature (used when ``state_fields`` is omitted).
        pres_field: Field name for pressure (used when ``state_fields`` is omitted).
        default_temperature: Fallback temperature in K when ``temp_field`` is absent.
        default_pressure: Fallback pressure in Pa when ``pres_field`` is absent.
        input_pair: Two CoolProp input keys (default ``("T", "P")``).
        state_fields: Optional pair of AWKT field names corresponding to ``input_pair``.
        state_defaults: Optional pair of fallback scalar values for ``input_pair``.
        temp_offset: Offset added to ``temp_field`` before querying CoolProp (e.g. ``273.15`` for C -> K).
        pressure_offset: Offset added to ``pres_field`` before querying CoolProp (e.g. ``101325.0`` for gauge -> abs).
        backend: Optional CoolProp backend name (e.g. ``"HEOS"``, ``"IF97"``, ``"INCOMP"``).

    Returns:
        Callable compatible with ``Material`` / ``MaterialDB``.
    """
    cp_fluid = _resolve_fluid_name(fluid, backend)
    cp_prop = _resolve_coolprop_key(prop)
    in1_key, in2_key = input_pair
    f1_name, f2_name = state_fields if state_fields is not None else (temp_field, pres_field)
    d1_val, d2_val = state_defaults if state_defaults is not None else (default_temperature, default_pressure)

    def _eval_coolprop(
        fields: Mapping[str, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Evaluate CoolProp property at quadrature points from active ``fields``."""
        PropsSI = _import_props_si()

        arr1 = np.asarray(fields[f1_name], dtype=np.float64) if (f1_name and f1_name in fields) else None
        arr2 = np.asarray(fields[f2_name], dtype=np.float64) if (f2_name and f2_name in fields) else None

        if arr1 is not None and in1_key == "T" and temp_offset != 0.0:
            arr1 = arr1 + temp_offset
        if arr2 is not None and in2_key == "T" and temp_offset != 0.0:
            arr2 = arr2 + temp_offset
        if arr1 is not None and in1_key == "P" and pressure_offset != 0.0:
            arr1 = arr1 + pressure_offset
        if arr2 is not None and in2_key == "P" and pressure_offset != 0.0:
            arr2 = arr2 + pressure_offset

        if arr1 is None and arr2 is None:
            return float(PropsSI(cp_prop, in1_key, float(d1_val), in2_key, float(d2_val), cp_fluid))

        target_shape = arr1.shape if arr1 is not None else arr2.shape  # type: ignore[union-attr]
        v1 = (
            np.broadcast_to(arr1, target_shape).ravel()
            if arr1 is not None
            else np.full(int(np.prod(target_shape)), float(d1_val), dtype=np.float64)
        )
        v2 = (
            np.broadcast_to(arr2, target_shape).ravel()
            if arr2 is not None
            else np.full(int(np.prod(target_shape)), float(d2_val), dtype=np.float64)
        )
        if v1.size == 0:
            return np.empty(target_shape, dtype=np.float64)

        res = np.asarray(PropsSI(cp_prop, in1_key, v1, in2_key, v2, cp_fluid), dtype=np.float64)
        if res.ndim == 0:
            return np.full(target_shape, float(res), dtype=np.float64)
        return res.reshape(target_shape)

    return _eval_coolprop


def make_coolprop_material(
    fluid: str,
    name: Optional[str] = None,
    properties: Sequence[str] = DEFAULT_COOLPROP_PROPERTIES,
    temp_field: Optional[str] = "T",
    pres_field: Optional[str] = "p",
    default_temperature: float = 293.15,
    default_pressure: float = 101325.0,
    input_pair: Tuple[str, str] = ("T", "P"),
    state_fields: Optional[Tuple[Optional[str], Optional[str]]] = None,
    state_defaults: Optional[Tuple[float, float]] = None,
    temp_offset: float = 0.0,
    pressure_offset: float = 0.0,
    backend: Optional[str] = None,
) -> Material:
    """Build a ``Material`` whose thermodynamic/transport properties query CoolProp dynamically."""
    mat_name = name if name is not None else fluid.lower()
    props_dict = {
        prop: coolprop_property(
            fluid=fluid,
            prop=prop,
            temp_field=temp_field,
            pres_field=pres_field,
            default_temperature=default_temperature,
            default_pressure=default_pressure,
            input_pair=input_pair,
            state_fields=state_fields,
            state_defaults=state_defaults,
            temp_offset=temp_offset,
            pressure_offset=pressure_offset,
            backend=backend,
        )
        for prop in properties
    }
    return Material(
        name=mat_name,
        properties=props_dict,
        metadata={
            "source": "CoolProp",
            "fluid": _resolve_fluid_name(fluid, backend),
            "input_pair": input_pair,
            "units": "SI",
        },
    )
