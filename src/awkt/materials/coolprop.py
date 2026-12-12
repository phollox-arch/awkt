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


def _eval_props_si_vector(
    PropsSI,
    out_key: str,
    in1_key: str,
    v1: NDArray[np.float64],
    in2_key: str,
    v2: NDArray[np.float64],
    fluid: str,
) -> NDArray[np.float64]:
    """Evaluate CoolProp ``PropsSI`` over 1D arrays, preserving shape."""
    res = np.asarray(PropsSI(out_key, in1_key, v1, in2_key, v2, fluid), dtype=np.float64)
    if res.ndim == 0:
        return np.full(v1.shape, float(res), dtype=np.float64)
    return res


def _softplus(z: NDArray[np.float64], width: float) -> NDArray[np.float64]:
    """Smooth ``max(z, 0)`` approximation with transition width ``width``."""
    scaled = np.clip(z / width, -40.0, 40.0)
    return np.where(scaled > 20.0, z, width * np.log1p(np.exp(scaled)))


def two_phase_coolprop_property(
    fluid: str,
    prop: str,
    enthalpy_field: str = "h",
    pres_field: Optional[str] = "p",
    default_enthalpy: float = 1.0e5,
    default_pressure: float = 101325.0,
    pressure_offset: float = 0.0,
    backend: Optional[str] = None,
    enthalpy_smoothing: float = 0.0,
) -> PropertyCallable:
    """Create a two-phase-safe ``(H, P)`` CoolProp callable supporting boiling flows.

    Handles single-phase liquid, the two-phase saturation dome, and superheated
    vapor uniformly:
    - ``"T"``, ``"rho"``/``"D"``, ``"s"``, ``"u"`` query CoolProp ``("H", "P")`` directly.
    - ``"quality"``/``"x"`` returns ``clip((h - h_f) / (h_g - h_f), 0, 1)``.
    - ``"phase"`` returns ``0`` (subcooled liquid), ``1`` (two-phase boiling), or ``2`` (vapor).
    - ``"k"``/``"L"``, ``"mu"``/``"V"``, and ``"cp"``/``"C"`` use single-phase ``PropsSI``
      outside the dome and linearly blend saturated liquid (``Q=0``) and saturated
      vapor (``Q=1``) values inside the two-phase region where CoolProp's transport
      lookups are undefined.
    - Setting ``enthalpy_smoothing > 0`` (e.g. ``1.5e4`` J/kg) applies a C-infinity
      softplus regularization across ``h_f`` and ``h_g`` for PDE properties (``rho``,
      ``mu``, ``k``, ``cp``) so coupled Newton solvers cross boiling fronts smoothly.
    """
    cp_fluid = _resolve_fluid_name(fluid, backend)
    prop_lower = prop.lower()
    cp_prop = _resolve_coolprop_key(prop)

    def _eval_two_phase(
        fields: Mapping[str, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Evaluate two-phase-safe CoolProp property at quadrature or nodal points."""
        PropsSI = _import_props_si()
        has_h = enthalpy_field in fields
        has_p = bool(pres_field and pres_field in fields)

        h_arr = np.asarray(fields[enthalpy_field], dtype=np.float64) if has_h else None
        p_arr = np.asarray(fields[pres_field], dtype=np.float64) if has_p else None  # type: ignore[index]
        if p_arr is not None and pressure_offset != 0.0:
            p_arr = p_arr + pressure_offset

        scalar_mode = h_arr is None and p_arr is None
        if scalar_mode:
            target_shape: Tuple[int, ...] = (1,)
            h_1d = np.array([float(default_enthalpy)], dtype=np.float64)
            p_1d = np.array([float(default_pressure + pressure_offset)], dtype=np.float64)
        else:
            target_shape = h_arr.shape if h_arr is not None else p_arr.shape  # type: ignore[union-attr]
            n_tot = int(np.prod(target_shape))
            if n_tot == 0:
                return np.empty(target_shape, dtype=np.float64)
            h_1d = (
                np.broadcast_to(h_arr, target_shape).ravel()
                if h_arr is not None
                else np.full(n_tot, float(default_enthalpy), dtype=np.float64)
            )
            p_1d = (
                np.broadcast_to(p_arr, target_shape).ravel()
                if p_arr is not None
                else np.full(n_tot, float(default_pressure + pressure_offset), dtype=np.float64)
            )

        # Ensure pressure stays strictly positive for CoolProp lookups
        p_safe = np.maximum(p_1d, 1.0)
        smooth_w = float(enthalpy_smoothing)

        if prop_lower in ("quality", "x", "phase") or cp_prop in ("L", "V", "C") or (smooth_w > 0.0 and cp_prop == "D"):
            h_f = _eval_props_si_vector(PropsSI, "H", "P", p_safe, "Q", np.zeros_like(p_safe), cp_fluid)
            h_g = _eval_props_si_vector(PropsSI, "H", "P", p_safe, "Q", np.ones_like(p_safe), cp_fluid)
            denom = np.maximum(h_g - h_f, 1e-12)
            x = np.clip((h_1d - h_f) / denom, 0.0, 1.0)

            if prop_lower in ("quality", "x"):
                out = x
            elif prop_lower == "phase":
                out = np.where(h_1d < h_f, 0.0, np.where(h_1d <= h_g, 1.0, 2.0))
            elif smooth_w > 0.0:
                x_eff = np.clip((_softplus(h_1d - h_f, smooth_w) - _softplus(h_1d - h_g, smooth_w)) / denom, 0.0, 1.0)
                h_f_ref = h_f - 1.0
                h_g_ref = h_g + 1.0
                h_sub = h_f_ref - _softplus(h_f_ref - h_1d, smooth_w)
                h_sup = h_g_ref + _softplus(h_1d - h_g_ref, smooth_w)
                val_f = _eval_props_si_vector(PropsSI, cp_prop, "P", p_safe, "Q", np.zeros_like(p_safe), cp_fluid)
                val_g = _eval_props_si_vector(PropsSI, cp_prop, "P", p_safe, "Q", np.ones_like(p_safe), cp_fluid)
                val_sub = _eval_props_si_vector(PropsSI, cp_prop, "H", h_sub, "P", p_safe, cp_fluid)
                val_f_ref = _eval_props_si_vector(PropsSI, cp_prop, "H", h_f_ref, "P", p_safe, cp_fluid)
                val_sup = _eval_props_si_vector(PropsSI, cp_prop, "H", h_sup, "P", p_safe, cp_fluid)
                val_g_ref = _eval_props_si_vector(PropsSI, cp_prop, "H", h_g_ref, "P", p_safe, cp_fluid)
                if cp_prop == "D":
                    v_mix = (
                        (1.0 - x_eff) / np.maximum(val_f, 1e-12)
                        + x_eff / np.maximum(val_g, 1e-12)
                        + (1.0 / np.maximum(val_sub, 1e-12) - 1.0 / np.maximum(val_f_ref, 1e-12))
                        + (1.0 / np.maximum(val_sup, 1e-12) - 1.0 / np.maximum(val_g_ref, 1e-12))
                    )
                    out = 1.0 / np.maximum(v_mix, 1e-12)
                else:
                    out = (1.0 - x_eff) * val_f + x_eff * val_g + (val_sub - val_f_ref) + (val_sup - val_g_ref)
            else:
                out = np.empty_like(h_1d)
                two_phase = (h_1d >= h_f) & (h_1d <= h_g)
                single_phase = ~two_phase
                if np.any(single_phase):
                    out[single_phase] = _eval_props_si_vector(
                        PropsSI, cp_prop, "H", h_1d[single_phase], "P", p_safe[single_phase], cp_fluid
                    )
                if np.any(two_phase):
                    p_tp = p_safe[two_phase]
                    x_tp = x[two_phase]
                    val_f = _eval_props_si_vector(
                        PropsSI, cp_prop, "P", p_tp, "Q", np.zeros_like(p_tp), cp_fluid
                    )
                    val_g = _eval_props_si_vector(
                        PropsSI, cp_prop, "P", p_tp, "Q", np.ones_like(p_tp), cp_fluid
                    )
                    out[two_phase] = (1.0 - x_tp) * val_f + x_tp * val_g
        else:
            out = _eval_props_si_vector(PropsSI, cp_prop, "H", h_1d, "P", p_safe, cp_fluid)

        if scalar_mode:
            return float(out[0])
        return out.reshape(target_shape)

    return _eval_two_phase


def make_coolprop_boiling_material(
    fluid: str = "Water",
    name: Optional[str] = None,
    enthalpy_field: str = "h",
    pres_field: Optional[str] = "p",
    default_enthalpy: float = 1.0e5,
    default_pressure: float = 101325.0,
    pressure_offset: float = 0.0,
    backend: Optional[str] = None,
    extra_properties: Optional[Sequence[str]] = None,
    enthalpy_smoothing: float = 0.0,
) -> Material:
    """Build a two-phase CoolProp ``Material`` keyed by enthalpy ``h`` and pressure ``p``."""
    base_props = ("rho", "mu", "k", "cp", "T", "quality", "phase")
    prop_names = tuple(base_props) + tuple(extra_properties or ())
    mat_name = name if name is not None else f"{fluid.lower()}_boiling"
    props_dict = {
        prop: two_phase_coolprop_property(
            fluid=fluid,
            prop=prop,
            enthalpy_field=enthalpy_field,
            pres_field=pres_field,
            default_enthalpy=default_enthalpy,
            default_pressure=default_pressure,
            pressure_offset=pressure_offset,
            backend=backend,
            enthalpy_smoothing=enthalpy_smoothing,
        )
        for prop in prop_names
    }
    return Material(
        name=mat_name,
        properties=props_dict,
        metadata={
            "source": "CoolProp-TwoPhase",
            "fluid": _resolve_fluid_name(fluid, backend),
            "input_pair": ("H", "P"),
            "units": "SI",
            "enthalpy_smoothing": float(enthalpy_smoothing),
        },
    )


def evaluate_boiling_diagnostics(
    material: Material,
    h_values: NDArray[np.float64],
    p_values: Optional[NDArray[np.float64]] = None,
    enthalpy_field: str = "h",
    pres_field: str = "p",
) -> Dict[str, NDArray[np.float64]]:
    """Evaluate temperature, density, vapor quality, and phase index at nodal arrays."""
    h_arr = np.asarray(h_values, dtype=np.float64)
    fields: Dict[str, NDArray[np.float64]] = {enthalpy_field: h_arr}
    if p_values is not None:
        fields[pres_field] = np.asarray(p_values, dtype=np.float64)
    n_pts = h_arr.shape[0]
    out: Dict[str, NDArray[np.float64]] = {}
    for out_name, prop_name in (
        ("temperature", "T"),
        ("density", "rho"),
        ("quality", "quality"),
        ("phase", "phase"),
    ):
        if material.has(prop_name):
            fn = material.properties[prop_name]
            if callable(fn):
                val = np.asarray(fn(fields), dtype=np.float64)
            else:
                val = np.full(n_pts, float(fn), dtype=np.float64)  # type: ignore[arg-type]
            out[out_name] = val.reshape(h_arr.shape)
    return out

