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

from typing import Any, Callable, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator

from awkt.materials.material_db import Material, PropertyCallable

CoolPropMode = Literal["verbose", "optimized"]


def _validate_mode(mode: str) -> CoolPropMode:
    """Validate CoolProp property evaluation mode (``'verbose'`` or ``'optimized'``)."""
    if mode not in ("verbose", "optimized"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'verbose' or 'optimized'.")
    return mode  # type: ignore[return-value]


class _TabulatedPropertyCache:
    """Lazy 1D/2D interpolator cache used by CoolProp ``mode='optimized'``."""

    def __init__(
        self,
        raw_vec_eval: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        anchor_fn: Optional[Callable[[float], Tuple[float, ...]]] = None,
        n1_base: int = 180,
        n2_grid: int = 5,
        isobaric_rel_tol: float = 0.005,
    ) -> None:
        self._raw_eval = raw_vec_eval
        self._anchor_fn = anchor_fn
        self._n1_base = int(n1_base)
        self._n2_grid = int(n2_grid)
        self._isobaric_rel_tol = float(isobaric_rel_tol)
        self._bounds_1: Optional[Tuple[float, float]] = None
        self._bounds_2: Optional[Tuple[float, float]] = None
        self._interp_1d: Optional[PchipInterpolator] = None
        self._interp_2d: Optional[RegularGridInterpolator] = None

    def _build_axis_1(self, lo: float, hi: float, ref_2: float) -> NDArray[np.float64]:
        """Construct sorted 1D grid along primary state variable with optional transition clustering."""
        pts = [np.linspace(lo, hi, self._n1_base)]
        if self._anchor_fn is not None:
            for anchor in self._anchor_fn(ref_2):
                if lo <= anchor <= hi:
                    band = min(0.15 * (hi - lo), 1.0e5)
                    a_lo = max(lo, anchor - band)
                    a_hi = min(hi, anchor + band)
                    if a_hi > a_lo:
                        pts.append(np.linspace(a_lo, a_hi, 35))
                    for eps in (-1e-2, 0.0, 1e-2):
                        if lo <= anchor + eps <= hi:
                            pts.append(np.array([anchor + eps], dtype=np.float64))
        grid = np.unique(np.concatenate(pts))
        return grid

    def _rebuild(self, v1_min: float, v1_max: float, v2_min: float, v2_max: float) -> None:
        """Sample ``_raw_eval`` across padded bounds and fit 1D PCHIP or 2D linear table."""
        if self._bounds_1 is not None:
            v1_min = min(v1_min, self._bounds_1[0])
            v1_max = max(v1_max, self._bounds_1[1])
        if self._bounds_2 is not None:
            v2_min = min(v2_min, self._bounds_2[0])
            v2_max = max(v2_max, self._bounds_2[1])

        span1 = max(v1_max - v1_min, 0.1 * max(abs(v1_max), abs(v1_min), 1.0))
        lo1 = v1_min - 0.15 * span1
        hi1 = v1_max + 0.30 * span1
        # Keep strictly positive physical thermodynamic coordinates if samples are positive
        if v1_min > 0.0:
            lo1 = max(lo1, 0.5 * v1_min)

        v2_mid = 0.5 * (v2_min + v2_max)
        is_narrow_2 = (v2_max - v2_min) <= self._isobaric_rel_tol * max(abs(v2_mid), 1.0)
        g1 = self._build_axis_1(lo1, hi1, v2_mid)

        if is_narrow_2:
            g2 = np.full(g1.shape, v2_mid, dtype=np.float64)
            vals = self._raw_eval(g1, g2)
            self._interp_1d = PchipInterpolator(g1, vals, extrapolate=True)
            self._interp_2d = None
            pad2 = 0.5 * self._isobaric_rel_tol * max(abs(v2_mid), 1.0)
            self._bounds_1 = (float(g1[0]), float(g1[-1]))
            self._bounds_2 = (float(v2_mid - pad2), float(v2_mid + pad2))
        else:
            span2 = v2_max - v2_min
            lo2 = v2_min - 0.15 * span2
            hi2 = v2_max + 0.25 * span2
            if v2_min > 0.0:
                lo2 = max(lo2, 0.5 * v2_min)
            g2_axis = np.linspace(lo2, hi2, self._n2_grid)
            m1, m2 = np.meshgrid(g1, g2_axis, indexing="ij")
            vals = self._raw_eval(m1.ravel(), m2.ravel()).reshape(g1.size, g2_axis.size)
            self._interp_1d = None
            self._interp_2d = RegularGridInterpolator(
                (g1, g2_axis), vals, method="linear", bounds_error=False, fill_value=None
            )
            self._bounds_1 = (float(g1[0]), float(g1[-1]))
            self._bounds_2 = (float(g2_axis[0]), float(g2_axis[-1]))

    def evaluate(self, v1: NDArray[np.float64], v2: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate cached interpolator, expanding table bounds automatically if needed."""
        v1_min, v1_max = float(np.min(v1)), float(np.max(v1))
        v2_min, v2_max = float(np.min(v2)), float(np.max(v2))
        needs_build = (
            self._bounds_1 is None
            or self._bounds_2 is None
            or v1_min < self._bounds_1[0]
            or v1_max > self._bounds_1[1]
            or v2_min < self._bounds_2[0]
            or v2_max > self._bounds_2[1]
        )
        if needs_build:
            self._rebuild(v1_min, v1_max, v2_min, v2_max)
        if self._interp_1d is not None:
            return np.asarray(self._interp_1d(v1), dtype=np.float64)
        assert self._interp_2d is not None
        pts = np.column_stack((v1, v2))
        return np.asarray(self._interp_2d(pts), dtype=np.float64)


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
    mode: CoolPropMode = "optimized",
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
        mode: ``"optimized"`` (default, lazy 1D/2D property table interpolation) or
            ``"verbose"`` (exact ``PropsSI`` call on every evaluation).

    Returns:
        Callable compatible with ``Material`` / ``MaterialDB``.
    """
    cp_mode = _validate_mode(mode)
    cp_fluid = _resolve_fluid_name(fluid, backend)
    cp_prop = _resolve_coolprop_key(prop)
    in1_key, in2_key = input_pair
    f1_name, f2_name = state_fields if state_fields is not None else (temp_field, pres_field)
    d1_val, d2_val = state_defaults if state_defaults is not None else (default_temperature, default_pressure)

    def _raw_vec(v1: NDArray[np.float64], v2: NDArray[np.float64]) -> NDArray[np.float64]:
        """Vectorized CoolProp query helper."""
        PropsSI = _import_props_si()
        res = np.asarray(PropsSI(cp_prop, in1_key, v1, in2_key, v2, cp_fluid), dtype=np.float64)
        if res.ndim == 0:
            return np.full(v1.shape, float(res), dtype=np.float64)
        return res

    tab_cache = _TabulatedPropertyCache(_raw_vec) if cp_mode == "optimized" else None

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

        if tab_cache is not None:
            res = tab_cache.evaluate(v1, v2)
        else:
            res = _raw_vec(v1, v2)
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
    mode: CoolPropMode = "optimized",
) -> Material:
    """Build a ``Material`` whose thermodynamic/transport properties query CoolProp dynamically."""
    cp_mode = _validate_mode(mode)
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
            mode=cp_mode,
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
            "mode": cp_mode,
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
    mode: CoolPropMode = "optimized",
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
    - ``mode="optimized"`` (default) memoizes pressure saturation curves and caches a
      1D PCHIP / 2D bilinear enthalpy-pressure lookup table across Newton iterations;
      ``mode="verbose"`` performs exact ``PropsSI`` queries on every evaluation.
    """
    cp_mode = _validate_mode(mode)
    cp_fluid = _resolve_fluid_name(fluid, backend)
    prop_lower = prop.lower()
    cp_prop = _resolve_coolprop_key(prop)
    smooth_w = float(enthalpy_smoothing)

    sat_cache: Dict[str, Any] = {}

    def _get_sat_enthalpies(p_vals: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``(h_f, h_g)`` directly (verbose) or via pressure interpolation (optimized)."""
        PropsSI = _import_props_si()
        if cp_mode == "verbose":
            h_f = _eval_props_si_vector(PropsSI, "H", "P", p_vals, "Q", np.zeros_like(p_vals), cp_fluid)
            h_g = _eval_props_si_vector(PropsSI, "H", "P", p_vals, "Q", np.ones_like(p_vals), cp_fluid)
            return h_f, h_g

        p_min, p_max = float(np.min(p_vals)), float(np.max(p_vals))
        cached = sat_cache.get("bounds")
        if cached is None or p_min < cached[0] or p_max > cached[1]:
            if cached is not None:
                p_min = min(p_min, cached[0])
                p_max = max(p_max, cached[1])
            p_mid = 0.5 * (p_min + p_max)
            if (p_max - p_min) <= 1e-3 * max(abs(p_mid), 1.0):
                p_grid = np.array([max(p_mid * 0.99, 1.0), max(p_mid * 1.01, 2.0)], dtype=np.float64)
            else:
                span = p_max - p_min
                p_grid = np.linspace(max(p_min - 0.1 * span, 1.0), p_max + 0.1 * span, 25)
            hf_grid = _eval_props_si_vector(PropsSI, "H", "P", p_grid, "Q", np.zeros_like(p_grid), cp_fluid)
            hg_grid = _eval_props_si_vector(PropsSI, "H", "P", p_grid, "Q", np.ones_like(p_grid), cp_fluid)
            sat_cache["bounds"] = (float(p_grid[0]), float(p_grid[-1]))
            sat_cache["p"] = p_grid
            sat_cache["hf"] = hf_grid
            sat_cache["hg"] = hg_grid
        return (
            np.interp(p_vals, sat_cache["p"], sat_cache["hf"]),
            np.interp(p_vals, sat_cache["p"], sat_cache["hg"]),
        )

    def _raw_two_phase_vec(h_1d: NDArray[np.float64], p_safe: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate exact two-phase CoolProp blend over flattened ``(h_1d, p_safe)`` arrays."""
        PropsSI = _import_props_si()
        if prop_lower in ("quality", "x", "phase") or cp_prop in ("L", "V", "C") or (smooth_w > 0.0 and cp_prop == "D"):
            if cp_mode == "optimized" and (np.max(p_safe) - np.min(p_safe)) <= 1e-12 * max(float(np.mean(p_safe)), 1.0):
                p_ref = float(np.mean(p_safe))
                h_f = np.full_like(h_1d, float(PropsSI("H", "P", p_ref, "Q", 0.0, cp_fluid)))
                h_g = np.full_like(h_1d, float(PropsSI("H", "P", p_ref, "Q", 1.0, cp_fluid)))
            else:
                h_f = _eval_props_si_vector(PropsSI, "H", "P", p_safe, "Q", np.zeros_like(p_safe), cp_fluid)
                h_g = _eval_props_si_vector(PropsSI, "H", "P", p_safe, "Q", np.ones_like(p_safe), cp_fluid)
            denom = np.maximum(h_g - h_f, 1e-12)
            x = np.clip((h_1d - h_f) / denom, 0.0, 1.0)

            if prop_lower in ("quality", "x"):
                return x
            if prop_lower == "phase":
                return np.where(h_1d < h_f, 0.0, np.where(h_1d <= h_g, 1.0, 2.0))
            if smooth_w > 0.0:
                x_eff = np.clip((_softplus(h_1d - h_f, smooth_w) - _softplus(h_1d - h_g, smooth_w)) / denom, 0.0, 1.0)
                h_f_ref = h_f - 1.0
                h_g_ref = h_g + 1.0
                h_sub = np.minimum(h_f_ref - _softplus(h_f_ref - h_1d, smooth_w), h_f_ref)
                h_sup = np.maximum(h_g_ref + _softplus(h_1d - h_g_ref, smooth_w), h_g_ref)
                if cp_mode == "optimized" and (np.max(p_safe) - np.min(p_safe)) <= 1e-12 * max(float(np.mean(p_safe)), 1.0):
                    p_ref = float(np.mean(p_safe))
                    val_f = np.full_like(h_1d, float(PropsSI(cp_prop, "P", p_ref, "Q", 0.0, cp_fluid)))
                    val_g = np.full_like(h_1d, float(PropsSI(cp_prop, "P", p_ref, "Q", 1.0, cp_fluid)))
                    val_f_ref = val_f
                    val_g_ref = val_g
                else:
                    val_f = _eval_props_si_vector(PropsSI, cp_prop, "P", p_safe, "Q", np.zeros_like(p_safe), cp_fluid)
                    val_g = _eval_props_si_vector(PropsSI, cp_prop, "P", p_safe, "Q", np.ones_like(p_safe), cp_fluid)
                    val_f_ref = val_f
                    val_g_ref = val_g
                val_sub = _eval_props_si_vector(PropsSI, cp_prop, "H", h_sub, "P", p_safe, cp_fluid)
                val_sup = _eval_props_si_vector(PropsSI, cp_prop, "H", h_sup, "P", p_safe, cp_fluid)
                if cp_prop == "D":
                    v_mix = (
                        (1.0 - x_eff) / np.maximum(val_f, 1e-12)
                        + x_eff / np.maximum(val_g, 1e-12)
                        + (1.0 / np.maximum(val_sub, 1e-12) - 1.0 / np.maximum(val_f_ref, 1e-12))
                        + (1.0 / np.maximum(val_sup, 1e-12) - 1.0 / np.maximum(val_g_ref, 1e-12))
                    )
                    return 1.0 / np.maximum(v_mix, 1e-12)
                return (1.0 - x_eff) * val_f + x_eff * val_g + (val_sub - val_f_ref) + (val_sup - val_g_ref)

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
            return out

        return _eval_props_si_vector(PropsSI, cp_prop, "H", h_1d, "P", p_safe, cp_fluid)

    def _sat_anchors(p_ref: float) -> Tuple[float, ...]:
        """Return ``(h_f, h_g)`` saturation anchors at reference pressure ``p_ref``."""
        hf, hg = _get_sat_enthalpies(np.array([p_ref], dtype=np.float64))
        return (float(hf[0]), float(hg[0]))

    tab_cache = (
        _TabulatedPropertyCache(_raw_two_phase_vec, anchor_fn=_sat_anchors)
        if cp_mode == "optimized" and prop_lower not in ("quality", "x", "phase")
        else None
    )

    def _eval_two_phase(
        fields: Mapping[str, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Evaluate two-phase-safe CoolProp property at quadrature or nodal points."""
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
        if tab_cache is not None and not scalar_mode:
            out = tab_cache.evaluate(h_1d, p_safe)
        else:
            out = _raw_two_phase_vec(h_1d, p_safe)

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
    mode: CoolPropMode = "optimized",
) -> Material:
    """Build a two-phase CoolProp ``Material`` keyed by enthalpy ``h`` and pressure ``p``."""
    cp_mode = _validate_mode(mode)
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
            mode=cp_mode,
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
            "mode": cp_mode,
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

