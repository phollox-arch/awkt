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

"""Curated temperature-dependent solid material database, N-D interpolators, and CSV loader.

Provides:
1. ``TabulatedProperty`` (1D monotone PCHIP / linear interpolation with exact
   analytic derivatives ``df/dT`` for Newton–Raphson tangents).
2. ``NDTabulatedProperty`` (multidimensional rectilinear-grid and scattered N-D
   interpolation for properties depending on multiple fields, e.g. ``E(T, eps)``
   or ``k(T, P)``).
3. ``load_tabulated_property_csv`` and ``load_solid_material_csv`` for importing
   user-supplied 1D or N-D CSV property tables directly into ``MaterialDB``.
4. A zero-dependency catalog of 20 engineering solids in SI units compiled from
   public-domain / open-standard sources (NIST Cryogenic Material Properties,
   Eurocode 2/3 EN 1992-1-2 & EN 1993-1-2, and Touloukian TPRC / open handbook
   consensus data), with ``make_solid_material`` and ``add_solid_material``.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import (
    LinearNDInterpolator,
    NearestNDInterpolator,
    PchipInterpolator,
    RegularGridInterpolator,
)

from awkt.materials.material_db import Material, MaterialDB

OutOfRangeMode = Literal["clamp_warn", "clamp", "raise"]


# ---------------------------------------------------------------------------
# 1D & Multidimensional Tabulated Property Interpolators
# ---------------------------------------------------------------------------


class TabulatedProperty:
    """1D tabulated material property with smooth PCHIP or linear interpolation.

    Callable both directly (``prop(350.0)`` or ``prop(T=arr)``) and inside
    ``MaterialDB`` / ``Material.evaluate(...)`` where field arrays are passed
    as keyword arguments.

    Parameters
    ----------
    axis_values : 1D array-like
        Strictly increasing independent variable samples (e.g. temperature in K).
    values : 1D array-like
        Dependent property values at ``axis_values`` (in SI units).
    field_name : str, default="T"
        Field name matched against ``Material.evaluate(..., fields=...)``.
    method : {"pchip", "linear"}, default="pchip"
        ``"pchip"`` uses shape-preserving monotone cubic Hermite interpolation
        (never overshoots, smooth C1 derivative). ``"linear"`` uses piecewise
        linear interpolation.
    out_of_range : {"clamp_warn", "clamp", "raise"}, default="clamp_warn"
        Behavior when query values fall outside ``[x_min, x_max]``:
        - ``"clamp_warn"``: clamp to boundary and emit a one-time ``UserWarning``
          (safe for Newton line-search trial steps while alerting the user).
        - ``"clamp"``: clamp silently.
        - ``"raise"``: raise ``ValueError``.
    default_input : float, optional
        Fallback input value used when evaluated in a solve that does not define
        ``field_name`` (e.g. isothermal elasticity using ``T_ref = 293.15`` K).
    name : str, optional
        Descriptive label used in warning/error messages.
    """

    def __init__(
        self,
        axis_values: Sequence[float] | NDArray[np.float64],
        values: Sequence[float] | NDArray[np.float64],
        *,
        field_name: str = "T",
        method: Literal["pchip", "linear"] = "pchip",
        out_of_range: OutOfRangeMode = "clamp_warn",
        default_input: Optional[float] = 293.15,
        name: str = "property",
    ) -> None:
        x = np.asarray(axis_values, dtype=np.float64).ravel()
        y = np.asarray(values, dtype=np.float64).ravel()
        if x.size < 2 or x.size != y.size:
            raise ValueError(
                f"TabulatedProperty '{name}' requires >= 2 matching (x, y) points; "
                f"got len(x)={x.size}, len(y)={y.size}."
            )
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError(f"TabulatedProperty '{name}' contains non-finite values.")
        if np.any(np.diff(x) <= 0.0):
            raise ValueError(f"TabulatedProperty '{name}' axis values must be strictly increasing.")
        if method not in ("pchip", "linear"):
            raise ValueError(f"Unknown 1D interpolation method '{method}'. Use 'pchip' or 'linear'.")
        if out_of_range not in ("clamp_warn", "clamp", "raise"):
            raise ValueError(
                f"Unknown out_of_range mode '{out_of_range}'. Use 'clamp_warn', 'clamp', or 'raise'."
            )

        self.x = x
        self.y = y
        self.x_min = float(x[0])
        self.x_max = float(x[-1])
        self.field_name = field_name
        self.method = method
        self.out_of_range = out_of_range
        self.default_input = default_input
        self.name = name
        self._warned = False

        self._pchip = PchipInterpolator(x, y, extrapolate=False) if method == "pchip" else None
        self._pchip_deriv = self._pchip.derivative() if self._pchip is not None else None
        self._lin_slopes = np.diff(y) / np.diff(x)

    def _extract_x(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[NDArray[np.float64], bool]:
        if args:
            raw = args[0]
        elif self.field_name in kwargs:
            raw = kwargs[self.field_name]
        elif self.default_input is not None:
            raw = self.default_input
        else:
            raise KeyError(
                f"TabulatedProperty '{self.name}' requires field '{self.field_name}'."
            )
        arr = np.asarray(raw, dtype=np.float64)
        return arr, arr.ndim == 0

    def _apply_bounds(self, x_arr: NDArray[np.float64]) -> Tuple[NDArray[np.float64], NDArray[np.bool_]]:
        oob = (x_arr < self.x_min) | (x_arr > self.x_max)
        if np.any(oob):
            lo = float(np.nanmin(x_arr))
            hi = float(np.nanmax(x_arr))
            if self.out_of_range == "raise":
                raise ValueError(
                    f"TabulatedProperty '{self.name}' ({self.field_name}) query [{lo:.4g}, {hi:.4g}] "
                    f"is outside valid range [{self.x_min:.4g}, {self.x_max:.4g}]."
                )
            if self.out_of_range == "clamp_warn" and not self._warned:
                self._warned = True
                warnings.warn(
                    f"TabulatedProperty '{self.name}' ({self.field_name}) query [{lo:.4g}, {hi:.4g}] "
                    f"exceeds valid range [{self.x_min:.4g}, {self.x_max:.4g}]; clamping to bounds.",
                    UserWarning,
                    stacklevel=3,
                )
        return np.clip(x_arr, self.x_min, self.x_max), oob

    def __call__(self, *args: Any, **kwargs: Any) -> Union[float, NDArray[np.float64]]:
        x_arr, is_scalar = self._extract_x(args, kwargs)
        x_clamped, _ = self._apply_bounds(x_arr)
        if self._pchip is not None:
            out = np.asarray(self._pchip(x_clamped), dtype=np.float64)
        else:
            out = np.interp(x_clamped, self.x, self.y)
        return float(out) if is_scalar else out

    def derivative(self) -> Callable[..., Union[float, NDArray[np.float64]]]:
        """Return a callable computing ``df / d(field_name)`` (zero in clamped region)."""

        def _df(*args: Any, **kwargs: Any) -> Union[float, NDArray[np.float64]]:
            x_arr, is_scalar = self._extract_x(args, kwargs)
            x_clamped, oob = self._apply_bounds(x_arr)
            if self._pchip_deriv is not None:
                dval = np.asarray(self._pchip_deriv(x_clamped), dtype=np.float64)
            else:
                idx = np.clip(np.searchsorted(self.x, x_clamped, side="right") - 1, 0, self._lin_slopes.size - 1)
                dval = self._lin_slopes[idx].astype(np.float64, copy=True)
            if np.any(oob):
                dval = np.where(oob, 0.0, dval)
            return float(dval) if is_scalar else dval

        return _df


class NDTabulatedProperty:
    """Multidimensional (N-D) tabulated material property interpolator.

    Supports both:
    - **Structured rectilinear grids** via ``scipy.interpolate.RegularGridInterpolator``
      (``method`` in ``"linear"``, ``"cubic"``, ``"pchip"``, ``"nearest"``), and
    - **Scattered N-D point clouds** via ``LinearNDInterpolator`` with
      ``NearestNDInterpolator`` fallback outside the convex hull.

    Parameters
    ----------
    field_names : sequence of str
        Ordered independent field names, e.g. ``("T", "P")`` or ``("T", "porosity")``.
    grid_axes : sequence of 1D arrays, optional
        Coordinate vectors for each axis of a rectilinear grid. Mutually exclusive
        with ``points``.
    values : ndarray
        For ``grid_axes``: N-D array of shape ``(len(ax_0), ..., len(ax_{N-1}))``.
        For ``points``: 1D array of shape ``(n_samples,)``.
    points : ndarray of shape ``(n_samples, N)``, optional
        Scattered sample coordinates. Mutually exclusive with ``grid_axes``.
    method : str, default="linear"
        Interpolation method for rectilinear grids (``"linear"``, ``"cubic"``,
        ``"pchip"``, ``"nearest"``). Scattered clouds always use linear
        Delaunay interpolation with nearest-neighbor fallback outside the hull.
    out_of_range : {"clamp_warn", "clamp", "raise"}, default="clamp_warn"
        Behavior when any axis falls outside the sampled bounding box.
    default_inputs : mapping of str -> float, optional
        Fallback scalar values for fields omitted during evaluation.
    name : str, optional
        Descriptive label used in warning/error messages.
    """

    def __init__(
        self,
        field_names: Sequence[str],
        values: NDArray[np.float64],
        *,
        grid_axes: Optional[Sequence[Sequence[float] | NDArray[np.float64]]] = None,
        points: Optional[NDArray[np.float64]] = None,
        method: str = "linear",
        out_of_range: OutOfRangeMode = "clamp_warn",
        default_inputs: Optional[Mapping[str, float]] = None,
        name: str = "nd_property",
    ) -> None:
        if (grid_axes is None) == (points is None):
            raise ValueError("Specify exactly one of 'grid_axes' or 'points'.")
        if out_of_range not in ("clamp_warn", "clamp", "raise"):
            raise ValueError(
                f"Unknown out_of_range mode '{out_of_range}'. Use 'clamp_warn', 'clamp', or 'raise'."
            )

        self.field_names = tuple(field_names)
        self.ndim = len(self.field_names)
        if self.ndim < 1:
            raise ValueError("NDTabulatedProperty requires at least one field name.")
        self.out_of_range = out_of_range
        self.default_inputs = dict(default_inputs) if default_inputs else {}
        self.name = name
        self._warned = False

        val_arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(val_arr)):
            raise ValueError(f"NDTabulatedProperty '{name}' contains non-finite values.")

        self._rgi: Optional[RegularGridInterpolator] = None
        self._lin_nd: Optional[LinearNDInterpolator] = None
        self._near_nd: Optional[NearestNDInterpolator] = None

        if grid_axes is not None:
            if len(grid_axes) != self.ndim:
                raise ValueError(
                    f"Expected {self.ndim} grid_axes for fields {self.field_names}; got {len(grid_axes)}."
                )
            axes = tuple(np.asarray(ax, dtype=np.float64).ravel() for ax in grid_axes)
            for fname, ax in zip(self.field_names, axes):
                if ax.size < 2 or np.any(np.diff(ax) <= 0.0):
                    raise ValueError(f"Axis '{fname}' must have >= 2 strictly increasing points.")
            expected_shape = tuple(ax.size for ax in axes)
            if val_arr.shape != expected_shape:
                raise ValueError(
                    f"Grid values shape {val_arr.shape} does not match axes shape {expected_shape}."
                )
            self.bounds = tuple((float(ax[0]), float(ax[-1])) for ax in axes)
            self._rgi = RegularGridInterpolator(
                axes, val_arr, method=method, bounds_error=False, fill_value=None
            )
            self.is_structured = True
        else:
            pts = np.asarray(points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != self.ndim:
                raise ValueError(
                    f"points must have shape (n_samples, {self.ndim}); got {pts.shape}."
                )
            if val_arr.ndim != 1 or val_arr.shape[0] != pts.shape[0]:
                raise ValueError(
                    f"Scattered values must have shape ({pts.shape[0]},); got {val_arr.shape}."
                )
            self.bounds = tuple(
                (float(np.min(pts[:, d])), float(np.max(pts[:, d]))) for d in range(self.ndim)
            )
            self._lin_nd = LinearNDInterpolator(pts, val_arr, fill_value=np.nan)
            self._near_nd = NearestNDInterpolator(pts, val_arr)
            self.is_structured = False

    def __call__(self, *args: Any, **kwargs: Any) -> Union[float, NDArray[np.float64]]:
        arrays: list[NDArray[np.float64]] = []
        if args:
            if len(args) != self.ndim:
                raise ValueError(
                    f"NDTabulatedProperty '{self.name}' expects {self.ndim} positional args "
                    f"({self.field_names}); got {len(args)}."
                )
            arrays = [np.asarray(a, dtype=np.float64) for a in args]
        else:
            for fname in self.field_names:
                if fname in kwargs:
                    arrays.append(np.asarray(kwargs[fname], dtype=np.float64))
                elif fname in self.default_inputs:
                    arrays.append(np.asarray(self.default_inputs[fname], dtype=np.float64))
                else:
                    raise KeyError(
                        f"NDTabulatedProperty '{self.name}' requires field '{fname}'."
                    )

        bcast = np.broadcast_arrays(*arrays)
        lead_shape = bcast[0].shape
        is_scalar = lead_shape == ()

        coords = np.stack([a.ravel() for a in bcast], axis=-1)  # (M, ndim)
        for d, (fname, (lo, hi)) in enumerate(zip(self.field_names, self.bounds)):
            col = coords[:, d]
            oob = (col < lo) | (col > hi)
            if np.any(oob):
                qmin, qmax = float(np.nanmin(col)), float(np.nanmax(col))
                if self.out_of_range == "raise":
                    raise ValueError(
                        f"NDTabulatedProperty '{self.name}' axis '{fname}' query "
                        f"[{qmin:.4g}, {qmax:.4g}] outside [{lo:.4g}, {hi:.4g}]."
                    )
                if self.out_of_range == "clamp_warn" and not self._warned:
                    self._warned = True
                    warnings.warn(
                        f"NDTabulatedProperty '{self.name}' axis '{fname}' query "
                        f"[{qmin:.4g}, {qmax:.4g}] exceeds [{lo:.4g}, {hi:.4g}]; clamping to bounds.",
                        UserWarning,
                        stacklevel=2,
                    )
                coords[:, d] = np.clip(col, lo, hi)

        if self._rgi is not None:
            res = np.asarray(self._rgi(coords), dtype=np.float64)
        else:
            assert self._lin_nd is not None and self._near_nd is not None
            res = np.asarray(self._lin_nd(coords), dtype=np.float64)
            nan_mask = np.isnan(res)
            if np.any(nan_mask):
                if self.out_of_range == "raise":
                    raise ValueError(
                        f"NDTabulatedProperty '{self.name}' query lies outside convex hull of samples."
                    )
                if self.out_of_range == "clamp_warn" and not self._warned:
                    self._warned = True
                    warnings.warn(
                        f"NDTabulatedProperty '{self.name}' query lies outside convex hull; "
                        "falling back to nearest-neighbor values.",
                        UserWarning,
                        stacklevel=2,
                    )
                res[nan_mask] = self._near_nd(coords[nan_mask])

        out = res.reshape(lead_shape)
        return float(out) if is_scalar else out


# ---------------------------------------------------------------------------
# CSV Loader for 1D & Multidimensional Solid/Custom Property Tables
# ---------------------------------------------------------------------------


def _parse_csv_table(
    path: Union[str, Path],
) -> Tuple[Dict[str, str], Tuple[str, ...], Dict[str, NDArray[np.float64]]]:
    """Read a CSV file with optional ``# key: value`` comment headers."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Material CSV file not found: {p}")

    metadata: Dict[str, str] = {}
    data_lines: list[str] = []
    with p.open("r", encoding="utf-8") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                comment = stripped.lstrip("#").strip()
                if ":" in comment:
                    k, v = comment.split(":", 1)
                    metadata[k.strip()] = v.strip()
                continue
            data_lines.append(raw)

    if len(data_lines) < 2:
        raise ValueError(f"CSV file '{p}' must contain a header row and at least one data row.")

    reader = csv.DictReader(data_lines)
    if not reader.fieldnames:
        raise ValueError(f"CSV file '{p}' has no column headers.")
    headers = tuple(h.strip() for h in reader.fieldnames)

    cols: Dict[str, list[float]] = {h: [] for h in headers}
    for row_idx, row in enumerate(reader, start=2):
        for orig_h, clean_h in zip(reader.fieldnames, headers):
            val_str = (row.get(orig_h) or "").strip()
            try:
                cols[clean_h].append(float(val_str))
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric entry '{val_str}' in column '{clean_h}' at data row {row_idx} of '{p}'."
                ) from exc

    arrays = {h: np.asarray(v, dtype=np.float64) for h, v in cols.items()}
    return metadata, headers, arrays


def _try_build_nd_property(
    field_names: Sequence[str],
    pts: NDArray[np.float64],
    vals: NDArray[np.float64],
    *,
    method: str,
    out_of_range: OutOfRangeMode,
    default_inputs: Optional[Mapping[str, float]],
    name: str,
) -> NDTabulatedProperty:
    """Build a rectilinear ``NDTabulatedProperty`` if ``pts`` forms a full grid, else scattered."""
    unique_axes = [np.unique(pts[:, d]) for d in range(pts.shape[1])]
    grid_size = int(np.prod([ax.size for ax in unique_axes]))
    if grid_size == pts.shape[0] and all(ax.size >= 2 for ax in unique_axes):
        # Verify exact 1-to-1 grid mapping
        idx_cols = [np.searchsorted(ax, pts[:, d]) for d, ax in enumerate(unique_axes)]
        grid_vals = np.full(tuple(ax.size for ax in unique_axes), np.nan, dtype=np.float64)
        grid_vals[tuple(idx_cols)] = vals
        if not np.any(np.isnan(grid_vals)):
            return NDTabulatedProperty(
                field_names,
                grid_vals,
                grid_axes=unique_axes,
                method=method,
                out_of_range=out_of_range,
                default_inputs=default_inputs,
                name=name,
            )
    return NDTabulatedProperty(
        field_names,
        vals,
        points=pts,
        method=method,
        out_of_range=out_of_range,
        default_inputs=default_inputs,
        name=name,
    )


def load_tabulated_property_csv(
    path: Union[str, Path],
    value_col: str,
    axis_cols: Sequence[str] = ("T",),
    *,
    method: str = "pchip",
    out_of_range: OutOfRangeMode = "clamp_warn",
    default_inputs: Optional[Mapping[str, float]] = None,
) -> Union[TabulatedProperty, NDTabulatedProperty]:
    """Load a single 1D or N-D tabulated property from a CSV file."""
    _meta, headers, cols = _parse_csv_table(path)
    axes = tuple(axis_cols)
    for col in (*axes, value_col):
        if col not in headers:
            raise KeyError(f"Column '{col}' not found in '{path}'. Available: {list(headers)}")

    if len(axes) == 1:
        ax_name = axes[0]
        order = np.argsort(cols[ax_name])
        x = cols[ax_name][order]
        y = cols[value_col][order]
        default_in = (
            default_inputs[ax_name]
            if default_inputs and ax_name in default_inputs
            else (293.15 if ax_name == "T" else float(x[0]))
        )
        m1d: Literal["pchip", "linear"] = "linear" if method == "linear" else "pchip"
        return TabulatedProperty(
            x,
            y,
            field_name=ax_name,
            method=m1d,
            out_of_range=out_of_range,
            default_input=default_in,
            name=f"{Path(path).stem}.{value_col}",
        )

    pts = np.column_stack([cols[c] for c in axes])
    nd_method = method if method in ("linear", "cubic", "pchip", "nearest") else "linear"
    return _try_build_nd_property(
        axes,
        pts,
        cols[value_col],
        method=nd_method,
        out_of_range=out_of_range,
        default_inputs=default_inputs,
        name=f"{Path(path).stem}.{value_col}",
    )


def load_solid_material_csv(
    path: Union[str, Path],
    name: Optional[str] = None,
    *,
    axis_cols: Sequence[str] = ("T",),
    method: str = "pchip",
    out_of_range: OutOfRangeMode = "clamp_warn",
    register_derivatives: bool = True,
    T_ref: float = 293.15,
    default_inputs: Optional[Mapping[str, float]] = None,
) -> Material:
    """Load a multi-property solid/custom material directly from a CSV file.

    Every column not in ``axis_cols`` becomes a property on the returned
    ``Material``. Columns whose values are constant (all equal within ``1e-14``)
    are stored as scalar floats; varying columns become ``TabulatedProperty``
    (1D) or ``NDTabulatedProperty`` (N-D). Comment lines of the form
    ``# source: ...`` are stored in ``material.metadata``.
    """
    meta, headers, cols = _parse_csv_table(path)
    axes = tuple(axis_cols)
    for col in axes:
        if col not in headers:
            raise KeyError(f"Axis column '{col}' not found in '{path}'. Available: {list(headers)}")
    prop_cols = [h for h in headers if h not in axes]
    if not prop_cols:
        raise ValueError(f"CSV file '{path}' contains no property columns beyond {axes}.")

    mat_name = name or meta.get("name") or Path(path).stem
    props: Dict[str, Any] = {}
    if "T" in axes and "T_ref" not in prop_cols:
        props["T_ref"] = float(T_ref)

    for pcol in prop_cols:
        vals = cols[pcol]
        if vals.size == 1 or np.allclose(vals, vals[0], rtol=1e-14, atol=1e-15):
            props[pcol] = float(vals[0])
            continue

        if len(axes) == 1:
            ax_name = axes[0]
            order = np.argsort(cols[ax_name])
            x = cols[ax_name][order]
            y = vals[order]
            default_in = (
                default_inputs[ax_name]
                if default_inputs and ax_name in default_inputs
                else (T_ref if ax_name == "T" else float(x[0]))
            )
            m1d: Literal["pchip", "linear"] = "linear" if method == "linear" else "pchip"
            tp = TabulatedProperty(
                x,
                y,
                field_name=ax_name,
                method=m1d,
                out_of_range=out_of_range,
                default_input=default_in,
                name=f"{mat_name}.{pcol}",
            )
            props[pcol] = tp
            if register_derivatives:
                props[f"d{pcol}_d{ax_name}"] = tp.derivative()
        else:
            pts = np.column_stack([cols[c] for c in axes])
            nd_method = method if method in ("linear", "cubic", "pchip", "nearest") else "linear"
            props[pcol] = _try_build_nd_property(
                axes,
                pts,
                vals,
                method=nd_method,
                out_of_range=out_of_range,
                default_inputs=default_inputs,
                name=f"{mat_name}.{pcol}",
            )

    full_meta: Dict[str, Any] = {
        "phase": "solid",
        "units": "SI",
        "axes": axes,
        "csv_path": str(Path(path)),
    }
    if len(axes) == 1 and axes[0] == "T":
        full_meta["T_min_K"] = float(np.min(cols["T"]))
        full_meta["T_max_K"] = float(np.max(cols["T"]))
    full_meta.update(meta)
    return Material(name=mat_name, properties=props, metadata=full_meta)


# ---------------------------------------------------------------------------
# Curated Open-Source Solid Material Catalog (SI Units, T in K)
# ---------------------------------------------------------------------------
# Sources (all public-domain / open-standard):
#   - NIST Cryogenic Material Properties Database (US Gov, Public Domain):
#     https://trc.nist.gov/cryogenics/materials/materialproperties.htm
#   - Eurocode 3 (EN 1993-1-2:2005) & Eurocode 2 (EN 1992-1-2:2004)
#   - Touloukian et al., Thermophysical Properties of Matter (TPRC Data Series)
#     & NIST Chemistry WebBook / open engineering consensus tables.

_SolidSpec = Dict[str, Any]

SOLID_CATALOG: Dict[str, _SolidSpec] = {
    # ---------------- METALS & ALLOYS ----------------
    "carbon_steel_s355": {
        "category": "metal",
        "description": "Structural carbon steel (S355 / A36 equivalent)",
        "source": "Eurocode 3 (EN 1993-1-2:2005)",
        "reference": "EN 1993-1-2:2005, Section 3.2 & 3.4 (thermal & mechanical properties of carbon steel)",
        "T_K": [293.15, 373.15, 473.15, 573.15, 673.15, 773.15, 873.15, 973.15, 1073.15, 1173.15, 1273.15],
        "rho": 7850.0,
        "nu": 0.30,
        "k": [53.3, 50.7, 47.3, 44.0, 40.7, 37.4, 34.0, 30.7, 27.3, 27.3, 27.3],
        "cp": [440.0, 488.0, 530.0, 565.0, 606.0, 667.0, 760.0, 1008.0, 803.0, 650.0, 650.0],
        "E": [210e9, 210e9, 189e9, 168e9, 147e9, 126e9, 65.1e9, 27.3e9, 18.9e9, 14.2e9, 9.45e9],
        "alpha": [12.16e-6, 12.8e-6, 13.6e-6, 14.4e-6, 15.2e-6, 16.0e-6, 16.8e-6, 17.6e-6, 14.0e-6, 14.0e-6, 14.0e-6],
    },
    "stainless_steel_304": {
        "category": "metal",
        "description": "Austenitic stainless steel AISI 304 / 304L",
        "source": "NIST Cryogenics & Eurocode 3 (EN 1993-1-2 Annex C)",
        "reference": "NIST TRC Cryogenic Properties (304 SS) & EN 1993-1-2:2005 Annex C",
        "T_K": [77.0, 150.0, 200.0, 293.15, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0],
        "rho": 7900.0,
        "nu": 0.29,
        "k": [7.9, 11.4, 13.0, 14.9, 16.6, 18.3, 19.8, 21.3, 22.8, 24.2, 25.6, 27.0],
        "cp": [200.0, 360.0, 415.0, 477.0, 515.0, 538.0, 557.0, 574.0, 588.0, 602.0, 615.0, 628.0],
        "E": [207e9, 203e9, 200e9, 195e9, 188e9, 180e9, 172e9, 163e9, 153e9, 142e9, 130e9, 116e9],
        "alpha": [10.0e-6, 13.2e-6, 14.5e-6, 16.0e-6, 17.2e-6, 17.8e-6, 18.4e-6, 18.9e-6, 19.3e-6, 19.7e-6, 20.0e-6, 20.2e-6],
    },
    "stainless_steel_316l": {
        "category": "metal",
        "description": "Austenitic molybdenum-bearing stainless steel AISI 316L",
        "source": "NIST Cryogenics & Eurocode 3 (EN 1993-1-2 Annex C)",
        "reference": "NIST TRC Cryogenic Properties (316 SS) & EN 1993-1-2:2005 Annex C",
        "T_K": [77.0, 150.0, 200.0, 293.15, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0],
        "rho": 8000.0,
        "nu": 0.30,
        "k": [7.5, 10.8, 12.2, 13.8, 15.6, 17.3, 18.9, 20.5, 22.0, 23.5, 25.0, 26.4],
        "cp": [195.0, 355.0, 410.0, 470.0, 508.0, 532.0, 550.0, 567.0, 582.0, 596.0, 610.0, 623.0],
        "E": [205e9, 201e9, 198e9, 193e9, 186e9, 178e9, 170e9, 161e9, 151e9, 140e9, 128e9, 114e9],
        "alpha": [9.8e-6, 13.0e-6, 14.3e-6, 15.9e-6, 16.8e-6, 17.5e-6, 18.1e-6, 18.6e-6, 19.0e-6, 19.4e-6, 19.7e-6, 20.0e-6],
    },
    "copper_ofhc": {
        "category": "metal",
        "description": "Oxygen-free high-conductivity (OFHC / C10100) copper",
        "source": "NIST Cryogenics & Touloukian TPRC",
        "reference": "NIST TRC Cryogenic Properties (OFHC Cu, RRR=100) & TPRC Vol. 1/4",
        "T_K": [77.0, 150.0, 200.0, 293.15, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
        "rho": 8960.0,
        "nu": 0.34,
        "k": [560.0, 430.0, 413.0, 401.0, 393.0, 386.0, 379.0, 372.0, 366.0, 359.0, 352.0],
        "cp": [195.0, 324.0, 356.0, 385.0, 397.0, 407.0, 417.0, 425.0, 433.0, 442.0, 451.0],
        "E": [134e9, 130e9, 127e9, 120e9, 115e9, 110e9, 105e9, 99e9, 93e9, 86e9, 78e9],
        "alpha": [8.1e-6, 13.8e-6, 15.2e-6, 16.5e-6, 17.3e-6, 18.0e-6, 18.6e-6, 19.3e-6, 20.0e-6, 20.8e-6, 21.7e-6],
    },
    "aluminum_6061_t6": {
        "category": "metal",
        "description": "Precipitation-hardened aluminum alloy 6061-T6",
        "source": "NIST Cryogenics & Touloukian TPRC",
        "reference": "NIST TRC Cryogenic Properties (Al 6061-T6) & TPRC Vol. 1/4",
        "T_K": [77.0, 150.0, 200.0, 293.15, 350.0, 400.0, 450.0, 500.0, 550.0, 600.0],
        "rho": 2700.0,
        "nu": 0.33,
        "k": [83.0, 128.0, 147.0, 167.0, 174.0, 180.0, 184.0, 188.0, 191.0, 193.0],
        "cp": [345.0, 680.0, 795.0, 896.0, 928.0, 949.0, 972.0, 996.0, 1020.0, 1045.0],
        "E": [76.5e9, 74.0e9, 72.2e9, 68.9e9, 66.8e9, 64.5e9, 61.8e9, 58.2e9, 53.5e9, 47.0e9],
        "alpha": [10.8e-6, 17.6e-6, 20.2e-6, 23.2e-6, 24.1e-6, 24.9e-6, 25.6e-6, 26.3e-6, 27.1e-6, 27.9e-6],
    },
    "aluminum_7075_t6": {
        "category": "metal",
        "description": "High-strength aerospace aluminum alloy 7075-T6",
        "source": "Touloukian TPRC & Open Engineering Handbook",
        "reference": "TPRC Data Series & MMPDS/open aerospace handbook consensus for Al 7075-T6",
        "T_K": [200.0, 250.0, 293.15, 350.0, 400.0, 450.0, 500.0, 550.0],
        "rho": 2810.0,
        "nu": 0.33,
        "k": [112.0, 122.0, 130.0, 139.0, 146.0, 152.0, 157.0, 161.0],
        "cp": [770.0, 845.0, 890.0, 930.0, 960.0, 988.0, 1015.0, 1042.0],
        "E": [74.5e9, 73.1e9, 71.7e9, 69.2e9, 66.3e9, 62.5e9, 57.5e9, 51.0e9],
        "alpha": [20.5e-6, 22.1e-6, 23.4e-6, 24.3e-6, 25.1e-6, 25.9e-6, 26.7e-6, 27.5e-6],
    },
    "titanium_ti6al4v": {
        "category": "metal",
        "description": "Alpha-beta titanium alloy Ti-6Al-4V (Grade 5)",
        "source": "NIST Cryogenics & Touloukian TPRC",
        "reference": "NIST TRC Cryogenic Properties (Ti-6Al-4V) & TPRC Vol. 1/4",
        "T_K": [77.0, 150.0, 200.0, 293.15, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0],
        "rho": 4430.0,
        "nu": 0.34,
        "k": [3.3, 4.9, 5.7, 6.7, 7.9, 9.2, 10.6, 12.1, 13.7, 15.3],
        "cp": [220.0, 395.0, 465.0, 526.0, 562.0, 588.0, 612.0, 640.0, 672.0, 710.0],
        "E": [124e9, 120e9, 118e9, 113.8e9, 108e9, 102e9, 96e9, 89e9, 81e9, 71e9],
        "alpha": [5.5e-6, 7.2e-6, 7.9e-6, 8.6e-6, 9.1e-6, 9.5e-6, 9.8e-6, 10.1e-6, 10.4e-6, 10.7e-6],
    },
    "inconel_718": {
        "category": "metal",
        "description": "Nickel-chromium superalloy Inconel 718 (UNS N07718)",
        "source": "NIST Cryogenics & Touloukian TPRC",
        "reference": "NIST TRC Cryogenic Properties (Inconel 718) & open superalloy data",
        "T_K": [77.0, 150.0, 200.0, 293.15, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0],
        "rho": 8190.0,
        "nu": 0.29,
        "k": [6.5, 8.7, 9.8, 11.4, 13.1, 14.7, 16.3, 17.9, 19.6, 21.3, 23.0],
        "cp": [205.0, 335.0, 385.0, 435.0, 462.0, 484.0, 507.0, 531.0, 558.0, 588.0, 620.0],
        "E": [213e9, 209e9, 206e9, 200e9, 194e9, 188e9, 182e9, 175e9, 168e9, 159e9, 148e9],
        "alpha": [8.6e-6, 10.8e-6, 11.8e-6, 13.0e-6, 13.6e-6, 14.1e-6, 14.6e-6, 15.0e-6, 15.5e-6, 16.1e-6, 16.8e-6],
    },
    "brass_c360": {
        "category": "metal",
        "description": "Free-cutting yellow brass (C36000 / CuZn36Pb3)",
        "source": "Touloukian TPRC & Open Engineering Handbook",
        "reference": "TPRC Vol. 1/4 & copper-zinc alloy handbook consensus",
        "T_K": [250.0, 293.15, 350.0, 400.0, 500.0, 600.0, 700.0],
        "rho": 8500.0,
        "nu": 0.34,
        "k": [108.0, 115.0, 123.0, 130.0, 140.0, 148.0, 154.0],
        "cp": [370.0, 380.0, 390.0, 398.0, 412.0, 426.0, 440.0],
        "E": [99e9, 97e9, 94.5e9, 92e9, 86e9, 78e9, 68e9],
        "alpha": [19.5e-6, 20.5e-6, 21.1e-6, 21.6e-6, 22.4e-6, 23.2e-6, 24.0e-6],
    },
    "cast_iron_gray": {
        "category": "metal",
        "description": "Gray cast iron (ASTM A48 Class 30 / EN-GJL-200)",
        "source": "Touloukian TPRC & Open Engineering Handbook",
        "reference": "TPRC Vol. 1/4 & gray cast iron open engineering tables",
        "T_K": [293.15, 373.15, 473.15, 573.15, 673.15, 773.15, 873.15],
        "rho": 7200.0,
        "nu": 0.26,
        "k": [52.0, 50.0, 47.5, 44.5, 41.5, 38.5, 35.5],
        "cp": [460.0, 495.0, 530.0, 565.0, 600.0, 640.0, 685.0],
        "E": [105e9, 103e9, 100e9, 96e9, 91e9, 84e9, 75e9],
        "alpha": [10.8e-6, 11.4e-6, 12.1e-6, 12.7e-6, 13.3e-6, 13.8e-6, 14.3e-6],
    },

    # ---------------- CERAMICS & GLASSES ----------------
    "fused_silica": {
        "category": "ceramic_glass",
        "description": "Amorphous fused silica (SiO2)",
        "source": "NIST SRM & Touloukian TPRC",
        "reference": "NIST SRM 739 / TPRC Vol. 2/5/13 (vitreous silica)",
        "T_K": [200.0, 293.15, 400.0, 500.0, 600.0, 800.0, 1000.0, 1200.0],
        "rho": 2200.0,
        "nu": 0.17,
        "k": [1.14, 1.38, 1.51, 1.62, 1.75, 2.17, 2.87, 4.00],
        "cp": [535.0, 740.0, 870.0, 965.0, 1040.0, 1135.0, 1195.0, 1240.0],
        "E": [71.5e9, 72.7e9, 73.8e9, 74.8e9, 75.7e9, 77.2e9, 78.2e9, 78.5e9],
        "alpha": [0.40e-6, 0.52e-6, 0.58e-6, 0.57e-6, 0.54e-6, 0.50e-6, 0.48e-6, 0.47e-6],
    },
    "borosilicate_glass": {
        "category": "ceramic_glass",
        "description": "Borosilicate 3.3 laboratory glass (Pyrex / Duran)",
        "source": "Touloukian TPRC & ISO 3585",
        "reference": "ISO 3585 & TPRC Vol. 2 (borosilicate glass 3.3)",
        "T_K": [250.0, 293.15, 350.0, 400.0, 500.0, 600.0, 700.0],
        "rho": 2230.0,
        "nu": 0.20,
        "k": [1.06, 1.14, 1.22, 1.28, 1.39, 1.50, 1.62],
        "cp": [740.0, 800.0, 875.0, 935.0, 1020.0, 1085.0, 1135.0],
        "E": [64.0e9, 64.0e9, 64.0e9, 63.8e9, 63.5e9, 63.0e9, 62.0e9],
        "alpha": [3.15e-6, 3.25e-6, 3.30e-6, 3.35e-6, 3.40e-6, 3.45e-6, 3.55e-6],
    },
    "alumina_al2o3": {
        "category": "ceramic_glass",
        "description": "Dense polycrystalline alpha-alumina (99.5% Al2O3)",
        "source": "NIST WebBook & Touloukian TPRC",
        "reference": "NIST SRM 720 / TPRC Vol. 2/5 (polycrystalline Al2O3)",
        "T_K": [293.15, 400.0, 500.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0],
        "rho": 3950.0,
        "nu": 0.22,
        "k": [35.0, 26.5, 20.5, 16.0, 10.5, 7.8, 6.5, 5.8],
        "cp": [775.0, 940.0, 1040.0, 1105.0, 1180.0, 1225.0, 1255.0, 1290.0],
        "E": [380e9, 375e9, 370e9, 365e9, 354e9, 342e9, 326e9, 295e9],
        "alpha": [6.5e-6, 7.2e-6, 7.7e-6, 8.1e-6, 8.6e-6, 9.0e-6, 9.3e-6, 9.6e-6],
    },

    # ---------------- POLYMERS & ELASTOMERS ----------------
    "ptfe": {
        "category": "polymer",
        "description": "Polytetrafluoroethylene (PTFE / Teflon)",
        "source": "NIST Cryogenics & Open Polymer Data",
        "reference": "NIST TRC Cryogenic Properties (PTFE) & open polymer tables",
        "T_K": [77.0, 150.0, 200.0, 250.0, 293.15, 350.0, 400.0, 450.0, 500.0],
        "rho": 2170.0,
        "nu": 0.46,
        "k": [0.225, 0.245, 0.252, 0.256, 0.258, 0.262, 0.266, 0.270, 0.275],
        "cp": [310.0, 560.0, 720.0, 875.0, 1010.0, 1120.0, 1210.0, 1300.0, 1390.0],
        "E": [4.2e9, 2.8e9, 1.8e9, 0.95e9, 0.50e9, 0.28e9, 0.16e9, 0.09e9, 0.05e9],
        "alpha": [55e-6, 80e-6, 95e-6, 110e-6, 125e-6, 145e-6, 165e-6, 185e-6, 210e-6],
    },
    "hdpe": {
        "category": "polymer",
        "description": "High-density polyethylene (HDPE)",
        "source": "Open Polymer Handbook Consensus",
        "reference": "TPRC Vol. 2/5 & Mark Polymer Data Handbook (HDPE)",
        "T_K": [250.0, 273.15, 293.15, 320.0, 340.0, 360.0, 380.0],
        "rho": 955.0,
        "nu": 0.42,
        "k": [0.51, 0.49, 0.46, 0.42, 0.39, 0.36, 0.33],
        "cp": [1650.0, 1800.0, 1950.0, 2200.0, 2450.0, 2800.0, 3300.0],
        "E": [1.55e9, 1.30e9, 1.05e9, 0.72e9, 0.48e9, 0.28e9, 0.14e9],
        "alpha": [105e-6, 115e-6, 125e-6, 145e-6, 165e-6, 190e-6, 220e-6],
    },
    "nylon_66": {
        "category": "polymer",
        "description": "Polyamide 6,6 (Nylon 6,6, dry as molded)",
        "source": "Open Polymer Handbook Consensus",
        "reference": "Mark Polymer Data Handbook & open polyamide tables (PA66)",
        "T_K": [250.0, 293.15, 320.0, 350.0, 380.0, 420.0, 450.0],
        "rho": 1140.0,
        "nu": 0.39,
        "k": [0.26, 0.25, 0.245, 0.24, 0.235, 0.23, 0.225],
        "cp": [1450.0, 1670.0, 1850.0, 2100.0, 2320.0, 2550.0, 2720.0],
        "E": [3.5e9, 2.9e9, 2.1e9, 1.1e9, 0.65e9, 0.40e9, 0.28e9],
        "alpha": [72e-6, 80e-6, 95e-6, 115e-6, 130e-6, 145e-6, 160e-6],
    },
    "silicone_rubber": {
        "category": "elastomer",
        "description": "General-purpose silicone elastomer (Shore 60A, VMQ)",
        "source": "Open Elastomer Handbook Consensus",
        "reference": "Open rubber/elastomer engineering tables (VMQ 60A, above Tg)",
        "T_K": [220.0, 250.0, 293.15, 350.0, 400.0, 450.0, 473.15],
        "rho": 1150.0,
        "nu": 0.48,
        "k": [0.21, 0.205, 0.20, 0.195, 0.19, 0.185, 0.18],
        "cp": [1250.0, 1310.0, 1380.0, 1460.0, 1520.0, 1580.0, 1610.0],
        "E": [5.2e6, 4.3e6, 3.6e6, 3.4e6, 3.3e6, 3.2e6, 3.1e6],
        "alpha": [240e-6, 255e-6, 270e-6, 285e-6, 295e-6, 305e-6, 310e-6],
    },
    "epdm_rubber": {
        "category": "elastomer",
        "description": "Ethylene propylene diene monomer rubber (EPDM, Shore 65A)",
        "source": "Open Elastomer Handbook Consensus",
        "reference": "Open rubber/elastomer engineering tables (EPDM 65A, above Tg)",
        "T_K": [230.0, 260.0, 293.15, 330.0, 360.0, 400.0],
        "rho": 1150.0,
        "nu": 0.48,
        "k": [0.26, 0.255, 0.25, 0.245, 0.24, 0.235],
        "cp": [1650.0, 1780.0, 1920.0, 2060.0, 2180.0, 2320.0],
        "E": [12.0e6, 6.2e6, 4.8e6, 4.4e6, 4.1e6, 3.8e6],
        "alpha": [155e-6, 168e-6, 180e-6, 192e-6, 202e-6, 215e-6],
    },

    # ---------------- CIVIL & COMPOSITES ----------------
    "concrete_siliceous": {
        "category": "civil_composite",
        "description": "Normal-weight siliceous-aggregate structural concrete (C30/37)",
        "source": "Eurocode 2 (EN 1992-1-2:2004)",
        "reference": "EN 1992-1-2:2004, Section 3.3 (upper-limit thermal conductivity & dry cp)",
        "T_K": [293.15, 373.15, 473.15, 573.15, 673.15, 773.15, 873.15, 973.15, 1073.15, 1273.15],
        "rho": 2300.0,
        "nu": 0.20,
        "k": [1.95, 1.77, 1.55, 1.36, 1.19, 1.04, 0.91, 0.81, 0.72, 0.62],
        "cp": [900.0, 900.0, 1000.0, 1050.0, 1100.0, 1100.0, 1100.0, 1100.0, 1100.0, 1100.0],
        "E": [33.0e9, 31.0e9, 26.4e9, 21.5e9, 16.5e9, 11.6e9, 7.3e9, 4.3e9, 2.3e9, 0.66e9],
        "alpha": [9.0e-6, 9.6e-6, 10.6e-6, 11.8e-6, 13.4e-6, 15.6e-6, 18.5e-6, 21.0e-6, 14.0e-6, 14.0e-6],
    },
    "g10_fiberglass": {
        "category": "civil_composite",
        "description": "G-10 woven fiberglass-epoxy laminate (warp direction)",
        "source": "NIST Cryogenics",
        "reference": "NIST TRC Cryogenic Properties (G-10 CR fiberglass epoxy)",
        "T_K": [77.0, 150.0, 200.0, 250.0, 293.15, 350.0],
        "rho": 1850.0,
        "nu": 0.22,
        "k": [0.27, 0.42, 0.51, 0.58, 0.63, 0.68],
        "cp": [260.0, 520.0, 690.0, 860.0, 1020.0, 1210.0],
        "E": [29.5e9, 27.5e9, 26.0e9, 24.5e9, 23.0e9, 20.0e9],
        "alpha": [7.5e-6, 9.5e-6, 10.5e-6, 11.2e-6, 11.8e-6, 13.0e-6],
    },
}

_SOLID_ALIASES: Dict[str, str] = {
    "steel_304": "stainless_steel_304",
    "ss304": "stainless_steel_304",
    "304": "stainless_steel_304",
    "steel_316": "stainless_steel_316l",
    "steel_316l": "stainless_steel_316l",
    "ss316l": "stainless_steel_316l",
    "316l": "stainless_steel_316l",
    "a36": "carbon_steel_s355",
    "s355": "carbon_steel_s355",
    "carbon_steel": "carbon_steel_s355",
    "copper": "copper_ofhc",
    "cu": "copper_ofhc",
    "al6061": "aluminum_6061_t6",
    "6061": "aluminum_6061_t6",
    "al7075": "aluminum_7075_t6",
    "7075": "aluminum_7075_t6",
    "ti64": "titanium_ti6al4v",
    "titanium": "titanium_ti6al4v",
    "in718": "inconel_718",
    "brass": "brass_c360",
    "cast_iron": "cast_iron_gray",
    "quartz": "fused_silica",
    "pyrex": "borosilicate_glass",
    "alumina": "alumina_al2o3",
    "teflon": "ptfe",
    "nylon": "nylon_66",
    "silicone": "silicone_rubber",
    "epdm": "epdm_rubber",
    "concrete": "concrete_siliceous",
    "g10": "g10_fiberglass",
}


def _resolve_solid_key(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = _SOLID_ALIASES.get(key, key)
    if key not in SOLID_CATALOG:
        raise KeyError(
            f"Unknown solid material '{name}'. Available: {list(SOLID_CATALOG.keys())}"
        )
    return key


def list_solid_materials(category: Optional[str] = None) -> Tuple[str, ...]:
    """Return sorted canonical names of built-in temperature-dependent solids.

    Parameters
    ----------
    category : str, optional
        Filter by category (``"metal"``, ``"ceramic_glass"``, ``"polymer"``,
        ``"elastomer"``, ``"civil_composite"``).
    """
    if category is None:
        return tuple(SOLID_CATALOG.keys())
    cat = category.strip().lower()
    return tuple(k for k, spec in SOLID_CATALOG.items() if spec["category"] == cat)


def get_solid_material_info(name: str) -> Dict[str, Any]:
    """Return metadata, citation, temperature range, and 293.15 K preview for a solid."""
    key = _resolve_solid_key(name)
    spec = SOLID_CATALOG[key]
    T_arr = np.asarray(spec["T_K"], dtype=np.float64)
    T_preview = float(np.clip(293.15, T_arr[0], T_arr[-1]))
    preview: Dict[str, float] = {"rho": float(spec["rho"]), "nu": float(spec["nu"])}
    for pname in ("k", "cp", "E", "alpha"):
        preview[pname] = float(PchipInterpolator(T_arr, spec[pname])(T_preview))
    return {
        "name": key,
        "category": spec["category"],
        "description": spec["description"],
        "source": spec["source"],
        "reference": spec["reference"],
        "T_min_K": float(T_arr[0]),
        "T_max_K": float(T_arr[-1]),
        "properties_at_293K": preview,
    }


def make_solid_material(
    name: str,
    *,
    material_name: Optional[str] = None,
    temp_field: str = "T",
    T_ref: float = 293.15,
    constant_at_T: Optional[float] = None,
    method: Literal["pchip", "linear"] = "pchip",
    out_of_range: OutOfRangeMode = "clamp_warn",
    register_derivatives: bool = True,
) -> Material:
    """Create a temperature-dependent (or constant-at-T) ``Material`` from the solid catalog.

    Parameters
    ----------
    name : str
        Canonical name or alias (e.g. ``"stainless_steel_304"``, ``"steel_304"``,
        ``"copper_ofhc"``, ``"ptfe"``, ``"concrete"``).
    material_name : str, optional
        Override ``Material.name`` (defaults to canonical catalog key).
    temp_field : str, default="T"
        Temperature field name matched during ``Material.evaluate``.
    T_ref : float, default=293.15
        Reference temperature [K] stored as ``T_ref`` (for thermoelasticity) and
        used as fallback if evaluated in an isothermal solve.
    constant_at_T : float, optional
        If provided, evaluates ``k``, ``cp``, ``E``, and ``alpha`` once at
        ``constant_at_T`` [K] and stores scalar floats (zero callable overhead
        for linear/isothermal problems).
    method : {"pchip", "linear"}, default="pchip"
        1D interpolation method for temperature-dependent curves.
    out_of_range : {"clamp_warn", "clamp", "raise"}, default="clamp_warn"
        Out-of-range temperature handling.
    register_derivatives : bool, default=True
        Register exact analytic ``d<prop>_d<temp_field>`` callables on the
        ``Material`` for quadratic Newton–Raphson convergence.
    """
    key = _resolve_solid_key(name)
    spec = SOLID_CATALOG[key]
    T_arr = np.asarray(spec["T_K"], dtype=np.float64)
    mat_name = material_name or key

    props: Dict[str, Any] = {
        "rho": float(spec["rho"]),
        "nu": float(spec["nu"]),
        "T_ref": float(T_ref),
    }

    for pname in ("k", "cp", "E", "alpha"):
        tp = TabulatedProperty(
            T_arr,
            spec[pname],
            field_name=temp_field,
            method=method,
            out_of_range=out_of_range,
            default_input=T_ref,
            name=f"{mat_name}.{pname}",
        )
        if constant_at_T is not None:
            props[pname] = float(tp(float(constant_at_T)))
        else:
            props[pname] = tp
            if register_derivatives:
                props[f"d{pname}_d{temp_field}"] = tp.derivative()

    meta: Dict[str, Any] = {
        "phase": "solid",
        "units": "SI",
        "catalog_key": key,
        "category": spec["category"],
        "description": spec["description"],
        "source": spec["source"],
        "reference": spec["reference"],
        "T_min_K": float(T_arr[0]),
        "T_max_K": float(T_arr[-1]),
    }
    if constant_at_T is not None:
        meta["evaluated_constant_T_K"] = float(constant_at_T)

    return Material(name=mat_name, properties=props, metadata=meta)


def add_solid_material(
    mdb: MaterialDB,
    name: str,
    **kwargs: Any,
) -> Material:
    """Create a solid material from the catalog and register it on ``mdb``."""
    mat = make_solid_material(name, **kwargs)
    mdb.add_material(mat)
    return mat
