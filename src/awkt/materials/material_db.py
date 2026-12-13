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

"""Material database associating properties to domains and weak forms (not geometries)."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any, Callable, Dict, Literal, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable
import numpy as np
from numpy.typing import NDArray

from awkt.mesh.geometry import Geometry, TagIdentifier


@runtime_checkable
class MaterialPropertyProtocol(Protocol):
    """Typed protocol for space/time/field-dependent material property callables."""

    def __call__(
        self,
        fields: Mapping[str, NDArray[np.float64]] = ...,
        coords: Optional[NDArray[np.float64]] = ...,
        time: float = ...,
    ) -> Union[float, int, NDArray[np.float64]]:
        """Evaluate scalar or tensor material property at quadrature points."""
        ...


PropertyCallable = Callable[..., Union[float, int, NDArray[np.float64]]]
PropertyValue = Union[float, int, NDArray[np.float64], PropertyCallable]


def _call_property_fn(
    fn: PropertyCallable,
    fields: Optional[Mapping[str, NDArray[np.float64]]],
    coords: Optional[NDArray[np.float64]],
    time: float,
) -> Union[float, NDArray[np.float64]]:
    """Invoke a user property callable by matching parameter names flexibly."""
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if accepts_varkw:
        if fields:
            kwargs.update(fields)
        if coords is not None:
            kwargs["coords"] = coords
        kwargs["time"] = time
        kwargs["t"] = time
        return fn(**kwargs)

    for pname, param in params.items():
        if pname == "fields":
            kwargs[pname] = fields or {}
        elif pname == "coords":
            kwargs[pname] = coords
        elif pname in ("time", "t"):
            kwargs[pname] = time
        elif fields and pname in fields:
            kwargs[pname] = fields[pname]
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            raise KeyError(
                f"Material property callable parameter '{pname}' could not be matched to "
                f"available fields {list(fields.keys()) if fields else []} or context ('coords', 'time')."
            )
    return fn(**kwargs)


@dataclass
class Material:
    """Named material with constant or field-dependent properties.

    Attributes:
        name: Unique material identifier (e.g., ``'steel'``, ``'aluminum'``).
        properties: Mapping of property name (e.g., ``'k'``, ``'E'``, ``'nu'``, ``'rho'``)
            to a scalar, array/tensor, or callable ``fn(...)``.
        metadata: Optional descriptive metadata.
    """

    name: str
    properties: Dict[str, PropertyValue] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def has(self, prop_name: str) -> bool:
        """Return True if ``prop_name`` is defined on this material."""
        return prop_name in self.properties

    def is_field_dependent(self, prop_name: str) -> bool:
        """Return True if ``prop_name`` is a callable (field/space/time dependent)."""
        if prop_name not in self.properties:
            return False
        return callable(self.properties[prop_name])

    def evaluate(
        self,
        prop_name: str,
        n_elem: int,
        n_qp: int,
        fields: Optional[Mapping[str, NDArray[np.float64]]] = None,
        coords: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        default: Optional[PropertyValue] = None,
    ) -> NDArray[np.float64]:
        """Evaluate a material property at quadrature points, returning at least ``(n_elem, n_qp)``."""
        if prop_name not in self.properties:
            if default is None:
                raise KeyError(f"Property '{prop_name}' not defined on material '{self.name}'.")
            raw: PropertyValue = default
        else:
            raw = self.properties[prop_name]

        if callable(raw):
            val = _call_property_fn(raw, fields=fields, coords=coords, time=time)
        else:
            val = raw

        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim == 0:
            return np.full((n_elem, n_qp), float(arr), dtype=np.float64)
        if arr.shape[:2] == (n_elem, n_qp):
            return arr
        # Treat a 1D array of length n_elem from a callable as per-element scalars;
        # static 1D arrays (e.g. [1, 0] or [0, -9.81, 0]) are always constant vector properties.
        if callable(raw) and arr.ndim == 1 and arr.shape[0] == n_elem:
            return np.broadcast_to(arr[:, None], (n_elem, n_qp)).copy()
        # Constant vector or tensor property (e.g. conductivity tensor (d, d) or vector (d,))
        target_shape = (n_elem, n_qp) + arr.shape
        return np.broadcast_to(arr[(None, None) + (slice(None),) * arr.ndim], target_shape).copy()

    def evaluate_derivative(
        self,
        prop_name: str,
        wrt_field: str,
        n_elem: int,
        n_qp: int,
        fields: Mapping[str, NDArray[np.float64]],
        coords: Optional[NDArray[np.float64]] = None,
        time: float = 0.0,
        eps: float = 1e-6,
    ) -> NDArray[np.float64]:
        """Evaluate d(prop)/d(wrt_field), using explicit ``d<prop>_d<field>`` if present or central FD."""
        explicit_name = f"d{prop_name}_d{wrt_field}"
        if explicit_name in self.properties:
            return self.evaluate(
                explicit_name, n_elem=n_elem, n_qp=n_qp, fields=fields, coords=coords, time=time
            )
        if prop_name not in self.properties or not callable(self.properties[prop_name]):
            return np.zeros((n_elem, n_qp), dtype=np.float64)
        if wrt_field not in fields:
            return np.zeros((n_elem, n_qp), dtype=np.float64)

        base_field = fields[wrt_field]
        step = np.maximum(eps * np.abs(base_field), eps)
        fields_plus = dict(fields)
        fields_minus = dict(fields)
        fields_plus[wrt_field] = base_field + step
        fields_minus[wrt_field] = base_field - step
        f_plus = self.evaluate(prop_name, n_elem=n_elem, n_qp=n_qp, fields=fields_plus, coords=coords, time=time)
        f_minus = self.evaluate(prop_name, n_elem=n_elem, n_qp=n_qp, fields=fields_minus, coords=coords, time=time)
        denom = 2.0 * step
        while denom.ndim < f_plus.ndim:
            denom = denom[..., None]
        return (f_plus - f_minus) / denom


class MaterialDB:
    """Registry of materials and their assignments to ``(domain, weak_form)`` pairs.

    Materials are associated with physical domain tags and weak forms—never
    directly with ``Geometry`` instances—allowing the same mesh to host multiple
    materials or physics models cleanly.
    """

    def __init__(self) -> None:
        """Initialize an empty material registry and ``(domain, weak_form)`` assignment map."""
        self._materials: Dict[str, Material] = {}
        # Keyed by (domain_tag, weak_form_key) -> material_name
        self._assignments: Dict[Tuple[TagIdentifier, str], str] = {}

    def add_material(self, material: Material) -> Material:
        """Register an existing ``Material`` object."""
        self._materials[material.name] = material
        return material

    def load_defaults(self, names: Optional[Sequence[str]] = None) -> "MaterialDB":
        """Register built-in standard materials (``water``, ``air``, ``steel``, ``aluminum``, ``copper``)."""
        from awkt.materials.presets import register_standard_materials

        return register_standard_materials(self, names=names)

    @classmethod
    def with_defaults(cls, names: Optional[Sequence[str]] = None) -> "MaterialDB":
        """Create a ``MaterialDB`` pre-populated with built-in standard materials."""
        return cls().load_defaults(names=names)

    def add_coolprop_material(
        self,
        fluid: str,
        name: Optional[str] = None,
        properties: Sequence[str] = ("rho", "mu", "k", "cp", "h"),
        temp_field: Optional[str] = "T",
        pres_field: Optional[str] = "p",
        default_temperature: float = 293.15,
        default_pressure: float = 101325.0,
        backend: Optional[str] = None,
        mode: Literal["verbose", "optimized"] = "optimized",
    ) -> Material:
        """Create and register a CoolProp-backed ``Material`` in this ``MaterialDB``."""
        from awkt.materials.coolprop import make_coolprop_material

        mat = make_coolprop_material(
            fluid=fluid,
            name=name,
            properties=properties,
            temp_field=temp_field,
            pres_field=pres_field,
            default_temperature=default_temperature,
            default_pressure=default_pressure,
            backend=backend,
            mode=mode,
        )
        return self.add_material(mat)

    def add_coolprop_boiling_material(
        self,
        fluid: str = "Water",
        name: Optional[str] = None,
        enthalpy_field: str = "h",
        pres_field: Optional[str] = "p",
        default_enthalpy: float = 1.0e5,
        default_pressure: float = 101325.0,
        pressure_offset: float = 0.0,
        backend: Optional[str] = None,
        enthalpy_smoothing: float = 0.0,
        mode: Literal["verbose", "optimized"] = "optimized",
    ) -> Material:
        """Create and register a two-phase ``(H, P)`` CoolProp ``Material`` for boiling flows."""
        from awkt.materials.coolprop import make_coolprop_boiling_material

        mat = make_coolprop_boiling_material(
            fluid=fluid,
            name=name,
            enthalpy_field=enthalpy_field,
            pres_field=pres_field,
            default_enthalpy=default_enthalpy,
            default_pressure=default_pressure,
            pressure_offset=pressure_offset,
            backend=backend,
            enthalpy_smoothing=enthalpy_smoothing,
            mode=mode,
        )
        return self.add_material(mat)

    def define_material(
        self,
        name: str,
        properties: Optional[Dict[str, PropertyValue]] = None,
        **kwargs: PropertyValue,
    ) -> Material:
        """Create and register a ``Material`` from a dict and/or keyword arguments."""
        merged: Dict[str, PropertyValue] = {}
        if properties:
            merged.update(properties)
        merged.update(kwargs)
        mat = Material(name=name, properties=merged)
        return self.add_material(mat)

    def get_material(self, name: str) -> Material:
        """Retrieve a registered ``Material`` by name."""
        if name not in self._materials:
            raise KeyError(f"Material '{name}' is not registered in MaterialDB.")
        return self._materials[name]

    def assign(
        self,
        domain: TagIdentifier,
        weak_form: Union[str, Any],
        material_name: str,
    ) -> None:
        """Bind a registered material to a ``(domain, weak_form)`` pair.

        Args:
            domain: Physical group name or integer tag ID.
            weak_form: Weak form instance or its ``name`` string (use ``'*'`` as wildcard).
            material_name: Name of a registered material in this ``MaterialDB``.
        """
        if material_name not in self._materials:
            raise KeyError(f"Cannot assign unknown material '{material_name}'.")
        wf_key = weak_form if isinstance(weak_form, str) else str(weak_form.name)
        self._assignments[(domain, wf_key)] = material_name

    def resolve(
        self,
        domain_tag_id: int,
        weak_form: Union[str, Any],
        geometry: Optional[Geometry] = None,
        ref_dim: Optional[int] = None,
    ) -> Material:
        """Look up the ``Material`` assigned to ``(domain_tag_id, weak_form)``.

        Checks both integer ``domain_tag_id`` and any matching physical group name
        in ``geometry.physical_names`` (filtered by ``ref_dim`` when provided),
        preferring exact ``weak_form`` matches over the ``'*'`` wildcard.
        """
        wf_key = weak_form if isinstance(weak_form, str) else str(weak_form.name)
        candidate_domains: list[TagIdentifier] = [int(domain_tag_id)]
        if geometry is not None:
            for name, (tag_id, tag_dim) in geometry.physical_names.items():
                if int(tag_id) == int(domain_tag_id) and (ref_dim is None or int(tag_dim) == int(ref_dim)):
                    candidate_domains.append(name)

        for wf in (wf_key, "*"):
            for dom in candidate_domains:
                mat_name = self._assignments.get((dom, wf))
                if mat_name is not None:
                    return self._materials[mat_name]

        raise KeyError(
            f"No material assigned in MaterialDB for domain tag {domain_tag_id} "
            f"(aliases={candidate_domains}) and weak form '{wf_key}'."
        )
