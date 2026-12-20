#!/usr/bin/env python3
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

"""Auto-generate compact pseudo-API reference files for skills/awkt/references/.

Usage:
    python scripts/generate_skill_api.py           # regenerate references/api_*.md
    python scripts/generate_skill_api.py --check   # exit 1 if any file is out of date
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
from dataclasses import fields as dc_fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import awkt  # noqa: E402
import awkt.assembly as awkt_assembly  # noqa: E402
import awkt.dof as awkt_dof  # noqa: E402
import awkt.io as awkt_io  # noqa: E402
import awkt.materials as awkt_materials  # noqa: E402
import awkt.mesh as awkt_mesh  # noqa: E402
import awkt.postprocess as awkt_postprocess  # noqa: E402
import awkt.solvers as awkt_solvers  # noqa: E402
import awkt.weak_forms as awkt_wf  # noqa: E402


OUT_DIR = REPO_ROOT / "skills" / "awkt" / "references"

FLUID_WF_NAMES = [
    "IncompressibleNavierStokesForm",
    "NonNewtonianNavierStokesForm",
    "MRFNavierStokesForm",
    "IncompressibleEulerForm",
    "MRFEulerForm",
    "LESNavierStokesForm",
    "RANSNavierStokesForm",
    "SpalartAllmarasForm",
    "KOmegaSSTForm",
    "WJBSLEARSMForm",
    "TurbulentWallLawBCForm",
    "compute_wall_distance",
    "make_wall_distance_callable",
    "evaluate_turbulence_eddy_viscosity",
    "EnthalpyTransportForm",
    "LowMachBoilingFlowForm",
    "TensorTransportVolumeForm",
    "TensorUpwindInterfaceForm",
    "TensorBoundaryFluxForm",
    "create_tensor_transport_forms",
]

SOLIDS_PHYSICS_WF_NAMES = [
    "WeakForm",
    "ElementEvalContext",
    "FacetEvalContext",
    "DiffusionForm",
    "ConvectionDiffusionForm",
    "NeumannFluxForm",
    "RobinBCForm",
    "LinearElasticityForm",
    "NeoHookeanForm",
    "ThermoElasticityForm",
    "compute_stress_strain",
    "TimoshenkoBeamForm",
    "PipeStructuralForm",
    "compute_beam_stresses",
    "MindlinShellForm",
    "compute_shell_stress",
    "ThermalRadiationBCForm",
    "P1RadiationForm",
    "MarshakRadiationBCForm",
    "ElectrostaticsForm",
    "JouleHeatingForm",
    "Magnetostatics2DForm",
    "Magnetostatics3DForm",
    "compute_magnetic_field_2d",
    "Waveguide2DForm",
    "MicrowaveFrequencyForm",
    "MicrowavePortBCForm",
    "compute_microwave_heating",
]


def _first_summary(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    if not doc:
        return ""
    # Take the first non-empty paragraph and collapse whitespace
    para = doc.split("\n\n")[0]
    para = re.sub(r"\s+", " ", para).strip()
    if len(para) > 180:
        para = para[:177].rstrip() + "..."
    return para


def _clean_sig(obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj))
    except (ValueError, TypeError):
        return "(...)"
    # Compact verbose typing strings for agent readability
    sig = sig.replace("numpy.ndarray", "NDArray")
    sig = sig.replace("typing.", "")
    sig = sig.replace("pathlib._local.Path", "Path")
    sig = sig.replace("pathlib.Path", "Path")
    sig = re.sub(r"<class '([^']+)'>", r"\1", sig)
    return sig


def _public_methods(cls: type) -> List[Tuple[str, str, str]]:
    """Return (name, sig, summary) for public methods defined on cls (excluding boilerplate)."""
    skip = {
        "__init__",
        "__repr__",
        "__str__",
        "__eq__",
        "__hash__",
        "__dataclass_fields__",
        "compute_element_residual",
        "compute_element_jacobian",
        "compute_element_mass",
        "compute_facet_residual",
        "compute_facet_jacobian",
        "required_fields",
        "material_properties",
    }
    rows: List[Tuple[str, str, str]] = []
    for name, member in cls.__dict__.items():
        if name.startswith("_") or name in skip:
            continue
        if isinstance(member, (staticmethod, classmethod)):
            fn = member.__func__
            sig = _clean_sig(fn)
            rows.append((name, sig, _first_summary(fn)))
        elif inspect.isfunction(member):
            sig = _clean_sig(member)
            # Strip leading 'self, ' or 'self'
            sig = re.sub(r"^\(self,\s*", "(", sig)
            sig = re.sub(r"^\(self\)", "()", sig)
            rows.append((name, sig, _first_summary(member)))
        elif isinstance(member, property):
            rows.append((name, " (property)", _first_summary(member.fget)))
    return rows


def _format_symbol(name: str, obj: Any) -> str:
    lines: List[str] = []
    summary = _first_summary(obj)

    if inspect.isclass(obj):
        sig = _clean_sig(obj)
        lines.append(f"### `class {name}`")
        if summary:
            lines.append(summary)
        lines.append("")
        lines.append("```python")
        lines.append(f"{name}{sig}")
        lines.append("```")

        if is_dataclass(obj):
            f_list = [f"`{f.name}`" for f in dc_fields(obj) if not f.name.startswith("_")]
            if f_list:
                lines.append(f"- **Fields:** {', '.join(f_list)}")

        methods = _public_methods(obj)
        if methods:
            lines.append("- **Key methods:**")
            for mname, msig, msum in methods:
                if msum:
                    lines.append(f"  - `{mname}{msig}` — {msum}")
                else:
                    lines.append(f"  - `{mname}{msig}`")
        lines.append("")
    elif callable(obj):
        sig = _clean_sig(obj)
        lines.append(f"### `{name}`")
        if summary:
            lines.append(summary)
        lines.append("")
        lines.append("```python")
        lines.append(f"{name}{sig}")
        lines.append("```")
        lines.append("")
    else:
        lines.append(f"### `{name}`")
        if summary:
            lines.append(summary)
        lines.append(f"- Type alias / constant: `{obj!r}`")
        lines.append("")

    return "\n".join(lines)


def _render_module_section(title: str, import_path: str, module: Any, names: Sequence[str] | None = None) -> str:
    if names is None:
        names = getattr(module, "__all__", [])
    out = [f"## {title} (`from {import_path} import ...`)", ""]
    for name in names:
        if not hasattr(module, name):
            continue
        obj = getattr(module, name)
        out.append(_format_symbol(name, obj))
    return "\n".join(out)


def build_documents() -> Dict[str, str]:
    header = (
        "<!-- AUTO-GENERATED by scripts/generate_skill_api.py — DO NOT EDIT BY HAND. -->\n"
        f"<!-- AWKT v{awkt.__version__} -->\n\n"
    )

    core = (
        header
        + "# AWKT Core API Reference (`mesh`, `dof`, `assembly`, `io`)\n\n"
        + _render_module_section("Mesh & Geometry", "awkt.mesh", awkt_mesh)
        + "\n"
        + _render_module_section("DOFs & Boundary Conditions", "awkt.dof", awkt_dof)
        + "\n"
        + _render_module_section("Assembler", "awkt.assembly", awkt_assembly)
        + "\n"
        + _render_module_section("I/O & Field Transfer", "awkt.io", awkt_io)
    )

    fluids = (
        header
        + "# AWKT Fluids, Turbulence & Transport Weak Forms (`awkt.weak_forms`)\n\n"
        + _render_module_section(
            "Fluid, Turbulence, Boiling & Tensor Weak Forms",
            "awkt.weak_forms",
            awkt_wf,
            FLUID_WF_NAMES,
        )
    )

    solids_physics = (
        header
        + "# AWKT Solids, Structural, Heat, Radiation & EM Weak Forms (`awkt.weak_forms`)\n\n"
        + _render_module_section(
            "Base, Diffusion, Solids, Structures, Radiation & EM Weak Forms",
            "awkt.weak_forms",
            awkt_wf,
            SOLIDS_PHYSICS_WF_NAMES,
        )
    )

    # Catch any weak_forms symbol not yet assigned to either group
    covered = set(FLUID_WF_NAMES) | set(SOLIDS_PHYSICS_WF_NAMES)
    extras = [n for n in getattr(awkt_wf, "__all__", []) if n not in covered]
    if extras:
        solids_physics += "\n" + _render_module_section("Additional Weak Forms", "awkt.weak_forms", awkt_wf, extras)

    solvers_materials = (
        header
        + "# AWKT Solvers, Materials & Postprocessing API Reference\n\n"
        + _render_module_section("Solvers, Backends & Headless Monitor", "awkt.solvers", awkt_solvers)
        + "\n"
        + _render_module_section("Materials & Property Tables", "awkt.materials", awkt_materials)
        + "\n"
        + _render_module_section("Postprocessing (Vortex Criteria & FTLE)", "awkt.postprocess", awkt_postprocess)
    )

    return {
        "api_core.md": core.rstrip() + "\n",
        "api_fluids.md": fluids.rstrip() + "\n",
        "api_solids_physics.md": solids_physics.rstrip() + "\n",
        "api_solvers_materials.md": solvers_materials.rstrip() + "\n",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate AWKT agent skill API reference files.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that existing reference files match generated output without writing.",
    )
    args = parser.parse_args()

    docs = build_documents()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.check:
        stale: List[str] = []
        for fname, content in docs.items():
            path = OUT_DIR / fname
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(str(path.relative_to(REPO_ROOT)))
        if stale:
            print("Stale API reference files (run `python scripts/generate_skill_api.py`):")
            for s in stale:
                print(f"  - {s}")
            return 1
        print("All skill API reference files are up to date.")
        return 0

    for fname, content in docs.items():
        path = OUT_DIR / fname
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(REPO_ROOT)} ({len(content.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
