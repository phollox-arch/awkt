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

"""AWKT: Modular Numba-accelerated multiphysics finite element solver."""

from awkt.assembly import Assembler
from awkt.dof import (
    DirichletBC,
    DOFManager,
    Field,
    flat_to_tensor,
    tensor_to_flat,
)
from awkt.io import read_gmsh, write_pvd, write_vtu
from awkt.materials import (
    Material,
    MaterialDB,
    coolprop_property,
    evaluate_boiling_diagnostics,
    make_coolprop_boiling_material,
    make_coolprop_material,
    two_phase_coolprop_property,
)
from awkt.mesh import ElementBlock, Geometry, get_quadrature, get_reference_element
from awkt.solvers import (
    EigenSolver,
    LinearBackend,
    LinearStaticSolver,
    NewtonRaphsonSolver,
    PETScBackend,
    SciPyBackend,
    TransientSolver,
)
from awkt.weak_forms import (
    ConvectionDiffusionForm,
    DiffusionForm,
    ElectrostaticsForm,
    ElementEvalContext,
    EnthalpyTransportForm,
    FacetEvalContext,
    IncompressibleEulerForm,
    IncompressibleNavierStokesForm,
    JouleHeatingForm,
    LinearElasticityForm,
    LowMachBoilingFlowForm,
    MRFEulerForm,
    MRFNavierStokesForm,
    Magnetostatics2DForm,
    Magnetostatics3DForm,
    MarshakRadiationBCForm,
    MicrowaveFrequencyForm,
    MicrowavePortBCForm,
    MindlinShellForm,
    NeoHookeanForm,
    NeumannFluxForm,
    NonNewtonianNavierStokesForm,
    P1RadiationForm,
    PipeStructuralForm,
    RobinBCForm,
    TensorBoundaryFluxForm,
    TensorTransportVolumeForm,
    TensorUpwindInterfaceForm,
    ThermalRadiationBCForm,
    ThermoElasticityForm,
    TimoshenkoBeamForm,
    Waveguide2DForm,
    WeakForm,
    compute_beam_stresses,
    compute_magnetic_field_2d,
    compute_microwave_heating,
    compute_shell_stress,
    compute_stress_strain,
    create_tensor_transport_forms,
)

__version__ = "0.1.0"

__all__ = [
    "Assembler",
    "ConvectionDiffusionForm",
    "DOFManager",
    "DiffusionForm",
    "DirichletBC",
    "EigenSolver",
    "ElectrostaticsForm",
    "ElementBlock",
    "ElementEvalContext",
    "EnthalpyTransportForm",
    "FacetEvalContext",
    "Field",
    "Geometry",
    "IncompressibleEulerForm",
    "IncompressibleNavierStokesForm",
    "JouleHeatingForm",
    "LinearBackend",
    "LinearElasticityForm",
    "LinearStaticSolver",
    "LowMachBoilingFlowForm",
    "MRFEulerForm",
    "MRFNavierStokesForm",
    "Magnetostatics2DForm",
    "Magnetostatics3DForm",
    "MarshakRadiationBCForm",
    "Material",
    "MaterialDB",
    "MicrowaveFrequencyForm",
    "MicrowavePortBCForm",
    "MindlinShellForm",
    "NeoHookeanForm",
    "NeumannFluxForm",
    "NewtonRaphsonSolver",
    "NonNewtonianNavierStokesForm",
    "P1RadiationForm",
    "PETScBackend",
    "PipeStructuralForm",
    "RobinBCForm",
    "SciPyBackend",
    "TensorBoundaryFluxForm",
    "TensorTransportVolumeForm",
    "TensorUpwindInterfaceForm",
    "ThermalRadiationBCForm",
    "ThermoElasticityForm",
    "TimoshenkoBeamForm",
    "TransientSolver",
    "Waveguide2DForm",
    "WeakForm",
    "__version__",
    "compute_beam_stresses",
    "compute_magnetic_field_2d",
    "compute_microwave_heating",
    "compute_shell_stress",
    "compute_stress_strain",
    "coolprop_property",
    "create_tensor_transport_forms",
    "evaluate_boiling_diagnostics",
    "flat_to_tensor",
    "get_quadrature",
    "get_reference_element",
    "make_coolprop_boiling_material",
    "make_coolprop_material",
    "read_gmsh",
    "tensor_to_flat",
    "two_phase_coolprop_property",
    "write_pvd",
    "write_vtu",
]
