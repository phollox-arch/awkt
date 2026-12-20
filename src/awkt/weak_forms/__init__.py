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

"""Weak forms subpackage (domain physics and boundary conditions)."""

from awkt.weak_forms.base import ElementEvalContext, FacetEvalContext, WeakForm
from awkt.weak_forms.boundary import NeumannFluxForm, RobinBCForm
from awkt.weak_forms.diffusion import ConvectionDiffusionForm, DiffusionForm
from awkt.weak_forms.elasticity import (
    LinearElasticityForm,
    NeoHookeanForm,
    ThermoElasticityForm,
    compute_stress_strain,
)
from awkt.weak_forms.em import (
    ElectrostaticsForm,
    JouleHeatingForm,
    Magnetostatics2DForm,
    Magnetostatics3DForm,
    MicrowaveFrequencyForm,
    MicrowavePortBCForm,
    Waveguide2DForm,
    compute_magnetic_field_2d,
    compute_microwave_heating,
)
from awkt.weak_forms.euler import IncompressibleEulerForm
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm
from awkt.weak_forms.non_newtonian import NonNewtonianNavierStokesForm
from awkt.weak_forms.radiation import (
    MarshakRadiationBCForm,
    P1RadiationForm,
    ThermalRadiationBCForm,
)
from awkt.weak_forms.rotating import MRFEulerForm, MRFNavierStokesForm
from awkt.weak_forms.structural import (
    MindlinShellForm,
    PipeStructuralForm,
    TimoshenkoBeamForm,
    compute_beam_stresses,
    compute_shell_stress,
)
from awkt.weak_forms.tensor_transport import (
    TensorBoundaryFluxForm,
    TensorTransportVolumeForm,
    TensorUpwindInterfaceForm,
    create_tensor_transport_forms,
)
from awkt.weak_forms.thermal_flow import EnthalpyTransportForm, LowMachBoilingFlowForm
from awkt.weak_forms.turbulence import (
    KOmegaSSTForm,
    LESNavierStokesForm,
    RANSNavierStokesForm,
    SpalartAllmarasForm,
    TurbulentWallLawBCForm,
    WJBSLEARSMForm,
    compute_wall_distance,
    evaluate_turbulence_eddy_viscosity,
    make_wall_distance_callable,
)

__all__ = [
    "ConvectionDiffusionForm",
    "DiffusionForm",
    "ElectrostaticsForm",
    "ElementEvalContext",
    "EnthalpyTransportForm",
    "FacetEvalContext",
    "IncompressibleEulerForm",
    "IncompressibleNavierStokesForm",
    "JouleHeatingForm",
    "KOmegaSSTForm",
    "LESNavierStokesForm",
    "LinearElasticityForm",
    "LowMachBoilingFlowForm",
    "MRFEulerForm",
    "MRFNavierStokesForm",
    "Magnetostatics2DForm",
    "Magnetostatics3DForm",
    "MarshakRadiationBCForm",
    "MicrowaveFrequencyForm",
    "MicrowavePortBCForm",
    "MindlinShellForm",
    "NeoHookeanForm",
    "NeumannFluxForm",
    "NonNewtonianNavierStokesForm",
    "P1RadiationForm",
    "PipeStructuralForm",
    "RANSNavierStokesForm",
    "RobinBCForm",
    "SpalartAllmarasForm",
    "TensorBoundaryFluxForm",
    "TensorTransportVolumeForm",
    "TensorUpwindInterfaceForm",
    "ThermalRadiationBCForm",
    "ThermoElasticityForm",
    "TimoshenkoBeamForm",
    "TurbulentWallLawBCForm",
    "WJBSLEARSMForm",
    "Waveguide2DForm",
    "WeakForm",
    "compute_beam_stresses",
    "compute_magnetic_field_2d",
    "compute_microwave_heating",
    "compute_shell_stress",
    "compute_stress_strain",
    "compute_wall_distance",
    "create_tensor_transport_forms",
    "evaluate_turbulence_eddy_viscosity",
    "make_wall_distance_callable",
]
