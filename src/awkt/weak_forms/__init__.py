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
from awkt.weak_forms.elasticity import LinearElasticityForm, ThermoElasticityForm
from awkt.weak_forms.euler import IncompressibleEulerForm
from awkt.weak_forms.navier_stokes import IncompressibleNavierStokesForm
from awkt.weak_forms.rotating import MRFEulerForm, MRFNavierStokesForm
from awkt.weak_forms.tensor_transport import (
    TensorBoundaryFluxForm,
    TensorTransportVolumeForm,
    TensorUpwindInterfaceForm,
    create_tensor_transport_forms,
)
from awkt.weak_forms.thermal_flow import EnthalpyTransportForm, LowMachBoilingFlowForm

__all__ = [
    "ConvectionDiffusionForm",
    "DiffusionForm",
    "ElementEvalContext",
    "EnthalpyTransportForm",
    "FacetEvalContext",
    "IncompressibleEulerForm",
    "IncompressibleNavierStokesForm",
    "LinearElasticityForm",
    "LowMachBoilingFlowForm",
    "MRFEulerForm",
    "MRFNavierStokesForm",
    "NeumannFluxForm",
    "RobinBCForm",
    "TensorBoundaryFluxForm",
    "TensorTransportVolumeForm",
    "TensorUpwindInterfaceForm",
    "ThermoElasticityForm",
    "WeakForm",
    "create_tensor_transport_forms",
]
