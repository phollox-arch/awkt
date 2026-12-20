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

"""Turbulence modeling subpackage: LES, Reichardt wall law, SA, k-omega SST, and WJ-BSL-EARSM."""

from awkt.weak_forms.turbulence.common import (
    WallDistanceSource,
    _decode_omega,
    _eval_molecular_rho_mu,
    _eval_wall_distance_from_ctx,
    _sa_eddy_viscosity,
    _smooth_max,
    _smooth_pos,
    _sst_eddy_viscosity_and_blend,
    compute_wall_distance,
    make_wall_distance_callable,
)
from awkt.weak_forms.turbulence.earsm import (
    WJBSLEARSMForm,
    _earsm_wallin_johansson,
)
from awkt.weak_forms.turbulence.les import LESNavierStokesForm
from awkt.weak_forms.turbulence.rans import RANSNavierStokesForm
from awkt.weak_forms.turbulence.sa import SpalartAllmarasForm
from awkt.weak_forms.turbulence.sst import (
    KOmegaSSTForm,
    _project_strain_material_derivative,
    _smirnov_menter_curvature_factor,
    evaluate_turbulence_eddy_viscosity,
)
from awkt.weak_forms.turbulence.wall_law import (
    TurbulentWallLawBCForm,
    _solve_reichardt_friction_vel,
)

__all__ = [
    "KOmegaSSTForm",
    "LESNavierStokesForm",
    "RANSNavierStokesForm",
    "SpalartAllmarasForm",
    "TurbulentWallLawBCForm",
    "WJBSLEARSMForm",
    "WallDistanceSource",
    "compute_wall_distance",
    "evaluate_turbulence_eddy_viscosity",
    "make_wall_distance_callable",
]
