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

"""Structural manifold weak forms: Timoshenko beams, pipes, and Mindlin-Reissner shells."""

from awkt.weak_forms.structural.beams import (
    PipeStructuralForm,
    TimoshenkoBeamForm,
    compute_beam_stresses,
)
from awkt.weak_forms.structural.shells import (
    MindlinShellForm,
    compute_shell_stress,
)

__all__ = [
    "MindlinShellForm",
    "PipeStructuralForm",
    "TimoshenkoBeamForm",
    "compute_beam_stresses",
    "compute_shell_stress",
]
