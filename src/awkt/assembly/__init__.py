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

"""Numba-accelerated global matrix/vector assembly subpackage."""

from awkt.assembly.assembler import Assembler
from awkt.assembly.sparsity import CSRSparsityPattern, build_csr_pattern, greedy_element_coloring

__all__ = [
    "Assembler",
    "CSRSparsityPattern",
    "build_csr_pattern",
    "greedy_element_coloring",
]
