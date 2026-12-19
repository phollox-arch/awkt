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

"""Solver backends and linear, nonlinear, transient, and eigenvalue drivers."""

from awkt.solvers.backends import (
    LinearBackend,
    LinearSolveStats,
    PETScBackend,
    SciPyBackend,
    SciPyMethod,
    SciPyPreconditioner,
)
from awkt.solvers.continuation import ContinuationController, estimate_auto_pseudo_dt
from awkt.solvers.monitor import SolverMonitor, TelemetryFormat
from awkt.solvers.problem import (
    EigenSolver,
    LinearStaticInfo,
    LinearStaticSolver,
    NewtonInfo,
    NewtonRaphsonSolver,
    TransientInfo,
    TransientSolver,
)
from awkt.solvers.segregated import SegregatedCoupledSolver, SegregatedInfo

__all__ = [
    "ContinuationController",
    "EigenSolver",
    "LinearBackend",
    "LinearSolveStats",
    "LinearStaticInfo",
    "LinearStaticSolver",
    "NewtonInfo",
    "NewtonRaphsonSolver",
    "PETScBackend",
    "SciPyBackend",
    "SciPyMethod",
    "SciPyPreconditioner",
    "SegregatedCoupledSolver",
    "SegregatedInfo",
    "SolverMonitor",
    "TelemetryFormat",
    "TransientInfo",
    "TransientSolver",
    "estimate_auto_pseudo_dt",
]
