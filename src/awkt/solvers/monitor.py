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

"""Headless live telemetry and runtime steering for AWKT solvers.

Enables long-running headless/VPS simulations to stream flushed residual,
linear-solver, and custom QoI telemetry to ``telemetry.jsonl`` and/or
``telemetry.csv`` plus an atomically updated ``status.json``, while watching
an optional ``control.json`` file (OpenFOAM ``runTimeModifiable`` style) for
on-the-fly parameter overrides, on-demand checkpoints, or graceful early stops.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Union

import numpy as np
from numpy.typing import NDArray

from awkt.solvers.backends import LinearSolveStats

logger = logging.getLogger("awkt.solvers")

TelemetryFormat = Literal["jsonl", "csv", "both"]

_ALLOWED_CONTROL_KEYS = frozenset(
    {
        "pseudo_dts",
        "pseudo_dt",
        "relaxations",
        "relaxation",
        "max_iter",
        "rtol",
        "atol",
        "dt_max",
        "time_rtol",
        "checkpoint_now",
        "stop_gracefully",
    }
)


class SolverMonitor:
    """File-based live telemetry writer and ``control.json`` steering watcher.

    Parameters
    ----------
    monitor_dir : str or Path
        Directory where ``telemetry.jsonl``, ``telemetry.csv``, ``status.json``,
        and optional ``control.json`` live (created automatically if missing).
    telemetry_format : {"jsonl", "csv", "both"}, default="both"
        Controls which time-series telemetry files are written. ``status.json``
        is always updated atomically as a lightweight live snapshot.
    qoi_fn : callable, optional
        Optional user callback ``qoi_fn(u) -> Mapping[str, float]`` evaluated
        each sweep/step to log physical quantities of interest (e.g. ``tau_w``,
        ``Cd``, ``T_max``) alongside solver residuals.
    checkpoint_fn : callable, optional
        Optional user callback ``checkpoint_fn(u, step_index) -> None`` invoked
        immediately when ``control.json`` sets ``{"checkpoint_now": true}``.
    solver_name : str, default="solver"
        Label recorded in ``status.json`` and telemetry records.
    """

    def __init__(
        self,
        monitor_dir: Union[str, Path],
        *,
        telemetry_format: TelemetryFormat = "both",
        qoi_fn: Optional[Callable[[NDArray[np.float64]], Mapping[str, float]]] = None,
        checkpoint_fn: Optional[Callable[[NDArray[np.float64], int], None]] = None,
        solver_name: str = "solver",
    ) -> None:
        fmt = telemetry_format.lower()
        if fmt not in ("jsonl", "csv", "both"):
            raise ValueError(
                f"telemetry_format must be 'jsonl', 'csv', or 'both'; got {telemetry_format!r}."
            )
        self.monitor_dir = Path(monitor_dir)
        self.monitor_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_format: TelemetryFormat = fmt  # type: ignore[assignment]
        self.qoi_fn = qoi_fn
        self.checkpoint_fn = checkpoint_fn
        self.solver_name = solver_name

        self.jsonl_path = self.monitor_dir / "telemetry.jsonl"
        self.csv_path = self.monitor_dir / "telemetry.csv"
        self.status_path = self.monitor_dir / "status.json"
        self.control_path = self.monitor_dir / "control.json"

        self._t0 = time.perf_counter()
        self._last_control_mtime: Optional[float] = None
        self._csv_fieldnames: Optional[List[str]] = None

        # Start fresh telemetry files for this solve
        if self.telemetry_format in ("jsonl", "both") and self.jsonl_path.exists():
            self.jsonl_path.unlink()
        if self.telemetry_format in ("csv", "both") and self.csv_path.exists():
            self.csv_path.unlink()

    def _atomic_write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def poll_controls(self) -> Dict[str, Any]:
        """Check ``control.json`` for updates since last poll.

        Returns a dict of newly applied whitelisted overrides (empty if unchanged
        or missing). Malformed JSON is logged as a warning and ignored safely.
        """
        if not self.control_path.exists():
            return {}
        try:
            mtime = self.control_path.stat().st_mtime
        except OSError:
            return {}
        if self._last_control_mtime is not None and mtime <= self._last_control_mtime:
            return {}

        try:
            raw = json.loads(self.control_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Ignoring malformed control.json (%s): %s", self.control_path, exc)
            self._last_control_mtime = mtime
            return {}

        self._last_control_mtime = mtime
        if not isinstance(raw, dict):
            logger.warning("Ignoring control.json: top-level JSON value must be an object.")
            return {}

        overrides: Dict[str, Any] = {}
        for k, v in raw.items():
            if k in _ALLOWED_CONTROL_KEYS:
                overrides[k] = v
            else:
                logger.warning("Ignoring unknown control.json key '%s'.", k)
        return overrides

    def maybe_checkpoint(self, u: NDArray[np.float64], step: int, controls: Mapping[str, Any]) -> bool:
        """Invoke ``checkpoint_fn`` if ``controls`` requests ``checkpoint_now``."""
        if controls.get("checkpoint_now") and self.checkpoint_fn is not None:
            self.checkpoint_fn(u.copy(), int(step))
            return True
        return False

    def record(
        self,
        *,
        iteration: int,
        phase: str,
        residual: float,
        rel_residual: float,
        delta_u_rel: Optional[float] = None,
        sim_time: Optional[float] = None,
        dt: Optional[float] = None,
        time_error: Optional[float] = None,
        pseudo_dts: Optional[Sequence[Optional[float]]] = None,
        relaxations: Optional[Sequence[float]] = None,
        linear_stats: Optional[Sequence[Optional[LinearSolveStats]]] = None,
        u: Optional[NDArray[np.float64]] = None,
        state: str = "running",
        note: str = "",
    ) -> Dict[str, Any]:
        """Flush one telemetry record to configured files and update ``status.json``."""
        elapsed = time.perf_counter() - self._t0
        now_iso = datetime.now(timezone.utc).isoformat()

        qois: Dict[str, float] = {}
        if self.qoi_fn is not None and u is not None:
            try:
                raw_qoi = self.qoi_fn(u)
                qois = {str(k): float(v) for k, v in raw_qoi.items()}
            except Exception as exc:
                logger.warning("SolverMonitor qoi_fn failed at iter %d: %s", iteration, exc)

        lin_list = [st.to_dict() if st is not None else None for st in (linear_stats or ())]
        total_lin_iters = sum(st.iterations for st in (linear_stats or ()) if st is not None)
        max_effort = max((st.effort_ratio for st in (linear_stats or ()) if st is not None), default=0.0)

        record: Dict[str, Any] = {
            "timestamp": now_iso,
            "solver": self.solver_name,
            "state": state,
            "iteration": int(iteration),
            "phase": phase,
            "elapsed_s": round(elapsed, 4),
            "residual": float(residual),
            "rel_residual": float(rel_residual),
            "delta_u_rel": None if delta_u_rel is None else float(delta_u_rel),
            "sim_time": None if sim_time is None else float(sim_time),
            "dt": None if dt is None else float(dt),
            "time_error": None if time_error is None else float(time_error),
            "pseudo_dts": None if pseudo_dts is None else [None if v is None else float(v) for v in pseudo_dts],
            "relaxations": None if relaxations is None else [float(v) for v in relaxations],
            "linear_iters_total": int(total_lin_iters),
            "linear_max_effort": round(float(max_effort), 4),
            "linear_stats": lin_list,
            "qois": qois,
            "note": note,
        }

        # 1. JSONL append + flush
        if self.telemetry_format in ("jsonl", "both"):
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
                fh.flush()

        # 2. Flat CSV append + flush
        if self.telemetry_format in ("csv", "both"):
            flat: Dict[str, Any] = {
                "timestamp": now_iso,
                "state": state,
                "iteration": int(iteration),
                "phase": phase,
                "elapsed_s": round(elapsed, 4),
                "residual": float(residual),
                "rel_residual": float(rel_residual),
                "delta_u_rel": "" if delta_u_rel is None else float(delta_u_rel),
                "sim_time": "" if sim_time is None else float(sim_time),
                "dt": "" if dt is None else float(dt),
                "time_error": "" if time_error is None else float(time_error),
                "linear_iters_total": int(total_lin_iters),
                "linear_max_effort": round(float(max_effort), 4),
            }
            if pseudo_dts is not None:
                for g, pdt in enumerate(pseudo_dts):
                    flat[f"pseudo_dt_{g}"] = "" if pdt is None else float(pdt)
            if relaxations is not None:
                for g, rel in enumerate(relaxations):
                    flat[f"relax_{g}"] = float(rel)
            for qk, qv in qois.items():
                flat[f"qoi_{qk}"] = float(qv)
            flat["note"] = note

            write_header = self._csv_fieldnames is None
            if write_header:
                self._csv_fieldnames = list(flat.keys())
            with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._csv_fieldnames, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow(flat)
                fh.flush()

        # 3. Atomic status.json snapshot
        self._atomic_write_json(self.status_path, record)
        return record

    def finalize(
        self,
        *,
        state: str,
        iteration: int,
        residual: float,
        rel_residual: float,
        note: str = "",
        u: Optional[NDArray[np.float64]] = None,
    ) -> None:
        """Write final terminal state to ``status.json``."""
        self.record(
            iteration=iteration,
            phase="final",
            residual=residual,
            rel_residual=rel_residual,
            u=u,
            state=state,
            note=note,
        )


def resolve_monitor(
    monitor: Optional[SolverMonitor],
    monitor_dir: Optional[Union[str, Path]],
    telemetry_format: TelemetryFormat,
    qoi_fn: Optional[Callable[[NDArray[np.float64]], Mapping[str, float]]],
    checkpoint_fn: Optional[Callable[[NDArray[np.float64], int], None]],
    solver_name: str,
) -> Optional[SolverMonitor]:
    """Return an active ``SolverMonitor`` if either ``monitor`` or ``monitor_dir`` is given."""
    if monitor is not None:
        return monitor
    if monitor_dir is not None:
        return SolverMonitor(
            monitor_dir,
            telemetry_format=telemetry_format,
            qoi_fn=qoi_fn,
            checkpoint_fn=checkpoint_fn,
            solver_name=solver_name,
        )
    return None
