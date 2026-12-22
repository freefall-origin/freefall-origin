"""Resource-complete evaluation harness for the Cycle 3 80% resource target.

The program target is: at matched capability, a candidate system should use
<=20% of a tuned baseline on every resource axis (an 80% reduction), with no
unmeasured axis silently treated as a pass.

Measured fields are physical (wall/CPU time, sampled RSS). Logical counters
(forward MACs, update writes, parameters, data bytes) are supplied by the
candidate and reported separately. Energy is not instrumented on the current
CPU-only laptop and is therefore recorded as ``None`` with a reason; it blocks
a full gate PASS until measured.

This module is deliberately dependency-light. ``psutil`` is optional: when
present it provides sampled RSS memory; when absent memory fields are None
and marked unmeasured. Timing is never collected with tracemalloc active.
"""
from __future__ import annotations

import os
import platform
import threading
import time
from typing import Any, Callable, Mapping, Sequence

try:  # optional physical-memory sampler (not required for CI/tests)
    import psutil  # type: ignore
except Exception:  # pragma: no cover - exercised when psutil is absent
    psutil = None

TARGET_REDUCTION = 0.80
TARGET_RATIO = 0.20
_RATIO_EPS = 1e-12

# Every axis that participates in the full "80% less of everything" gate.
RESOURCE_AXES: tuple[str, ...] = (
    "training_wall_seconds",
    "training_cpu_seconds",
    "training_peak_rss_bytes",
    "inference_wall_seconds_per_sample",
    "inference_cpu_seconds_per_sample",
    "inference_peak_rss_bytes",
    "training_energy_joules",
    "inference_energy_joules",
    "logical_forward_macs",
    "logical_update_writes",
    "parameters",
    "model_bytes",
    "training_examples",
    "training_data_bytes",
)

# Extra diagnostic fields recorded but not required by the gate.
DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "training_rss_delta_bytes",
    "process_peak_working_set_bytes",
)

DEFAULT_UNMEASURED_REASONS = {
    "training_energy_joules": "energy not instrumented on this CPU-only platform",
    "inference_energy_joules": "energy not instrumented on this CPU-only platform",
}


def environment_info() -> dict[str, Any]:
    """Record the hardware/software context needed to interpret resources."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        if key in os.environ:
            info[key] = os.environ[key]
    if psutil is not None:
        info["psutil"] = getattr(psutil, "__version__", "unknown")
    else:
        info["psutil"] = None
    return info


def _process_peak_working_set_bytes() -> int | None:
    """OS high-water mark for this process, if available.

    In an isolated child process this is a useful peak-memory measure. In a
    long-lived process it is the lifetime high-water mark, so callers should
    prefer ``peak_sampled_rss_bytes`` for per-phase changes.
    """
    if psutil is None:
        return None
    try:
        proc = psutil.Process(os.getpid())
        mi = proc.memory_info()
        for attr in ("peak_wset", "peak_pagefile", "rss"):
            value = getattr(mi, attr, None)
            if value is not None:
                return int(value)
    except Exception:
        return None
    return None


class ResourceMonitor:
    """Context manager measuring wall time, CPU time, and sampled peak RSS.

    Usage::

        with ResourceMonitor(sample_interval=0.005) as mon:
            result = train()
        measured = mon.as_dict()

    Sampling runs on a lightweight daemon thread and reads RSS via optional
    psutil. No tracemalloc is active, so wall/CPU timings are not distorted by
    allocation tracing.
    """

    def __init__(self, sample_interval: float = 0.005):
        self.sample_interval = max(float(sample_interval), 0.0005)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss: int | None = None
        self._rss_start: int | None = None
        self._rss_end: int | None = None
        self._proc: Any = None
        self._wall_start = 0.0
        self._cpu_start = 0.0
        self._wall_seconds = 0.0
        self._cpu_seconds = 0.0
        self._entered = False
        self._exited = False

    def _rss_now(self) -> int | None:
        if self._proc is None:
            return None
        try:
            return int(self._proc.memory_info().rss)
        except Exception:
            return None

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.sample_interval):
            rss = self._rss_now()
            if rss is not None:
                if self._peak_rss is None or rss > self._peak_rss:
                    self._peak_rss = rss

    def __enter__(self) -> "ResourceMonitor":
        if psutil is not None:
            try:
                self._proc = psutil.Process(os.getpid())
            except Exception:
                self._proc = None
        self._rss_start = self._rss_now()
        self._peak_rss = self._rss_start
        self._wall_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self._stop.clear()
        if self._proc is not None:
            self._thread = threading.Thread(
                target=self._sample_loop,
                name="resource-rss-sampler",
                daemon=True,
            )
            self._thread.start()
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if not self._entered:
            raise RuntimeError("ResourceMonitor.__exit__ called before __enter__")
        self._wall_seconds = float(time.perf_counter() - self._wall_start)
        self._cpu_seconds = float(time.process_time() - self._cpu_start)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._rss_end = self._rss_now()
        if self._rss_end is not None:
            if self._peak_rss is None or self._rss_end > self._peak_rss:
                self._peak_rss = self._rss_end
        self._exited = True
        return False

    def as_dict(self) -> dict[str, Any]:
        if not self._exited:
            if not self._entered:
                raise RuntimeError("ResourceMonitor has not been entered")
            # Allow reading inside the block without stopping the monitor.
            now_rss = self._rss_now()
            peak = self._peak_rss
            if now_rss is not None and (peak is None or now_rss > peak):
                peak = now_rss
            return {
                "wall_seconds": float(time.perf_counter() - self._wall_start),
                "cpu_seconds": float(time.process_time() - self._cpu_start),
                "peak_sampled_rss_bytes": peak,
                "rss_start_bytes": self._rss_start,
                "rss_end_bytes": now_rss,
                "rss_delta_bytes": None if (now_rss is None or self._rss_start is None) else int(now_rss - self._rss_start),
                "process_peak_working_set_bytes": _process_peak_working_set_bytes(),
                "sampling_method": "psutil_thread" if self._proc is not None else "unavailable",
            }
        rss_delta = None
        if self._rss_end is not None and self._rss_start is not None:
            rss_delta = int(max(0, (self._peak_rss or self._rss_end) - self._rss_start))
        return {
            "wall_seconds": self._wall_seconds,
            "cpu_seconds": self._cpu_seconds,
            "peak_sampled_rss_bytes": self._peak_rss,
            "rss_start_bytes": self._rss_start,
            "rss_end_bytes": self._rss_end,
            "rss_delta_bytes": rss_delta,
            "process_peak_working_set_bytes": _process_peak_working_set_bytes(),
            "sampling_method": "psutil_thread" if self._proc is not None else "unavailable",
        }


def measure_call(fn: Callable[[], Any], *, sample_interval: float = 0.005) -> tuple[Any, dict[str, Any]]:
    """Run ``fn()`` and return ``(result, measured_resources)``."""
    with ResourceMonitor(sample_interval=sample_interval) as mon:
        result = fn()
    return result, mon.as_dict()


def build_resource_vector(
    *,
    training_measured: Mapping[str, Any],
    inference_measured: Mapping[str, Any] | None = None,
    inference_samples: int | None = None,
    logical: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    unmeasured: Mapping[str, str] | None = None,
    notes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a flat, standardized resource vector from measurements.

    ``training_measured`` and ``inference_measured`` are dictionaries returned
    by :class:`ResourceMonitor` (keys ``wall_seconds``, ``cpu_seconds``,
    ``peak_sampled_rss_bytes``, ...). ``logical`` may contain any of
    ``logical_forward_macs``, ``logical_update_writes``, ``parameters``,
    ``model_bytes``, ``training_examples``, ``training_data_bytes``.
    """
    logical = dict(logical or {})
    vector: dict[str, Any] = {key: None for key in RESOURCE_AXES + DIAGNOSTIC_FIELDS}
    vector["training_wall_seconds"] = float(training_measured["wall_seconds"])
    vector["training_cpu_seconds"] = float(training_measured["cpu_seconds"])
    vector["training_peak_rss_bytes"] = training_measured.get("peak_sampled_rss_bytes")
    delta = training_measured.get("rss_delta_bytes")
    vector["training_rss_delta_bytes"] = None if delta is None else int(delta)
    vector["process_peak_working_set_bytes"] = training_measured.get("process_peak_working_set_bytes")

    if inference_measured is not None and inference_samples is not None and inference_samples > 0:
        vector["inference_wall_seconds_per_sample"] = float(
            inference_measured["wall_seconds"] / inference_samples
        )
        vector["inference_cpu_seconds_per_sample"] = float(
            inference_measured["cpu_seconds"] / inference_samples
        )
        vector["inference_peak_rss_bytes"] = inference_measured.get("peak_sampled_rss_bytes")

    for key in (
        "logical_forward_macs",
        "logical_update_writes",
        "parameters",
        "model_bytes",
        "training_examples",
        "training_data_bytes",
    ):
        if key in logical and logical[key] is not None:
            value = logical[key]
            vector[key] = float(value) if key == "logical_forward_macs" else int(value)

    reasons = dict(DEFAULT_UNMEASURED_REASONS)
    if unmeasured:
        reasons.update(dict(unmeasured))
    for key in RESOURCE_AXES:
        if vector[key] is None and key not in reasons:
            if key.endswith("energy_joules"):
                reasons[key] = "energy not instrumented on this CPU-only platform"
            elif key.endswith("rss_bytes"):
                reasons[key] = "psutil memory sampler unavailable or measurement not supplied"
            else:
                reasons[key] = "not supplied"
    vector["unmeasured_reasons"] = {
        key: reasons[key] for key in RESOURCE_AXES if vector.get(key) is None
    }
    vector["environment"] = dict(environment if environment is not None else environment_info())
    vector["notes"] = dict(notes or {})
    return vector


def compare_resource_vectors(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    axes: Sequence[str] | None = None,
    target_ratio: float = TARGET_RATIO,
) -> dict[str, Any]:
    """Compare candidate to baseline on each resource axis.

    A lower value is better. Status per axis is ``"pass"`` when
    candidate/baseline <= target_ratio, ``"fail"`` when above, and
    ``"unmeasured"`` if either side is missing/null.
    """
    axes = tuple(axes) if axes is not None else RESOURCE_AXES
    out: dict[str, Any] = {}
    for axis in axes:
        b = baseline.get(axis)
        c = candidate.get(axis)
        if not isinstance(b, (int, float)) or not isinstance(c, (int, float)):
            reason = None
            reasons = candidate.get("unmeasured_reasons") or {}
            if isinstance(reasons, Mapping):
                reason = reasons.get(axis)
            if reason is None:
                reason = "baseline or candidate value unavailable"
            out[axis] = {
                "baseline": b, "candidate": c, "ratio": None,
                "reduction": None, "status": "unmeasured", "reason": reason,
            }
            continue
        b = float(b)
        c = float(c)
        if b > 0:
            ratio = c / b
            reduction = 1.0 - ratio
        elif b == 0 and c == 0:
            ratio = 1.0
            reduction = 0.0
        else:
            ratio = float("inf")
            reduction = float("-inf")
        status = "pass" if ratio <= target_ratio + _RATIO_EPS else "fail"
        out[axis] = {
            "baseline": b, "candidate": c, "ratio": ratio,
            "reduction": reduction, "status": status, "reason": None,
        }
    return out


def capability_passes(
    candidate_value: float,
    baseline_value: float,
    *,
    higher_is_better: bool = True,
    tolerance_abs: float = 0.0,
    tolerance_rel: float = 0.0,
) -> bool:
    """Check capability parity against a pre-declared tolerance."""
    margin = abs(float(tolerance_abs)) + abs(float(tolerance_rel)) * abs(float(baseline_value))
    if higher_is_better:
        return float(candidate_value) + margin >= float(baseline_value)
    return float(candidate_value) - margin <= float(baseline_value)


def evaluate_resource_gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    capability_ok: bool,
    axes: Sequence[str] | None = None,
    target_ratio: float = TARGET_RATIO,
    capability_notes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the 80%-everything gate.

    Status is:
      * ``"fail"`` if capability parity fails or any measured axis exceeds the
        target ratio;
      * ``"incomplete"`` if capability passes and no axis fails, but at least
        one required axis is unmeasured;
      * ``"pass"`` only when capability passes and every required axis is
        measured and <= target_ratio.
    """
    comparisons = compare_resource_vectors(
        baseline, candidate, axes=axes, target_ratio=target_ratio
    )
    failed = [a for a, r in comparisons.items() if r["status"] == "fail"]
    missing = [a for a, r in comparisons.items() if r["status"] == "unmeasured"]
    reasons: list[str] = []
    if not capability_ok:
        reasons.append("capability below pre-declared baseline tolerance")
    if failed:
        reasons.append("resource axes above target ratio: " + ", ".join(failed))
    if capability_ok and not failed and missing:
        reasons.append("unmeasured required axes: " + ", ".join(missing))
    if not capability_ok or failed:
        status = "fail"
    elif missing:
        status = "incomplete"
    else:
        status = "pass"
    return {
        "status": status,
        "target_reduction": float(1.0 - target_ratio),
        "target_ratio": float(target_ratio),
        "capability_ok": bool(capability_ok),
        "capability_notes": dict(capability_notes or {}),
        "comparisons": comparisons,
        "failed_axes": failed,
        "unmeasured_axes": missing,
        "reasons": reasons,
    }
