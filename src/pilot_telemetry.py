"""Opt-in, local instrumentation for a future pilot; this module starts no workload.

One recorder owns one logical CUDA device and permits only non-overlapping stages.
External samples are on-demand, not continuous monitoring.  Callers must keep
stage names and output paths free of sensitive information.
"""
from __future__ import annotations

from contextlib import contextmanager
import csv
import io
import json
import math
from pathlib import Path
import re
import subprocess
import time


_UUID = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


class TelemetryError(RuntimeError):
    """Instrumentation failed; do not interpret missing evidence as zero."""

    def __init__(self, message, *, code="telemetry_error"):
        super().__init__(message)
        self.code = code


def _uuid(value):
    value = str(value)
    if not _UUID.fullmatch(value):
        raise TelemetryError("A full physical GPU UUID is required; MIG UUIDs are unsupported")
    return value.lower()


class TorchCudaDevice:
    """Adapter for one logical CUDA device; torch is imported only on request.

    If PyTorch exposes no UUID, an explicit operator assertion can be supplied.
    Such a mapping is *not verified* and must not be presented as established.
    Device ordinals in CUDA_VISIBLE_DEVICES and nvidia-smi need not correspond.
    """
    def __init__(self, device_index=0, *, asserted_uuid=None, torch_module=None):
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise ValueError("device_index must be a nonnegative integer")
        if torch_module is None:
            try:
                import torch as torch_module
            except ImportError as exc:
                raise TelemetryError("PyTorch unavailable; CUDA GPU required") from exc
        self.cuda = torch_module.cuda
        try:
            if not self.cuda.is_available() or device_index >= self.cuda.device_count():
                raise TelemetryError("CUDA GPU required but requested logical device is unavailable")
            props = self.cuda.get_device_properties(device_index)
            capacity = int(props.total_memory)
            if capacity <= 0:
                raise ValueError("invalid capacity")
            observed = getattr(props, "uuid", None)
            actual = _uuid(observed) if observed else None
            asserted = _uuid(asserted_uuid) if asserted_uuid is not None else None
            if actual and asserted and actual != asserted:
                raise TelemetryError("asserted GPU UUID does not match the CUDA device")
            if not actual and not asserted:
                raise TelemetryError("CUDA device UUID unavailable; supply an explicit unverified UUID mapping")
            self.identity = {"cuda_logical_index": device_index,
                             "gpu_uuid": actual or asserted,
                             "uuid_mapping": "cuda_device_properties" if actual else "operator_asserted_unverified",
                             "name": str(props.name), "physical_vram_bytes": capacity,
                             "visible_device_count": int(self.cuda.device_count())}
        except TelemetryError:
            raise
        except Exception as exc:
            raise TelemetryError("CUDA device inspection failed") from exc
        self.index = device_index

    def synchronize(self):
        self.cuda.synchronize(self.index)

    def reset_peaks(self):
        self.cuda.reset_peak_memory_stats(self.index)

    def peaks(self):
        return {"allocated_bytes": int(self.cuda.max_memory_allocated(self.index)),
                "reserved_bytes": int(self.cuda.max_memory_reserved(self.index))}


class NvidiaSmiSampler:
    """Single, synchronous device-wide framebuffer sample selected by UUID.

    The result includes other processes and CUDA contexts; it is not a per-process
    measurement. Polling can miss peaks and nvidia-smi may be absent/restricted.
    """
    def __init__(self, executable="nvidia-smi", *, runner=subprocess.run, timeout=5):
        if not isinstance(executable, str) or not executable or "\x00" in executable:
            raise ValueError("invalid executable")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.executable, self.runner, self.timeout = executable, runner, timeout

    def sample(self, gpu_uuid):
        target = _uuid(gpu_uuid)
        cmd = [self.executable, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
        try:
            result = self.runner(cmd, check=True, capture_output=True, text=True,
                                 timeout=self.timeout, shell=False,
                                 env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C"})
        except (OSError, subprocess.SubprocessError) as exc:
            error = TelemetryError("nvidia-smi unavailable, failed, or timed out")
            if isinstance(exc, subprocess.TimeoutExpired):
                error.code = "timeout"
            elif isinstance(exc, FileNotFoundError):
                error.code = "executable_not_found"
            else:
                error.code = "command_failed"
            raise error from exc
        rows = {}
        try:
            for row in csv.reader(io.StringIO(result.stdout)):
                if len(row) != 2:
                    raise ValueError("unexpected column count")
                uid = _uuid(row[0].strip())
                amount = row[1].strip()
                if uid in rows or not re.fullmatch(r"[0-9]+", amount):
                    raise ValueError("duplicate UUID or unavailable memory")
                rows[uid] = int(amount) * 1024**2
        except (ValueError, TelemetryError, csv.Error) as exc:
            raise TelemetryError("invalid or ambiguous nvidia-smi GPU inventory", code="invalid_inventory") from exc
        if target not in rows:
            raise TelemetryError("selected CUDA GPU UUID not found in nvidia-smi inventory", code="uuid_not_found")
        return rows[target]


class PilotTelemetry:
    """Synchronous stage recorder with injectable device, sampler and clock.

    device must implement identity, synchronize(), reset_peaks(), and peaks().
    No GPU implies an error by default. CPU-only mode is for plumbing tests and
    must be explicitly requested; it cannot produce GPU measurements.
    """
    def __init__(self, device=None, *, require_gpu=True, sampler=None, clock=time.monotonic):
        if require_gpu and device is None:
            raise TelemetryError("CUDA GPU required; no device provided")
        if device is None and sampler is not None:
            raise ValueError("external GPU sampling requires a selected device")
        self.device, self.sampler, self.clock = device, sampler, clock
        self.events = []
        self.active = None
        self._last_time = None
        self.identity = dict(device.identity) if device is not None else None
        if self.identity is not None:
            self.identity["gpu_uuid"] = _uuid(self.identity.get("gpu_uuid"))
        self.limitations = [
            "External device-wide memory samples are intermittent observations, not a continuous or true peak; other processes may contribute.",
            "PyTorch allocator peaks cover this process/device since the latest reset, not all GPU memory; concurrent resets invalidate them.",
            "CUDA logical indices may be remapped by CUDA_VISIBLE_DEVICES; external measurements use a physical UUID, never an ordinal.",
            "MIG UUIDs and multi-device aggregate accounting are unsupported; a single physical GPU is selected.",
            "Stage durations include CUDA synchronization and any sampling within the stage, but exclude setup and boundary sampling.",
            "Injected devices and clocks are not independently verified; synthetic tests are not GPU evidence.",
        ]

    def _now(self):
        now = self.clock()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise TelemetryError("monotonic clock returned an invalid timestamp")
        if self._last_time is not None and now < self._last_time:
            raise TelemetryError("monotonic clock moved backwards")
        self._last_time = now
        return now

    def _event(self, kind, **fields):
        event = {"event": kind, "monotonic_seconds": self._now(), **fields}
        self.events.append(event)
        return event

    def sample_external(self, *, label):
        """Sample explicitly at a stage boundary or inside a long-running stage."""
        if not isinstance(label, str) or not _NAME.fullmatch(label):
            raise ValueError("label must be a nonsecret identifier")
        if self.sampler is None:
            return None
        try:
            value = self.sampler.sample(self.identity["gpu_uuid"])
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid external sample")
        except Exception as exc:
            self._event("external_sample_failed", label=label, stage=self.active,
                        error_type=type(exc).__name__,
                        error_code=getattr(exc, "code", "sample_failed"))
            return None
        return self._event("external_sample", label=label, stage=self.active,
                           gpu_uuid=self.identity["gpu_uuid"], device_used_bytes=value,
                           measurement="intermittent_device_wide_sample_not_continuous_peak")

    @contextmanager
    def stage(self, name):
        """Bracket one stage; instrumentation failures prevent silent success."""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("stage name must be a nonsecret identifier")
        if self.active is not None:
            raise TelemetryError("nested or overlapping stages are unsupported")
        self.active = name
        try:
            try:
                if self.device:
                    self.device.synchronize()
                    self.device.reset_peaks()
            except Exception as exc:
                self._event("stage_setup_failed", stage=name, error_type=type(exc).__name__)
                raise TelemetryError("stage CUDA synchronization or peak reset failed") from exc
            self.sample_external(label="before")
            start = self._event("stage_started", stage=name)["monotonic_seconds"]
            try:
                yield self
            except BaseException as exc:
                try:
                    self._event("stage_workload_failed", stage=name, error_type=type(exc).__name__)
                    self._finish(name, start, "failed", type(exc).__name__)
                except Exception as telemetry_exc:
                    # Preserve the workload exception, but record the instrumentation failure.
                    try:
                        self._event("stage_telemetry_failed", stage=name, error_type=type(telemetry_exc).__name__)
                    except Exception:
                        pass
                raise
            else:
                try:
                    self._finish(name, start, "completed", None)
                except Exception as exc:
                    self._event("stage_telemetry_failed", stage=name, error_type=type(exc).__name__)
                    raise TelemetryError("stage completion telemetry failed") from exc
        finally:
            self.active = None

    def _finish(self, name, start, status, error_type):
        if self.device:
            self.device.synchronize()
        end = self._now()
        peaks = None
        if self.device:
            peaks = self.device.peaks()
            if set(peaks) != {"allocated_bytes", "reserved_bytes"} or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in peaks.values()
            ):
                raise TelemetryError("invalid PyTorch allocator peak values")
        self.events.append({"event": "stage_finished", "stage": name,
                            "monotonic_seconds": end, "elapsed_seconds": end - start,
                            "status": status, "error_type": error_type,
                            "pytorch_allocator_peak_bytes": peaks})
        self.sample_external(label="after")

    def report(self):
        if self.active is not None:
            raise TelemetryError("cannot serialize an active stage")
        samples = [event["device_used_bytes"] for event in self.events if event["event"] == "external_sample"]
        return {"format_version": 1, "device": self.identity,
                "device_adapter_supplied": self.device is not None,
                "external_memory": {"maximum_observed_sample_bytes": max(samples) if samples else None,
                                    "sample_count": len(samples),
                                    "label": "maximum_of_intermittent_device_wide_samples_not_true_peak"},
                "limitations": list(self.limitations), "events": list(self.events)}

    def write_json(self, path):
        """Write new nonsecret evidence only; never overwrite existing artifacts."""
        serialized = json.dumps(self.report(), indent=2, sort_keys=True, allow_nan=False) + "\n"
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(serialized)
