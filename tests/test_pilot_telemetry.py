"""Synthetic CPU-only tests: no nvidia-smi process, CUDA call, or remote work."""
import json
import subprocess
from types import SimpleNamespace

import pytest

from src.pilot_telemetry import NvidiaSmiSampler, PilotTelemetry, TelemetryError, TorchCudaDevice

UUID_A = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
UUID_B = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


class FakeDevice:
    def __init__(self):
        self.identity = {"gpu_uuid": UUID_B, "cuda_logical_index": 0}
        self.calls = []

    def synchronize(self):
        self.calls.append("sync")

    def reset_peaks(self):
        self.calls.append("reset")

    def peaks(self):
        self.calls.append("peaks")
        return {"allocated_bytes": 123, "reserved_bytes": 456}


class FakeSampler:
    def __init__(self):
        self.values = iter([100, 350, 200])
        self.uuids = []

    def sample(self, uuid):
        self.uuids.append(uuid)
        return next(self.values)


def test_stage_samples_timing_and_serialization(tmp_path):
    device, sampler = FakeDevice(), FakeSampler()
    ticks = iter([10, 11, 12, 14, 17])
    recorder = PilotTelemetry(device, sampler=sampler, clock=lambda: next(ticks))
    with recorder.stage("reward_backward"):
        recorder.sample_external(label="mid")
    report = recorder.report()
    assert device.calls == ["sync", "reset", "sync", "peaks"]
    assert sampler.uuids == [UUID_B.lower()] * 3
    events = report["events"]
    assert [e["event"] for e in events] == ["external_sample", "stage_started", "external_sample", "stage_finished", "external_sample"]
    assert events[3]["elapsed_seconds"] == 3
    assert events[3]["pytorch_allocator_peak_bytes"] == {"allocated_bytes": 123, "reserved_bytes": 456}
    assert report["external_memory"]["maximum_observed_sample_bytes"] == 350
    assert "not_true_peak" in report["external_memory"]["label"]
    path = tmp_path / "telemetry.json"
    recorder.write_json(path)
    assert json.loads(path.read_text()) == report
    with pytest.raises(FileExistsError):
        recorder.write_json(path)


def test_cpu_mode_is_explicit_and_unmeasured():
    with pytest.raises(TelemetryError, match="GPU required"):
        PilotTelemetry()
    recorder = PilotTelemetry(require_gpu=False, clock=iter([1, 4]).__next__)
    with recorder.stage("cpu_test"):
        pass
    assert recorder.report()["events"][-1]["elapsed_seconds"] == 3
    assert recorder.report()["events"][-1]["pytorch_allocator_peak_bytes"] is None
    assert recorder.report()["external_memory"]["maximum_observed_sample_bytes"] is None


def test_workload_failure_is_recorded_without_exception_message():
    recorder = PilotTelemetry(FakeDevice(), clock=iter([1, 2, 3]).__next__)
    with pytest.raises(ValueError, match="secret"):
        with recorder.stage("generation"):
            raise ValueError("secret")
    assert [e["event"] for e in recorder.events] == ["stage_started", "stage_workload_failed", "stage_finished"]
    assert recorder.events[-1]["status"] == "failed"
    assert "secret" not in json.dumps(recorder.report())


def test_setup_and_completion_failures_fail_closed():
    device = FakeDevice()
    def fail():
        raise RuntimeError("private driver output")
    device.reset_peaks = fail
    recorder = PilotTelemetry(device, clock=lambda: 1)
    with pytest.raises(TelemetryError, match="reset"):
        with recorder.stage("generation"):
            pytest.fail("work must not start")
    assert recorder.events[-1]["event"] == "stage_setup_failed"
    assert recorder.active is None
    device = FakeDevice()
    device.peaks = fail
    recorder = PilotTelemetry(device, clock=iter([1, 2, 3]).__next__)
    with pytest.raises(TelemetryError, match="completion"):
        with recorder.stage("generation"):
            pass
    assert recorder.events[-1]["event"] == "stage_telemetry_failed"
    assert "private" not in json.dumps(recorder.report())


def test_workload_exception_survives_telemetry_failure():
    device = FakeDevice()
    device.peaks = lambda: (_ for _ in ()).throw(RuntimeError("driver error"))
    recorder = PilotTelemetry(device, clock=iter([1, 2, 3, 4]).__next__)
    with pytest.raises(ValueError, match="original"):
        with recorder.stage("generation"):
            raise ValueError("original")
    assert [event["event"] for event in recorder.events] == ["stage_started", "stage_workload_failed", "stage_telemetry_failed"]


def test_external_failure_is_explicit_and_optional():
    sampler = SimpleNamespace(sample=lambda _: (_ for _ in ()).throw(TelemetryError("secret")))
    recorder = PilotTelemetry(FakeDevice(), sampler=sampler, clock=iter([1, 2, 3, 4]).__next__)
    with recorder.stage("load"):
        pass
    assert [event["event"] for event in recorder.events] == ["external_sample_failed", "stage_started", "stage_finished", "external_sample_failed"]
    assert recorder.report()["external_memory"]["sample_count"] == 0
    assert "secret" not in json.dumps(recorder.report())


def test_nested_stages_and_bad_clock_rejected():
    recorder = PilotTelemetry(require_gpu=False, clock=iter([2, 3, 4]).__next__)
    with recorder.stage("outer"):
        with pytest.raises(TelemetryError, match="nested"):
            with recorder.stage("inner"):
                pass
        with pytest.raises(TelemetryError, match="active"):
            recorder.report()
    recorder = PilotTelemetry(require_gpu=False, clock=iter([2, 1, 3]).__next__)
    with pytest.raises(TelemetryError, match="completion"):
        with recorder.stage("load"):
            pass


def test_smi_uses_uuid_not_ordinal_and_safe_subprocess():
    calls = []
    def runner(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(stdout=f"{UUID_A}, 100\n{UUID_B}, 25\n")
    sampler = NvidiaSmiSampler(runner=runner)
    assert sampler.sample(UUID_B) == 25 * 1024**2
    cmd, kwargs = calls[0]
    assert cmd == ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"]
    assert kwargs["shell"] is False and kwargs["timeout"] == 5
    assert set(kwargs["env"]) == {"PATH", "LC_ALL"}


@pytest.mark.parametrize("output", [
    f"{UUID_A}, 12\n{UUID_A}, 13\n", f"{UUID_A}, N/A\n", "invalid\n", f"{UUID_B}, 10\n",
    f"MIG-aaaa, 15\n{UUID_A}, 11\n",
])
def test_smi_rejects_ambiguous_or_missing_inventory(output):
    sampler = NvidiaSmiSampler(runner=lambda *a, **k: SimpleNamespace(stdout=output))
    with pytest.raises(TelemetryError):
        sampler.sample(UUID_A)


def test_smi_timeout_and_missing_binary():
    for failure, code in ((FileNotFoundError(), "executable_not_found"),
                          (subprocess.TimeoutExpired("nvidia-smi", 5), "timeout")):
        def runner(*args, **kwargs):
            raise failure
        with pytest.raises(TelemetryError, match="unavailable") as exc:
            NvidiaSmiSampler(runner=runner).sample(UUID_A)
        assert exc.value.code == code


def test_cuda_mapping_and_explicit_device_on_all_operations():
    calls = []
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
        get_device_properties=lambda i: SimpleNamespace(name="synthetic", total_memory=16 * 1024**3, uuid=UUID_B),
        synchronize=lambda i: calls.append(("sync", i)),
        reset_peak_memory_stats=lambda i: calls.append(("reset", i)),
        max_memory_allocated=lambda i: calls.append(("allocated", i)) or 10,
        max_memory_reserved=lambda i: calls.append(("reserved", i)) or 20)
    device = TorchCudaDevice(0, torch_module=SimpleNamespace(cuda=cuda))
    assert device.identity["gpu_uuid"] == UUID_B.lower()
    assert device.identity["visible_device_count"] == 2
    device.synchronize(); device.reset_peaks(); assert device.peaks()["reserved_bytes"] == 20
    assert calls == [("sync", 0), ("reset", 0), ("allocated", 0), ("reserved", 0)]
    with pytest.raises(TelemetryError, match="does not match"):
        TorchCudaDevice(0, asserted_uuid=UUID_A, torch_module=SimpleNamespace(cuda=cuda))
    cuda.get_device_properties = lambda i: SimpleNamespace(name="synthetic", total_memory=1)
    with pytest.raises(TelemetryError, match="UUID unavailable"):
        TorchCudaDevice(0, torch_module=SimpleNamespace(cuda=cuda))
    assert TorchCudaDevice(0, asserted_uuid=UUID_A, torch_module=SimpleNamespace(cuda=cuda)).identity["uuid_mapping"] == "operator_asserted_unverified"
    cuda.is_available = lambda: False
    with pytest.raises(TelemetryError, match="GPU required"):
        TorchCudaDevice(0, torch_module=SimpleNamespace(cuda=cuda))
