"""Local policy tests. They do not call Kaggle or touch MPS."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import push_texture_resume_after_gate as texture
import push_reno_gate_when_quota as gate


def test_push_only_when_gate_is_done_and_quota_is_open():
    assert texture.decide_push(
        gate_is_pushed=False, gpu_remaining_h=10, session_state="idle",
        kernel_pushed=False, kernel_pending=False, attempts=0, gave_up=False,
    ) == "wait_for_gate"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=0, session_state="idle",
        kernel_pushed=False, kernel_pending=False, attempts=0, gave_up=False,
    ) == "wait_for_quota"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="busy",
        kernel_pushed=False, kernel_pending=False, attempts=0, gave_up=False,
    ) == "wait_for_gate_session"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="unknown",
        kernel_pushed=False, kernel_pending=False, attempts=0, gave_up=False,
    ) == "wait_for_gate_session"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="idle",
        kernel_pushed=False, kernel_pending=True, attempts=0, gave_up=False,
    ) == "wait_pending_confirmation"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="idle",
        kernel_pushed=True, kernel_pending=False, attempts=0, gave_up=False,
    ) == "skip_already_pushed"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="idle",
        kernel_pushed=False, kernel_pending=False, attempts=3, gave_up=False,
    ) == "give_up"
    assert texture.decide_push(
        gate_is_pushed=True, gpu_remaining_h=5, session_state="idle",
        kernel_pushed=False, kernel_pending=False, attempts=0, gave_up=False,
    ) == "push"


def test_status_words_do_not_treat_auth_failure_as_a_session():
    assert texture.classify_kernel_status("401 unauthorized") == "auth_failed"
    assert texture.classify_gate_session("KernelWorkerStatus.RUNNING") == "busy"
    assert texture.classify_gate_session("KernelWorkerStatus.COMPLETE") == "idle"
    assert texture.classify_kernel_status("not found") == "absent"


def test_local_resume_notebooks_match_the_dec5_checklist():
    ok, why = texture.checklist_matches()
    assert ok, why
    for kernel in texture.KERNELS:
        ready, reason = texture.local_kernel_ready(kernel)
        assert ready, reason


def test_recorded_gate_push_blocks_a_second_push(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    status.write_text(json.dumps({
        "pushed": True,
        "kernel_id": gate.KERNEL_ID,
    }))
    monkeypatch.setattr(gate, "STATUS_PATH", status)
    assert gate.kernel_already_recorded() is True
    status.write_text(json.dumps({"pushed": False, "kernel_id": gate.KERNEL_ID}))
    assert gate.kernel_already_recorded() is False
