"""Actual CPU public capture API; ACL acceptance needs a separate device run."""
import json
import pytest
import jittor as jt


def test_cpu_capture_fresh_owned_records_and_default_closed(tmp_path):
    diagnostics = jt.introspection.diagnostics
    with diagnostics.capture_launches("cpu", capacity=512) as capture:
        for i in range(70):
            x = jt.array([i + 1.0, i + 2.0])
            (x * x + 2).sync()
    (tmp_path / "capture.json").write_text(json.dumps(capture.report, indent=2))
    report = capture.require_complete()
    assert report["backend"] == "cpu" and report["device"] == 0
    assert report["event_kind"] == "cpu_execution_returned"
    assert report["retained"] > 64 and report["dropped"] == 0
    events = report["events"]
    assert all(event["seq"] > report["start_seq"] for event in events)
    assert len({event["seq"] for event in events}) == len(events)
    assert any(event["origin"]["file"].endswith("test_launch_capture.py") for event in events)
    report["events"].clear()
    assert capture.require_complete()["events"]
    with diagnostics.capture_launches("cpu") as empty:
        pass
    assert empty.report["start_seq"] == capture.report["end_seq"]
    assert empty.report["events"] == []
    with pytest.raises(RuntimeError, match="empty or incomplete"):
        empty.require_complete()


def test_cpu_capture_overflow_and_context_exception_cleanup():
    diagnostics = jt.introspection.diagnostics
    with diagnostics.capture_launches("cpu", capacity=1) as capture:
        for i in range(3):
            (jt.array([i + 1.0]) + 1).sync()
    assert capture.report["dropped"] > 0
    with pytest.raises(RuntimeError, match="incomplete"):
        capture.require_complete()
    with pytest.raises(ValueError, match="original error"):
        with diagnostics.capture_launches("cpu") as failed:
            raise ValueError("original error")
    assert failed.report["events"] == []
    with diagnostics.capture_launches("cpu"):
        with pytest.raises(Exception, match="already active"):
            with diagnostics.capture_launches("cpu"):
                pass
    with pytest.raises(RuntimeError, match="single-use"):
        capture.__enter__()
    with pytest.raises(RuntimeError, match="not active"):
        capture.close()


def test_cpu_capture_rejects_invalid_arguments_and_stale_native_token():
    diagnostics = jt.introspection.diagnostics
    for args in (("cpu", -1, 1), ("cpu", 1, 1), ("cpu", 0, 0), ("cpu", 0, 65537), ("cuda", 0, 1)):
        with pytest.raises(ValueError):
            diagnostics.capture_launches(*args)
    token = jt.core.launch_capture_begin("cpu", 0, 1)
    jt.core.launch_capture_end(token)
    with pytest.raises(Exception, match="inactive or stale"):
        jt.core.launch_capture_end(token)
    # Selecting ACL never manufactures an ACL record from CPU work.
    with diagnostics.capture_launches("acl", device=7) as acl:
        (jt.array([1.0]) + 3).sync()
    assert acl.report["events"] == []
    with pytest.raises(RuntimeError, match="empty"):
        acl.require_complete()
