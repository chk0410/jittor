"""Checked CPU bytecode hooks exercised through the public compiler entry."""

import gc
import sys
from pathlib import Path
from weakref import ref

import pytest
import torch
from torch._dynamo.convert_frame import register_bytecode_hook


def test_callable_backend_publishes_real_frame_and_executable_code():
    class Arithmetic:
        def forward(self, x, /, *, y):
            return x - y

    instance = Arithmetic()
    other = Arithmetic()
    original = Arithmetic.forward.__code__
    events = []
    artifacts = []

    def hook(old_code, generated_code):
        active = sys._getframe()
        while active is not None:
            if active.f_code.co_name == "_compile" and Path(active.f_code.co_filename).name == "convert_frame.py":
                frame = active.f_locals["frame"]
                break
            active = active.f_back
        else:
            pytest.fail("The hook must observe the real compiler frame")
        assert frame.f_code is original is old_code
        assert frame.f_locals["self"] is instance
        assert frame.f_locals["x"] is x and frame.f_locals["y"] is y
        assert generated_code.co_posonlyargcount == original.co_posonlyargcount
        assert generated_code.co_kwonlyargcount == original.co_kwonlyargcount
        events.append(generated_code)

    def backend(gm, samples):
        artifact = torch.compile(gm, fullgraph=True, backend="jittor")
        artifacts.append(artifact)
        return artifact

    x = torch.tensor([5.0, 7.0])
    y = torch.tensor([2.0, 3.0])
    handle = register_bytecode_hook(hook)
    compiled = torch.compile(instance.forward, fullgraph=True, dynamic=False, backend=backend)
    try:
        torch.testing.assert_close(compiled(x, y=y), torch.tensor([3.0, 4.0]))
        assert len(events) == 1 and len(artifacts) == 1
        generated = events[0]
        slot, = [name for name in generated.co_names if name.startswith("__jittor_checked_dispatch_")]
        Arithmetic.forward.__code__ = generated
        torch.testing.assert_close(instance.forward(y, y=x), torch.tensor([-3.0, -4.0]))
        with pytest.raises(RuntimeError, match="different receiver"):
            other.forward(x, y=y)
        torch._dynamo.eval_frame.remove_from_cache(original)
        torch.testing.assert_close(instance.forward(x, y=y), torch.tensor([3.0, 4.0]))
        assert len(events) == 1 and len(artifacts) == 2
    finally:
        Arithmetic.forward.__code__ = original
        handle.remove()

    reference = ref(compiled)
    del compiled
    gc.collect()
    assert reference() is None and slot not in globals()


def test_invalid_hook_replacement_releases_dispatch_and_recovers_on_retry():
    def negate(value):
        return -value

    def backend(gm, samples):
        return torch.compile(gm, fullgraph=True, backend="jittor")

    def invalid_hook(old_code, generated_code):
        return 0

    original_slots = {key for key in globals() if key.startswith("__jittor_checked_dispatch_")}
    compiled = torch.compile(negate, fullgraph=True, backend=backend)
    handle = register_bytecode_hook(invalid_hook)
    try:
        with pytest.raises(TypeError, match="preserve the original calling convention"):
            compiled(torch.ones(2))
    finally:
        handle.remove()
    assert {key for key in globals() if key.startswith("__jittor_checked_dispatch_")} == original_slots
    torch.testing.assert_close(compiled(torch.ones(2)), -torch.ones(2))


def test_checked_bytecode_hook_preserves_existing_thread_trace():
    def negate(value):
        return -value

    def listener(old_code, generated):
        pytest.fail("The compiler cannot publish a frame captured through an existing tracer")

    def backend(gm, samples):
        return torch.compile(gm, fullgraph=True, backend="jittor")

    def existing_trace(frame, event, arg):
        return existing_trace

    compiled = torch.compile(negate, fullgraph=True, backend=backend)
    handle = register_bytecode_hook(listener)
    previous = sys.gettrace()
    try:
        sys.settrace(existing_trace)
        with pytest.raises(NotImplementedError, match="untraced CPython thread"):
            compiled(torch.ones(2))
        assert sys.gettrace() is existing_trace
    finally:
        sys.settrace(previous)
        handle.remove()
    torch.testing.assert_close(compiled(torch.ones(2)), -torch.ones(2))



def test_stale_hook_removal_does_not_unregister_a_new_listener():
    def negate(value):
        return -value

    def backend(gm, samples):
        return torch.compile(gm, fullgraph=True, backend="jittor")

    def removed_listener(old_code, generated):
        pytest.fail("The removed hook must stay unregistered")

    events = []

    def listener(old_code, generated):
        events.append(old_code)

    first = register_bytecode_hook(removed_listener)
    first.remove()
    with register_bytecode_hook(listener):
        first.remove()
        compiled = torch.compile(negate, fullgraph=True, backend=backend)
        torch.testing.assert_close(compiled(torch.ones(2)), -torch.ones(2))
        assert events == [negate.__code__]

    next_compiled = torch.compile(negate, fullgraph=True, backend=backend)
    torch.testing.assert_close(next_compiled(torch.ones(2)), -torch.ones(2))
    assert events == [negate.__code__]
