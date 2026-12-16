"""The explicit backend must compile supported code or reject the entire graph."""

import pytest
import torch


def _expression(x, *, y):
    product = x * y
    return -product + (x - 2) / 4


def test_fullgraph_cpu_replays_new_inputs_and_preserves_old_outputs():
    compiled = torch.compile(_expression, backend="jittor", fullgraph=True)
    x = torch.tensor([2., 4.])
    y = torch.tensor([3., 5.])
    first = compiled(x, y=y)
    torch.testing.assert_close(first, torch.tensor([-6., -19.5]))
    second = compiled(y, y=x)
    torch.testing.assert_close(second, torch.tensor([-5.75, -19.25]))
    torch.testing.assert_close(first, torch.tensor([-6., -19.5]))
    torch.testing.assert_close(x, torch.tensor([2., 4.]))
    # A new shape (and input alias pattern) needs a fresh capture.
    z = torch.tensor([1., 2., 3.])
    torch.testing.assert_close(compiled(z, y=z), _expression(z, y=z))
    assert compiled._graph_replay.stats == {
        "captured": 2, "replayed": 3, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_cpu_never_runs_unsupported_user_code(capsys):
    def unsupported(x):
        print("must not execute")
        return x + 1

    def branch(x):
        if x.item() > 0:
            return x * 2
        return x * 3

    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(unsupported, backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(branch, backend="jittor", fullgraph=True)
    assert capsys.readouterr().out == ""


def test_fullgraph_cpu_rejects_unsupported_inputs_options_and_capture():
    compiled = torch.compile(backend="jittor", fullgraph=True)(_expression)
    x = torch.tensor([2., 4.], requires_grad=True)
    with pytest.raises(RuntimeError, match="without gradients"):
        compiled(x, y=x)
    with pytest.raises(RuntimeError, match="equal Tensor argument shapes"):
        compiled(x.detach(), y=torch.ones(1))
    with pytest.raises(RuntimeError, match="static fullgraph"):
        torch.compile(_expression, backend="jittor", fullgraph=True, dynamic=True)
    with torch.autocast(device_type="cpu"), pytest.raises(RuntimeError, match="autocast"):
        compiled(x.detach(), y=x.detach())
    replay = compiled._graph_replay
    replay._capture_now = lambda args, kwargs: None
    with pytest.raises(RuntimeError, match="capture failed"):
        compiled(x.detach(), y=x.detach())
    assert replay.stats["rebuilt"] == 0


def test_fullgraph_backend_discovery_and_method_binding():
    from torch._dynamo.backends.registry import list_backends

    assert list_backends is torch._dynamo.list_backends
    assert list_backends() == ["eager"]
    assert list_backends(exclude_tags=()) == ["eager", "jittor"]

    class Arithmetic:
        scale = 2

        def forward(self, x):
            return x + 2

        def reads_state(self, x):
            return x + self.scale

    arithmetic = Arithmetic()
    x = torch.tensor([1., 2.])
    compiled = torch.compile(arithmetic.forward, backend="jittor", fullgraph=True)
    torch.testing.assert_close(compiled(x), torch.tensor([3., 4.]))
    assert compiled._graph_replay.stats["replayed"] == 1
    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(arithmetic.reads_state, backend="jittor", fullgraph=True)
