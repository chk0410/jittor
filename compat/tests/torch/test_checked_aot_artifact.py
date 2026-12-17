"""Real CPU compilation, disk lookup and the checked compiled input ABI."""

import operator
from pathlib import Path

import pytest
import torch
from torch._inductor.codecache import FxGraphCache
from torch._inductor.output_code import CompiledFxGraphConstantsWithGm

import jittor as jt
from jittor.compat.torch.aot_artifact import compile_checked_fx, load_checked_fx
from jittor.compat.torch.compiler_metadata import _CompilerFakeTensorMode


pytestmark = pytest.mark.skipif(
    jt.compiler.build_config.backend != "cpu",
    reason="The checked persistent FX compiler targets CPU builds",
)


def graph_for(target=operator.add, *, tuple_result=True):
    graph = torch.fx.Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    value = graph.call_function(operator.neg, (graph.call_function(target, (left, right)),))
    graph.output((value,) if tuple_result else value)
    return torch.fx.GraphModule({}, graph)


def test_loaded_native_artifact_uses_the_recorded_graph_and_shape(tmp_path, monkeypatch):
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    graph = graph_for()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    artifact = compile_checked_fx(graph, inputs, tmp_path)
    key = artifact._fx_graph_cache_key
    wrapper = Path(artifact.current_callable.__code__.co_filename)
    assert wrapper.parent == tmp_path / key
    assert wrapper.is_file() and wrapper.with_name("kernel.so").is_file()

    def no_compiler(*args, **kwargs):
        pytest.fail("The persisted native artifact must not start a compiler")

    monkeypatch.setattr("jittor.compat.torch.aot_artifact.subprocess.run", no_compiler)
    replaced = [torch.tensor([-2.0, 5.0]), torch.tensor([4.0, -1.0])]
    record = CompiledFxGraphConstantsWithGm(graph_for())
    loaded, info = FxGraphCache._lookup_graph(key, replaced, True, None, record)
    assert info["cache_state"] == "hit"
    torch.testing.assert_close(loaded(replaced)[0], torch.tensor([-2.0, -4.0]))
    assert jt.core.backend_fallback_count() == 0
    wrong_shape = [torch.ones(3), torch.ones(3)]
    assert FxGraphCache._lookup_graph(key, wrong_shape, True, None, record) == (
        None, {"cache_state": "miss"})
    with pytest.raises(ValueError, match="shape differs"):
        loaded(wrong_shape)
    wrong_graph = CompiledFxGraphConstantsWithGm(graph_for(operator.sub))
    assert FxGraphCache._lookup_graph(key, replaced, True, None, wrong_graph) == (
        None, {"cache_state": "miss"})


def test_native_artifact_rejects_modified_wrapper_before_loading(tmp_path):
    graph = graph_for(operator.mul, tuple_result=False)
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([3.0, 2.0])]
    artifact = compile_checked_fx(graph, inputs, tmp_path)
    torch.testing.assert_close(artifact.unboxed(*inputs), torch.tensor([-6.0, 10.0]))
    wrapper = Path(artifact.current_callable.__code__.co_filename)
    wrapper.write_bytes(wrapper.read_bytes() + b"# unexpected content\n")
    with pytest.raises(ValueError, match="files differ"):
        load_checked_fx(tmp_path, artifact._fx_graph_cache_key)
    with pytest.raises(ValueError, match="Invalid checked FX artifact key"):
        load_checked_fx(tmp_path, "../other")


def test_checked_aot_does_not_accept_unimplemented_graph_nodes(tmp_path):
    with pytest.raises(RuntimeError, match="cannot lower|requires"):
        compile_checked_fx(graph_for(torch.pow), [torch.ones(2), torch.ones(2)], tmp_path)
    assert not list(tmp_path.iterdir())


def test_slots_follow_fx_parameter_order_when_placeholder_is_between_operations(tmp_path):
    graph = torch.fx.Graph()
    first = graph.placeholder("first")
    negated = graph.call_function(operator.neg, (first,))
    second = graph.placeholder("second")
    graph.output(graph.call_function(operator.add, (negated, second)))
    source = torch.fx.GraphModule({}, graph)
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    mode = _CompilerFakeTensorMode(inference=False)
    examples = [mode.from_tensor(value) for value in inputs]
    artifact = compile_checked_fx(source, examples, tmp_path)
    loaded = load_checked_fx(tmp_path, artifact._fx_graph_cache_key)
    torch.testing.assert_close(loaded.unboxed(*inputs), torch.tensor([-1.0, 7.0]))
