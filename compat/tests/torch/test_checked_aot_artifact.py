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


def test_checked_compiler_entry_dispatches_native_compile_and_hash(tmp_path, monkeypatch):
    from torch._inductor.codecache import compiled_fx_graph_hash
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    graph = graph_for(tuple_result=False)
    key, _ = compiled_fx_graph_hash(graph, inputs)
    calls = []

    def inner(graph_to_compile, examples):
        outcome = compile_fx_inner(graph_to_compile, examples)
        calls.append(outcome._fx_graph_cache_key)
        return outcome

    compiled = compile_fx(graph, inputs, inner_compile=inner,
                          config_patches={"fx_graph_remote_cache": False})
    assert calls == [key] and (tmp_path / key / "kernel.so").is_file()
    torch.testing.assert_close(compiled(*inputs), torch.tensor([-3.0, 3.0]))
    with pytest.raises(NotImplementedError, match="local, untuned"):
        compile_fx(graph, inputs, config_patches={"max_autotune": True})
    with pytest.raises(TypeError, match="pre_grad_custom_pass"):
        compile_fx(graph, inputs, config_patches={"pre_grad_custom_pass": lambda x: x})


def test_checked_autograd_cache_key_scope_and_names():
    from torch._functorch import config
    from torch._functorch._aot_autograd.autograd_cache import autograd_cache_key

    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    graph = graph_for(tuple_result=False)
    other = graph_for(tuple_result=False)
    next(iter(other.graph.nodes)).target = "renamed"
    original, _ = autograd_cache_key(graph, inputs, None)
    renamed, _ = autograd_cache_key(other, inputs, None)
    assert original != renamed
    with config.patch("autograd_cache_normalize_inputs", True):
        normalized, _ = autograd_cache_key(graph, inputs, None)
        assert normalized == autograd_cache_key(other, inputs, None)[0]
        with config.patch(enable_remote_autograd_cache=True):
            with pytest.raises(NotImplementedError, match="enable_remote_autograd_cache"):
                autograd_cache_key(graph, inputs, None)
        assert not config.enable_remote_autograd_cache
    assert not config.autograd_cache_normalize_inputs
    assert autograd_cache_key(graph, inputs, None)[0] == original


def test_portable_config_filters_keys_without_hiding_unsafe_compile_choices(tmp_path, monkeypatch):
    from torch._inductor import config
    from torch._inductor.compile_fx import compile_fx

    assert "fx_graph_cache" not in config.save_config_portable()
    original = config._cache_config_ignore_prefix.copy()
    with config.patch("_cache_config_ignore_prefix", ["max_autotune"]):
        config_snapshot = config.save_config_portable(ignore_private_configs=False)
        assert "max_autotune" not in config_snapshot
        config_snapshot["_cache_config_ignore_prefix"].append("force_disable_caches")
        assert config._cache_config_ignore_prefix == ["max_autotune"]
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
        with pytest.raises(NotImplementedError, match="local, untuned"):
            compile_fx(graph_for(), [torch.ones(2), torch.ones(2)],
                       config_patches={"max_autotune": True})
        assert not list(tmp_path.iterdir())
    assert config._cache_config_ignore_prefix == original
    with pytest.raises(TypeError, match="ignore prefixes"):
        with config.patch("_cache_config_ignore_prefix", "max_autotune"):
            pass


def test_passes_execute_and_cache_rebinds_to_the_unmodified_source(tmp_path, monkeypatch):
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    source = graph_for(tuple_result=False)
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    calls = []

    class PrePass:
        def uuid(self):
            return "test-multiply-pre-pass"

        def __call__(self, graph):
            calls.append("pre")
            for node in graph.nodes:
                if node.target is operator.add:
                    node.target = operator.mul

    class PostPass:
        def uuid(self):
            return "test-shape-post-pass"

        def __call__(self, graph):
            calls.append("post")
            assert any(node.target is operator.mul for node in graph.nodes)

    handles = []

    def inner(graph, input_examples):
        artifact = compile_fx_inner(graph, input_examples)
        handles.append(artifact._fx_graph_cache_key)
        return artifact

    compiled = compile_fx(source, inputs, inner_compile=inner, config_patches={
        "pre_grad_custom_pass": PrePass(), "post_grad_custom_post_pass": PostPass(),
        "dce": True, "enable_auto_functionalized_v2": False,
    })
    torch.testing.assert_close(compiled(*inputs), torch.tensor([-2.0, 10.0]))
    assert calls == ["pre", "post"]
    assert any(node.target is operator.add for node in source.graph.nodes)
    key, = handles
    hit, status = FxGraphCache._lookup_graph(key, inputs, True, None, CompiledFxGraphConstantsWithGm(source))
    assert status["cache_state"] == "hit"
    torch.testing.assert_close(hit(inputs)[0], torch.tensor([-2.0, 10.0]))
    assert calls == ["pre", "post"]
    wrong = CompiledFxGraphConstantsWithGm(graph_for(operator.sub, tuple_result=False))
    assert FxGraphCache._lookup_graph(key, inputs, True, None, wrong) == (None, {"cache_state": "miss"})
    with pytest.raises(NotImplementedError, match="local, untuned"):
        compile_fx(source, inputs, config_patches={"enable_auto_functionalized_v2": True})


def test_combo_kernel_defaults_keep_single_kernel_and_record_cache_policy(tmp_path, monkeypatch):
    import json

    from torch._inductor.compile_fx import compile_fx, compile_fx_inner

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    inputs = [torch.tensor([2.0, -5.0]), torch.tensor([1.0, 2.0])]
    graph = graph_for(tuple_result=False)
    seen = []

    def inner(graph, samples):
        artifact = compile_fx_inner(graph, samples)
        seen.append(artifact._fx_graph_cache_key)
        return artifact

    opts = {"combo_kernels": True, "benchmark_combo_kernel": True}
    result = compile_fx(graph, inputs, inner_compile=inner, config_patches=opts)
    torch.testing.assert_close(result(*inputs), torch.tensor([-3.0, 3.0]))
    entry = json.loads((tmp_path / seen[0] / "manifest.json").read_bytes())
    recipe = entry["metadata"]["recipe"]
    assert {name: recipe[name] for name in opts} == opts
    assert compile_fx(graph, inputs, inner_compile=inner)(*inputs).tolist() == [-3.0, 3.0]
    assert seen[1] != seen[0]
    with pytest.raises(TypeError, match="combo_kernels"):
        compile_fx(graph, inputs, config_patches={"combo_kernels": 1})
