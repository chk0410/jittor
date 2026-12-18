"""A genuine compiled specialization survives persistence and rejects mismatched launch ABI."""

from dataclasses import replace
import pickle

import pytest
import torch

import jittor as jt


def test_fixed_vllm_triton_qualname_names_real_artifact_owner():
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from jittor.compat.triton.persistent_launcher import CachingAutotuner as Artifact

    assert CachingAutotuner is Artifact
    assert Artifact.__module__ == "jittor.compat.triton.persistent_launcher"


@pytest.fixture
def negated():
    from jittor.compat.triton import backend

    triton = backend.real_triton()
    if triton is None:
        pytest.skip("requires the native Triton compiler")
    import triton.language as tl

    @triton.jit
    def neg(out, x, n, block: tl.constexpr):
        i = tl.program_id(0) * block + tl.arange(0, block)
        tl.store(out + i, -tl.load(x + i, mask=i < n, other=0), mask=i < n)

    signature = {"out": "*fp32", "x": "*fp32", "n": "i32", "block": "constexpr"}
    return neg, signature


def test_offline_triton_cubin_roundtrip(negated, tmp_path, monkeypatch):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    neg, signature = negated
    artifact = CachingAutotuner.compile(neg, signature, {"block": 256}, arch=80)
    artifact.prepare_for_pickle()
    loaded = pickle.loads(pickle.dumps(artifact))
    assert loaded == artifact
    assert loaded.cubin.startswith(b"\x7fELF")
    assert loaded._for_launch(signature, {"block": 256}, {}, 80)["cubin"] == artifact.cubin
    with pytest.raises(ValueError, match="specialization"):
        loaded._for_launch(signature, {"block": 256}, {}, 90)
    with pytest.raises(ValueError, match="specialization"):
        loaded._for_launch({**signature, "n": "i64"}, {"block": 256}, {}, 80)
    with pytest.raises(ValueError, match="recorded digest"):
        replace(loaded, cubin=loaded.cubin + b"tamper")


@pytest.mark.skipif(not jt.has_cuda, reason="requires real CUDA")
def test_persisted_triton_cuda_launch_uses_restored_binary(negated, tmp_path, monkeypatch):
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from jittor.compat.triton import backend

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    neg, signature = negated
    with jt.flag_scope(use_cuda=1):
        arch = backend._Driver.get(0).arch
        artifact = CachingAutotuner.compile(neg, signature, {"block": 256}, arch=arch)
        loaded = pickle.loads(pickle.dumps(artifact))

        def forbid_compiler(*args, **kwargs):
            pytest.fail("restored Triton executable must not call the compiler")

        monkeypatch.setattr(backend, "_compile_target", forbid_compiler)
        inputs = torch.arange(-149, 150, dtype=torch.float32, device="cuda")
        output = torch.empty_like(inputs)
        start = jt.core.backend_fallback_count()
        loaded.run(neg, output, inputs, 299, 256, grid=(2,))
        torch.cuda.synchronize()
        torch.testing.assert_close(output, -inputs, rtol=0, atol=0)
        assert jt.core.backend_fallback_count() == start


def test_generated_fx_cuda_binary_reloads_without_compiling(tmp_path, monkeypatch):
    import json

    from jittor.compat.torch import cuda_fx_artifact
    from jittor.compat.triton import backend

    if backend.real_triton() is None:
        pytest.skip("requires the native Triton compiler")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    program = [2, [[2, "+", [0, 1]], [3, "*", [1, 2]],
                   [4, "/", [3, 0]], [5, "-", [4]]], 5, True]
    record = cuda_fx_artifact.compile_kernel(tmp_path, program, 80)
    record = json.loads(json.dumps(record))
    assert dict(record["options"])["enable_fp_fusion"] is False
    ptx_file, = (tmp_path / "triton").glob("*/checked_fx.ptx")
    ptx = ptx_file.read_text()
    assert ".ftz.f32" not in ptx and "fma." not in ptx
    assert "div.rn.f32" in ptx
    cubin = tmp_path / "kernel.cubin"
    binary = cubin.read_bytes()
    assert binary[:4] == b"\x7fELF" and int.from_bytes(binary[18:20], "little") == 190

    def forbidden(*args, **kwargs):
        pytest.fail("The persisted CUDA artifact must not restart Triton compilation")

    monkeypatch.setattr(backend, "_compile_target", forbidden)
    assert callable(cuda_fx_artifact.load_kernel(tmp_path, program, 80, record))
    with pytest.raises(ValueError, match="recorded program"):
        cuda_fx_artifact.load_kernel(tmp_path, program, 90, record)
    cubin.write_bytes(binary + b"broken")
    with pytest.raises(ValueError, match="recorded digest"):
        cuda_fx_artifact.load_kernel(tmp_path, program, 80, record)


def test_cuda_checked_fx_product_compiles_and_reloads_native_artifact(tmp_path, monkeypatch):
    import operator

    import numpy as np
    from torch._inductor.codecache import FxGraphCache, compiled_fx_graph_hash
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.output_code import CompiledFxGraphConstantsWithGm

    from jittor.compat.triton import backend

    if not torch.cuda.is_available() or backend.real_triton() is None:
        pytest.skip("requires CUDA and the native Triton compiler")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "fx"))
    graph = torch.fx.Graph()
    left, right = graph.placeholder("left"), graph.placeholder("right")
    total = graph.call_function(operator.add, (left, right))
    graph.output(graph.call_function(operator.neg, (total,)))
    module = torch.fx.GraphModule({}, graph)
    a = np.arange(299, dtype=np.float32)
    b = np.full(299, -3.0, dtype=np.float32)
    a[:3] = np.array([0.0, -0.0, 1e-45], dtype=np.float32)
    b[:3] = np.array([0.0, -0.0, 0.0], dtype=np.float32)
    inputs = [torch.tensor(value, device="cuda") for value in (a, b)]
    key, _ = compiled_fx_graph_hash(module, inputs)
    def pointwise(left, right):
        return -(left + right)

    compiled = torch.compile(pointwise, backend=compile_fx, fullgraph=True)
    assert compiled(*inputs).device.type == "cuda"
    wrapper_cache = tmp_path / "fx"
    assert any(wrapper_cache.glob("*/kernel.cubin"))
    direct = compile_fx(module, inputs)
    assert (wrapper_cache / key / "kernel.cubin").is_file()
    expected = np.negative(a + b).view(np.uint32)
    np.testing.assert_array_equal(compiled(*inputs).cpu().numpy().view(np.uint32), expected)
    np.testing.assert_array_equal(direct(*inputs).cpu().numpy().view(np.uint32), expected)

    def forbidden(*args, **kwargs):
        pytest.fail("The CUDA FX cache hit must not recompile its device code")

    monkeypatch.setattr(backend, "_compile_target", forbidden)
    loaded, result = FxGraphCache._lookup_graph(
        key, inputs, True, None, CompiledFxGraphConstantsWithGm(module))
    assert result["cache_state"] == "hit"
    np.testing.assert_array_equal(loaded.unboxed(*inputs).cpu().numpy().view(np.uint32), expected)
    assert jt.core.backend_fallback_count() == 0


def test_cuda_graph_pool_handle_owns_a_real_device_allocator():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="active CUDA device"):
            torch.cuda.graph_pool_handle()
        return
    from jittor._runtime.step_capture import _pool_scope

    with jt.flag_scope(use_cuda=1):
        first = torch.cuda.graph_pool_handle()
        second = torch.cuda.graph_pool_handle()
        assert first.handle != second.handle
        assert jt.core._graph_pool_stats(first.handle)[2:] == [0, 1]
        with _pool_scope(first, allocate=True):
            value = torch.empty(16, device="cuda")
            assert value.data_ptr()
        assert jt.core._graph_pool_stats(first.handle)[0] >= 16 * value.element_size()
        assert jt.core._graph_pool_stats(second.handle)[0] == 0


@pytest.mark.parametrize("use_side_stream", [False, True])
def test_cuda_graph_captures_and_replays_into_a_live_buffer(use_side_stream):
    graph = torch.cuda.CUDAGraph()
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="active CUDA device"):
            with torch.cuda.graph(graph):
                pass
        return

    with jt.flag_scope(use_cuda=1):
        left = torch.tensor([2.0, -5.0], device="cuda")
        right = torch.tensor([1.0, 2.0], device="cuda")
        output = torch.empty_like(left)
        torch.add(left, right, out=output)
        torch.cuda.synchronize()
        expected_ptr = left.data_ptr()
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream() if use_side_stream else torch.cuda.current_stream()
        assert jt.core._graph_pool_stats(pool.handle)[1] == 0
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            output = torch.add(left, right)
        assert graph.pool() is pool
        assert jt.core._graph_pool_stats(pool.handle)[1] > 0
        graph.replay()
        assert output.tolist() == [3.0, -3.0]
        left.fill_(2.0)
        assert left.data_ptr() == expected_ptr
        graph.replay()
        assert output.tolist() == [3.0, 4.0]
        graph.reset()
        with pytest.raises(RuntimeError, match="captured before replay"):
            graph.replay()
        assert jt.core.backend_fallback_count() == 0


def test_graph_output_alias_does_not_hold_pool_storage_live():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="live graph pool"):
            jt.graph_output_alias(torch.tensor([1.0]))
        return

    with jt.flag_scope(use_cuda=1):
        left = torch.tensor([2.0], device="cuda")
        right = torch.tensor([1.0], device="cuda")
        torch.add(left, right).tolist()
        pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=torch.cuda.current_stream()):
            original = torch.add(left, right)
            output = jt.graph_output_alias(original)
            assert jt.core._graph_pool_stats(pool.handle)[0] > 0
            del original
        allocated, reserved, graphs, _ = jt.core._graph_pool_stats(pool.handle)
        assert allocated == 0 and reserved > 0 and graphs == 1
        graph.replay()
        assert jt.graph_output_alias(output).tolist() == [3.0]
        graph.reset()
