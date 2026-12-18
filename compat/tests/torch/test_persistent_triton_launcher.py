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
