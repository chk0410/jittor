"""Runtime-backed compiler identity for the shim's cache-factor consumers."""

import hashlib
import json

import jittor as jt
import pytest
import torch
from torch._inductor.codecache import CacheBase, torch_key


def _assert_recorded_hash(system):
    payload = {name: value for name, value in system.items() if name != "hash"}
    value = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert system["hash"] == hashlib.sha256(value).hexdigest()


def test_checked_compiler_key_is_stable_binary_content_identity():
    first = torch_key()
    assert isinstance(first, bytes) and len(first) == 32
    assert first == torch_key()


def test_cpu_compiler_system_uses_the_active_toolchain_and_native_architecture():
    compiler = jt.compiler
    config = compiler.build_config
    if config.backend != "cpu":
        pytest.skip("This check requires a CPU build")

    system = CacheBase.get_system()
    assert system["device"]["type"] == "cpu"
    assert system["device"]["target_arch"] == compiler.jit_utils.target_arch_key(config.cc_path)
    assert system["version"]["cc"] == compiler.jit_utils.get_version(config.cc_path)
    assert system["version"]["jittor"] == jt.__version__
    _assert_recorded_hash(system)


def test_cuda_compiler_system_identifies_the_current_native_device():
    if jt.compiler.build_config.backend != "cuda" or not torch.cuda.is_available():
        pytest.skip("This check requires an available CUDA target")

    current = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(current)
    system = CacheBase.get_system()
    assert system["device"]["type"] == "cuda"
    assert system["device"]["name"] == props.name
    assert system["device"]["capability"] == [props.major, props.minor]
    assert system["device"]["multiprocessor_count"] == props.multi_processor_count
    assert system["device"]["driver_version"] > 0
    _assert_recorded_hash(system)
