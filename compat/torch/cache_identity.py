"""Identity of the runtime that would consume a checked compiler artifact."""

import hashlib
import json
import platform
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path


def _canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _cuda_device_identity(ordinal):
    from .installers.cuda.api import _cuda_driver

    driver, ctypes = _cuda_driver()
    if driver is None:
        raise RuntimeError("Cannot identify CUDA compiler target without its driver")
    device = ctypes.c_int()
    capability_major = ctypes.c_int()
    capability_minor = ctypes.c_int()
    driver_version = ctypes.c_int()
    sm_count = ctypes.c_int()
    name = ctypes.create_string_buffer(256)

    def require_success(function, *args):
        status = function(*args)
        if status:
            raise RuntimeError(f"CUDA compiler target query {function.__name__} failed with status {status}")

    require_success(driver.cuDeviceGet, ctypes.byref(device), ordinal)
    require_success(driver.cuDeviceGetName, name, len(name), device)
    require_success(driver.cuDeviceComputeCapability, ctypes.byref(capability_major),
                    ctypes.byref(capability_minor), device)
    multiprocessor_count_attribute = 16  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    require_success(driver.cuDeviceGetAttribute, ctypes.byref(sm_count),
                    multiprocessor_count_attribute, device)
    require_success(driver.cuDriverGetVersion, ctypes.byref(driver_version))
    if not (name.value and capability_major.value and sm_count.value and driver_version.value):
        raise RuntimeError("CUDA compiler target query returned an incomplete device identity")
    return {
        "type": "cuda",
        "name": name.value.decode("utf-8"),
        "capability": [capability_major.value, capability_minor.value],
        "multiprocessor_count": sm_count.value,
        "driver_version": driver_version.value,
    }


class CacheBase:
    @staticmethod
    def get_system():
        """Identify the compiler and the active hardware without using placeholder device properties."""
        import jittor as jt

        compiler = jt.compiler
        config = compiler.build_config
        version = {
            "jittor": jt.__version__,
            "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
            "cc_type": config.cc_type,
            "cc": compiler.jit_utils.get_version(config.cc_path),
            "libc": list(platform.libc_ver()),
            "os": platform.system(),
        }
        if config.backend == "cuda":
            from .installers.cuda.api import current_device

            device = _cuda_device_identity(current_device())
            version["nvcc"] = compiler.jit_utils.get_version(config.nvcc_path)
        elif config.backend == "cpu":
            device = {"type": "cpu", "machine": platform.machine(),
                      "target_arch": compiler.jit_utils.target_arch_key(config.cc_path)}
        else:
            raise NotImplementedError(f"Compiler cache identity is unsupported for {config.backend}")
        data = {"device": device, "version": version}
        return {**data, "hash": hashlib.sha256(_canonical_bytes(data)).hexdigest()}


@lru_cache(maxsize=1)
def torch_key():
    """Return a 32-byte content key for Jittor's currently installed checked compiler."""
    import jittor as jt

    from . import strict_fullgraph

    compat = Path(strict_fullgraph.__file__).parent
    runtime = Path(jt.__file__).parent
    sources = {
        "cache_identity": Path(__file__),
        "compiler": compat / "installers/compiler.py",
        "legacy_fx_compiler": compat / "legacy_fx_compiler.py",
        "aot_artifact": compat / "aot_artifact.py",
        "cuda_fx_artifact": compat / "cuda_fx_artifact.py",
        "persistent_launcher": compat.parent / "triton/persistent_launcher.py",
        "frontend": compat / "strict_fullgraph.py",
        "guards": compat / "compiler_guards.py",
        "metadata": compat / "compiler_metadata.py",
        "fx_pickler": compat / "fx/graph_pickling.py",
        "fx_interpreter": compat / "fx/interpreter.py",
        "fx_graph": compat / "fx/graph.py",
        "inductor_patterns": compat / "inductor_patterns.py",
        "replay": runtime / "_runtime/graph_replay.py",
        "core": Path(jt.core.__file__),
    }
    data = {"version": jt.__version__,
            "runtime_objects": {name: _file_sha256(path) for name, path in sources.items()}}
    return hashlib.sha256(_canonical_bytes(data)).digest()
