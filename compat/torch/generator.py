"""Torch generator handles over the native CPU and CUDA stream owners."""

import builtins as _builtins
import struct

import jittor as jt
import numpy as np

from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from .types import device as _device


class Generator:
    """Torch API over the existing native CPU engine or CUDA Philox stream.

    Standalone generators keep native state snapshots. Default CUDA handles
    expose the device seed and cursor for external kernels. The CUDA facade's
    checkpoint API owns a separate, versioned state format.
    """

    def __init__(self, device=None):
        selected = _device(device or "cpu")
        if selected.type not in ("cpu", "cuda"):
            raise NotImplementedError("Generator supports native CPU and CUDA streams only")
        if selected.type == "cpu":
            self.device = _device("cpu")
            native_device = "cpu"
        else:
            index = selected.index
            if index is None:
                index = _builtins.max(int(jt.current_device()), 0)
            if not jt.has_cuda or not 0 <= index < int(jt.get_device_count()):
                raise RuntimeError("Generator requires an available CUDA device")
            self.device = selected
            native_device = "cuda:%d" % index
        self._native = jt.Generator(native_device)
        self.manual_seed(67280421310721)

    @classmethod
    def _from_global_cpu(cls):
        # A view on the runtime owner, not a newly seeded private engine.
        result = cls.__new__(cls)
        result.device = _device("cpu")
        result._native = None
        return result

    @classmethod
    def _from_global_cuda(cls, index):
        # This handle shares the actual default device stream. A privately
        # constructed Generator would own a different native RNG cursor.
        result = cls.__new__(cls)
        result.device = _device("cuda", index)
        result._native = None
        return result

    def _cuda_default_backend(self):
        from .installers.cuda.api import _api_cuda__is_in_bad_fork, _curand
        if _api_cuda__is_in_bad_fork():
            raise RuntimeError("Cannot use a CUDA Generator in a forked subprocess; use spawn")
        jt.graph_replay_barrier("CUDA Generator state is accessed on the host")
        jt.sync_all(True)
        return _curand()

    def manual_seed(self, seed):
        from .installers.core import _normalize_seed
        seed = _normalize_seed(seed, integer=True)
        if self._native is None:
            if self.device.type == "cuda":
                self._cuda_default_backend().curand_restore_state(self.device.index, seed, 0)
            else:
                from .installers.core import _manual_seed_cpu
                _manual_seed_cpu(seed)
            return self
        # The native handle stores an int64 bit pattern; CUDA consumes uint64.
        signed = seed if seed < (1 << 63) else seed - (1 << 64)
        jt.sync_all(True)
        self._native.manual_seed(signed)
        return self

    def get_state(self):
        from .context import get_install_context
        if self._native is None:
            if self.device.type == "cpu":
                from .installers.core import _get_rng_state
                return _get_rng_state()
            # The CUDA facade's default Generator exposes the seed and cursor
            # consumed by external kernels. torch.cuda.get_rng_state keeps its
            # separately tagged native checkpoint format.
            backend = self._cuda_default_backend()
            index = self.device.index
            payload = struct.pack("<Qq", backend.curand_generator_seed(index),
                                  backend.curand_generator_offset(index))
        else:
            # Draws advance on execution; include every lazily issued draw.
            jt.sync_all(True)
            payload = (self._native._get_cpu_rng_state() if self.device.type == "cpu"
                       else self._native.get_state()).encode("ascii")
        owner = get_install_context(jt).target_namespace
        return owner.tensor(np.frombuffer(payload, dtype=np.uint8).copy(),
                            dtype=owner.uint8, device="cpu")

    def set_state(self, state):
        if self._native is None and self.device.type == "cpu":
            from .installers.core import _set_rng_state
            _set_rng_state(state)
            return self
        if not isinstance(state, jt.Var) or _jittor_dtype_name(state.dtype) != "uint8":
            raise TypeError("Generator state must be a CPU ByteTensor")
        if len(state.shape) != 1 or state.device.type != "cpu":
            raise TypeError("Generator state must be a one-dimensional CPU ByteTensor")
        raw = state.numpy().tobytes()
        if self._native is None:
            if len(raw) != struct.calcsize("<Qq"):
                raise ValueError("CUDA default Generator state must hold a seed and offset")
            seed, offset = struct.unpack("<Qq", raw)
            if offset < 0:
                raise ValueError("CUDA RNG offset must be nonnegative")
            self._cuda_default_backend().curand_restore_state(self.device.index, seed, offset)
            return self
        try:
            payload = raw.decode("ascii")
        except UnicodeDecodeError as error:
            raise ValueError("Generator state is not a native stream snapshot") from error
        jt.sync_all(True)
        self._native.set_state(payload)
        return self

    def seed(self):
        if self._native is None:
            import secrets
            value = secrets.randbits(64)
            self.manual_seed(value)
            return value
        jt.sync_all(True)
        return int(self._native.seed()) & ((1 << 64) - 1)

    def initial_seed(self):
        if self._native is None:
            if self.device.type == "cuda":
                return int(self._cuda_default_backend().curand_generator_seed(self.device.index))
            return int(jt.core.rng_initial_seed("cpu"))
        return int(self._native.initial_seed()) & ((1 << 64) - 1)

    def __getstate__(self):
        return self.get_state()

    def __setstate__(self, state):
        self.set_state(state)

    def __reduce__(self):
        return type(self), (str(self.device),), self.get_state()

