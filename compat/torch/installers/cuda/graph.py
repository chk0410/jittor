"""Capture and replay CUDA work with the native device graph and pool."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident
import weakref

import jittor as jt

from jittor._runtime.step_capture import _GraphPool, _pool_scope


_active_graph = ContextVar("torch_cuda_graph", default=None)


def _require_cuda_graph():
    from . import api

    if (jt.compiler.build_config.backend != "cuda"
            or not api.is_available() or not jt.core.graph_capture_supported()):
        raise RuntimeError("CUDA graphs require an active CUDA device")


def graph_pool_handle():
    """Allocate and own a native CUDA graph allocator pool."""
    _require_cuda_graph()
    return _GraphPool()


def _release_graph(handle, device):
    from .api import _CudaDeviceContext

    with _CudaDeviceContext(device):
        jt.core.graph_release(handle)


class CUDAGraph:
    """An owned, replayable recording of CUDA work on the compute stream."""

    def __init__(self):
        self._handle = 0
        self._device = None
        self._scope = None
        self._pool = None
        self._owner = None
        self._token = None
        self._inputs = []
        self._release = None

    def capture_begin(self, pool=None, capture_error_mode="global"):
        from . import api

        _require_cuda_graph()
        if self._handle or self._scope is not None:
            raise RuntimeError("Reset the CUDA graph before recording it again")
        if jt.core.graph_capture_active():
            raise RuntimeError("CUDA graph captures cannot be nested")
        if capture_error_mode not in ("global", "thread_local", "relaxed"):
            raise ValueError(f"Invalid CUDA capture mode {capture_error_mode!r}")
        if pool is not None and not isinstance(pool, _GraphPool):
            raise TypeError("CUDA graph capture expects a native graph pool")
        device = api.current_device()
        pool = graph_pool_handle() if pool is None else pool
        scope = _pool_scope(pool, allocate=True)
        scope.__enter__()
        try:
            if not jt.core._graph_capture_begin_mode(capture_error_mode):
                raise RuntimeError("CUDA refused to start graph capture")
        except BaseException:
            scope.__exit__(None, None, None)
            raise
        self._device, self._pool, self._scope = device, pool, scope
        self._owner = get_ident()
        self._token = _active_graph.set(self)

    def capture_end(self):
        self._end_capture(discard=False)

    def _end_capture(self, discard):
        from .api import current_device

        if self._scope is None or get_ident() != self._owner or current_device() != self._device:
            raise RuntimeError("Finish a CUDA graph capture on its recording device and thread")

        scope, self._scope = self._scope, None
        _active_graph.reset(self._token)
        self._token = None
        handle = 0
        try:
            try:
                if not discard:
                    jt.sync_all(False)
            finally:
                handle = jt.core.graph_capture_end()
        except BaseException:
            if handle:
                _release_graph(handle, self._device)
            self._inputs.clear()
            raise
        finally:
            scope.__exit__(None, None, None)
            self._owner = None

        if discard:
            if handle:
                _release_graph(handle, self._device)
            self._inputs.clear()
            return
        if not handle:
            self._inputs.clear()
            reason = jt.core.graph_capture_refusal()
            raise RuntimeError(reason or "CUDA graph captured no device work")
        try:
            if self._inputs:
                jt.core.graph_bind_leaves(handle, self._inputs)
        except BaseException:
            _release_graph(handle, self._device)
            self._inputs.clear()
            raise
        self._handle = handle
        self._release = weakref.finalize(self, _release_graph, handle, self._device)

    def replay(self):
        from .api import _CudaDeviceContext

        if not self._handle:
            raise RuntimeError("CUDA graph must be captured before replay")
        with _CudaDeviceContext(self._device):
            if jt.core.graph_leaves_moved(self._handle):
                raise RuntimeError("A recorded CUDA graph input moved before replay")
            jt.core.graph_launch(self._handle)

    def reset(self):
        if self._scope is not None:
            raise RuntimeError("Finish the CUDA graph capture before resetting it")
        if self._release is not None:
            self._release()
            self._release = None
            self._handle = 0
        self._inputs.clear()
        self._pool = None

    def pool(self):
        if not self._handle:
            raise RuntimeError("CUDA graph must be captured before sharing its pool")
        return self._pool


@contextmanager
def graph(cuda_graph, pool=None, stream=None, capture_error_mode="global"):
    """Record CUDA operations, then publish the executable device graph."""
    from .api import _Stream, _StreamContext

    if not isinstance(cuda_graph, CUDAGraph):
        raise TypeError("graph expects a torch.cuda.CUDAGraph")
    if stream is None:
        _require_cuda_graph()
        stream = _Stream()
    elif not isinstance(stream, _Stream):
        raise TypeError("graph expects a torch.cuda.Stream")
    with _StreamContext(stream):
        cuda_graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
        try:
            yield
        except BaseException:
            cuda_graph._end_capture(discard=True)
            raise
        else:
            cuda_graph.capture_end()


def _record_external_graph_inputs(inputs):
    recording = _active_graph.get()
    if recording is not None:
        recording._inputs.extend(inputs)
