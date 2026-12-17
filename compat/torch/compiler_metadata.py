"""Storage-free example values for the checked static callable compiler."""

import math
from threading import RLock
from weakref import ref

import jittor as jt

from .context import get_install_context
from .fx import Interpreter
from .installers.utilities import FakeTensor, FakeTensorMode, UnsupportedFakeTensorException
from .meta_conversion import _MetadataOnly, _MetadataStorage
from .wrapper_subclass import _compute_contiguous_strides, tensor_make_wrapper_subclass


class _FakeStorage(_MetadataStorage):
    def data_ptr(self):
        raise RuntimeError("Cannot access the data pointer of a FakeTensor")


class _CompilerFakeTensor(_MetadataOnly):
    _metadata_api = _MetadataOnly._metadata_api | {"fake_device", "fake_mode", "is_inference"}

    @property
    def device(self):
        return self._fake_device

    @property
    def is_cpu(self):
        return self.device.type == "cpu"

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def is_meta(self):
        return False

    @property
    def fake_device(self):
        return self._fake_device

    @property
    def fake_mode(self):
        return self._fake_mode

    def is_inference(self):
        return self._fake_inference

    def data_ptr(self):
        return self._fake_storage.data_ptr()

    def untyped_storage(self):
        return self._fake_storage

    def to(self, *args, **kwargs):
        raise UnsupportedFakeTensorException("Static FakeTensor device and dtype conversion is unsupported")

    def detach(self):
        return self.fake_mode._make(self, inference=self.is_inference(), storage=self._fake_storage)

    @_MetadataOnly.requires_grad.setter
    def requires_grad(self, value):
        if value:
            raise UnsupportedFakeTensorException("Static FX metadata requires inference tensors")

    def clone(self, *, memory_format=None):
        owner = get_install_context(jt).target_namespace
        if memory_format not in (None, owner.preserve_format, owner.contiguous_format):
            raise UnsupportedFakeTensorException("Static FakeTensor clone requires a contiguous layout")
        return self.fake_mode._result(self)

    def neg(self):
        return self.fake_mode._result(self)

    negative = __neg__ = neg

    def _binary(self, other):
        if isinstance(other, _CompilerFakeTensor):
            if (self.fake_mode is not other.fake_mode or self.device != other.device
                    or self.shape != other.shape or self.dtype is not other.dtype):
                raise UnsupportedFakeTensorException(
                    "Static FakeTensor arithmetic requires matching mode, device, shape and dtype")
        elif (type(other) not in (int, float) or abs(other) > 2**31 - 1
              or not math.isfinite(other)):
            raise UnsupportedFakeTensorException("Static FakeTensor arithmetic requires a bounded real scalar")
        return self.fake_mode._result(self)

    __add__ = __radd__ = __sub__ = __rsub__ = _binary
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _binary

    def __repr__(self):
        return (f"FakeTensor(device={self.device}, size={tuple(self.shape)}, "
                f"dtype={self.dtype})")

    __str__ = __repr__


class _CompilerFakeTensorMode(FakeTensorMode):
    """Own metadata for one static graph without installing a dispatch mode."""

    def __init__(self, inference):
        self._inference = inference
        self._inputs = {}
        self._input_lock = RLock()

    def __enter__(self):
        raise UnsupportedFakeTensorException("Static FX metadata does not install a dispatch mode")

    @staticmethod
    def supports(value):
        owner = get_install_context(jt).target_namespace
        if (type(value) is not owner.Tensor or value.device.type not in ("cpu", "cuda")
                or value.layout != owner.strided or value.dtype is not owner.float32
                or value.requires_grad or value.ndim == 0 or not value.numel()
                or value.storage_offset() != 0 or value._storage_view_base_object() is not None):
            return False
        shape = tuple(value.shape)
        return ((len(shape) < 4 or 1 not in shape)
                and value.stride() == _compute_contiguous_strides(shape))

    def from_tensor(self, tensor, static_shapes=None, shape_env=None):
        if self.is_our_fake(tensor):
            return tensor
        if static_shapes is False or shape_env is not None or not self.supports(tensor):
            raise UnsupportedFakeTensorException("Static FX metadata requires a checked float32 layout")
        identity = id(tensor)
        mode = ref(self)

        def discard(reference):
            owner = mode()
            if owner is not None:
                with owner._input_lock:
                    current = owner._inputs.get(identity)
                    if current is not None and any(item is reference for item in current):
                        owner._inputs.pop(identity)

        with self._input_lock:
            entry = self._inputs.get(identity)
            if entry is not None and entry[0]() is tensor and (cached := entry[1]()) is not None:
                return cached
            result = self._make(tensor, inference=tensor.is_inference())
            self._inputs[identity] = (ref(tensor, discard), ref(result, discard))
            return result

    def _make(self, value, *, inference, storage=None):
        context = get_install_context(jt)
        owner = context.target_namespace
        if (cls := context.state.get("compiler_fake_tensor_type")) is None:
            cls = type("_StaticFakeTensor", (_CompilerFakeTensor, FakeTensor, owner.Tensor), {})
            context.state["compiler_fake_tensor_type"] = cls
        shape = tuple(value.shape)
        fake = tensor_make_wrapper_subclass(
            cls, shape, dtype=value.dtype, device="meta", requires_grad=False,
        )
        fake._fake_device = value.device
        fake._fake_mode = self
        fake._fake_inference = inference
        fake._fake_storage = (storage if storage is not None else
                              _FakeStorage(math.prod(shape) * value.element_size(), owner.device("meta")))
        return fake

    def _result(self, example):
        return self._make(example, inference=self._inference)


class _ExampleValueInterpreter(Interpreter):
    def run_node(self, node):
        result = super().run_node(node)
        if node.op != "output":
            node.meta["example_value"] = result
        return result


def populate_example_values(graph_module, samples):
    """Propagate independently of real runtime values and their allocations."""
    if not all(_CompilerFakeTensorMode.supports(value) for value in samples):
        return
    owner = get_install_context(jt).target_namespace
    mode = _CompilerFakeTensorMode(owner.is_inference_mode_enabled())
    _ExampleValueInterpreter(graph_module).run(*(mode.from_tensor(sample) for sample in samples))
