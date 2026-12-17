"""Storage-free metadata for moving materialized tensor and module state to meta.

The wrapper's native handle has zero elements. It carries shape and layout
separately and never retains the original Var, gradient, or storage.
"""

import jittor as jt

from .context import get_install_context
from .wrapper_subclass import (
    _compute_contiguous_strides, _w_requires_grad_set, tensor_make_wrapper_subclass,
)


class _MetadataStorage:
    def __init__(self, nbytes, device):
        self._nbytes = nbytes
        self.device = device

    def nbytes(self):
        return self._nbytes

    size = nbytes

    def data_ptr(self):
        return 0


_METADATA_API = frozenset({
    "bfloat16", "clone", "cpu", "cuda", "data", "data_ptr", "detach", "device",
    "dim", "double", "dtype", "element_size", "float", "grad", "grad_fn", "half",
    "is_buffer", "is_complex", "is_contiguous", "is_cpu", "is_cuda",
    "is_floating_point", "is_leaf", "is_meta", "is_mps", "is_pinned", "is_signed",
    "is_xpu", "item", "layout", "ndim", "neg", "negative", "numel", "numpy", "persistent",
    "requires_grad", "requires_grad_", "shape", "size", "storage_offset",
    "stride", "to", "tolist", "untyped_storage",
})


class _MetadataOnly:
    _metadata_api = _METADATA_API

    def __getattribute__(self, name):
        # Plain Var methods can access the zero-element holder directly and
        # even rebind it to real storage. Expose only metadata and checked
        # operations on this wrapper.
        if not name.startswith("_") and name not in type(self)._metadata_api:
            if name not in object.__getattribute__(self, "__dict__"):
                raise NotImplementedError("No meta implementation for Tensor.%s" % name)
        return super().__getattribute__(name)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        owner = get_install_context(jt).target_namespace
        if func is owner.ops.aten.neg.default and len(args) == 1 and not kwargs:
            return args[0].neg()
        raise NotImplementedError("No meta implementation for %s" % func)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        owner = get_install_context(jt).target_namespace
        if func in (owner.neg, owner.negative) and len(args) == 1 and not kwargs:
            return args[0].neg()
        raise NotImplementedError("No meta implementation for %s" % func)

    def neg(self):
        owner = get_install_context(jt).target_namespace
        if self.dtype is not owner.float32 or self.requires_grad:
            raise NotImplementedError("Meta negation requires a float32 tensor without gradients")
        shape = tuple(self.shape)
        stride = self.stride()
        contiguous = _compute_contiguous_strides(shape)
        if not self.numel():
            return _new_metadata(self, self.dtype, False, contiguous, 0)
        # Singleton axes in higher ranks can be contiguous in more than one
        # memory format. TensorIterator resolves those cases with tie rules.
        has_singleton = 1 in shape
        row_major = all(size == 1 or actual == expected
                        for size, actual, expected in zip(shape, stride, contiguous))
        if row_major and (len(shape) < 4 or not has_singleton):
            return _new_metadata(self, self.dtype, False, contiguous, 0)
        if has_singleton:
            raise NotImplementedError("Meta negation requires unambiguous physical axis order")
        extent = 1
        for axis in sorted(range(len(shape)), key=stride.__getitem__):
            if stride[axis] != extent:
                raise NotImplementedError("Meta negation requires a dense physical layout")
            extent *= shape[axis]
        return _new_metadata(self, self.dtype, False, stride, 0)

    negative = __neg__ = neg

    def _jt_op_dispatch(self, op, *args, **kwargs):
        raise NotImplementedError("No meta implementation for %s" % op)

    def to(self, *args, **kwargs):
        unknown = kwargs.keys() - {"device", "dtype", "non_blocking", "copy", "memory_format"}
        if unknown:
            raise TypeError("to() got an unexpected keyword argument %r" % min(unknown))
        owner = get_install_context(jt).target_namespace
        device, dtype, _, memory_format = owner._C._nn._parse_to(*args, **kwargs)
        if device is not None and device.type != "meta":
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")
        if memory_format not in (None, owner.preserve_format):
            raise NotImplementedError("Metadata-only Tensor.to requires preserve_format")
        return to_metadata(self, dtype, copy=bool(kwargs.get("copy", False)))

    def detach(self):
        return _new_metadata(self, self.dtype, False, self.stride(), self.storage_offset())

    def clone(self, *, memory_format=None):
        return self.to(copy=True, memory_format=memory_format)

    def is_pinned(self, device=None):
        return False

    def requires_grad_(self, requires_grad=True):
        self.requires_grad = requires_grad
        return self

    @property
    def requires_grad(self):
        return self._torch_wrapper_meta.requires_grad

    @requires_grad.setter
    def requires_grad(self, value):
        if value and not (self.dtype.is_floating_point or self.dtype.is_complex):
            raise RuntimeError("only Tensors of floating point and complex dtype can require gradients")
        _w_requires_grad_set(self, value)

    def data_ptr(self):
        return 0

    def untyped_storage(self):
        extent = self.storage_offset()
        if self.numel():
            extent += 1 + sum((n - 1) * s for n, s in zip(self.shape, self.stride()))
        return _MetadataStorage(extent * self.element_size(), self.device)

    def numpy(self, *args, **kwargs):
        raise TypeError("Cannot convert a meta tensor to numpy; no data")

    __array__ = numpy

    def item(self):
        raise RuntimeError("Tensor.item() cannot be called on meta tensors")

    def tolist(self):
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")

    @property
    def data(self):
        return self.detach()

    def __repr__(self):
        return "tensor(..., device='meta', size=%s, dtype=%s)" % (tuple(self.shape), self.dtype)


def is_metadata_only(value):
    return isinstance(value, _MetadataOnly)


def _new_metadata(value, dtype, requires_grad, stride, offset):
    context = get_install_context(jt)
    owner = context.target_namespace
    cls = context.state.get("metadata_only_tensor_type")
    if cls is None:
        cls = type("_MetaTensor", (_MetadataOnly, owner.Tensor), {})
        context.state["metadata_only_tensor_type"] = cls
    return tensor_make_wrapper_subclass(
        cls, tuple(value.shape), strides=stride, storage_offset=offset,
        dtype=dtype, device="meta", requires_grad=requires_grad,
    )


def to_metadata(value, dtype=None, *, copy=False):
    dtype = value.dtype if dtype is None else dtype
    if is_metadata_only(value) and not copy and dtype == value.dtype:
        return value
    owner = get_install_context(jt).target_namespace
    if value.layout != owner.strided:
        raise NotImplementedError("Moving to meta requires a strided tensor")
    requires_grad = bool(value.requires_grad) and (dtype.is_floating_point or dtype.is_complex)
    stride = value.stride()
    if value.numel():
        shape = tuple(value.shape)
        extent = 1
        for axis in sorted(range(len(shape)), key=stride.__getitem__):
            if shape[axis] > 1 and stride[axis] != extent:
                raise NotImplementedError("Moving to meta requires a dense physical layout")
            extent *= shape[axis]
    return _new_metadata(value, dtype, requires_grad, stride, 0)


def materialize_empty(value, device):
    owner = get_install_context(jt).target_namespace
    shape = tuple(value.shape)
    stride = value.stride()
    order = sorted(range(len(shape)), key=lambda axis: (-stride[axis], axis))
    if stride == _compute_contiguous_strides(shape):
        return owner.empty(shape, device=device, dtype=value.dtype, requires_grad=value.requires_grad)
    inverse = tuple(order.index(axis) for axis in range(len(shape)))
    physical = owner.empty(tuple(shape[axis] for axis in order), device=device, dtype=value.dtype)
    result = physical.permute(*inverse)
    if result.stride() != stride:
        raise NotImplementedError("Cannot materialize the requested meta strides")
    return result.requires_grad_(value.requires_grad)
