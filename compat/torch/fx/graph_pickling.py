"""Serialization of checked FX graphs and their static metadata."""

import io
import math
import operator
import pickle
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass
from types import BuiltinFunctionType, SimpleNamespace
from typing import Callable, Optional

import jittor as jt

from ..library import OpOverload, OpOverloadPacket
from . import CodeGen, Graph, GraphModule, _LazyGraphCodegen, _is_factory_graph_module
from . import _make_graph_module, _use_lazy_graph_module
from .node import Node, map_aggregate, map_arg


_OPERATORS = {name: getattr(operator, name) for name in (
    "add", "sub", "mul", "truediv", "neg", "getitem",
)}
_BUILTIN_TYPES = {kind.__name__: kind for kind in (
    bool, bytes, complex, dict, float, frozenset, int, list, range, set, slice, str, tuple, type(None),
)}
_LOAD_MODE = ContextVar("static_graph_pickler_mode", default=None)
_GENERATED_MODULE_STATE = {
    "_modules", "_parameters", "_buffers", "_class_name", "_compiled_forward",
    "_graph", "_lazy_python_code", "_fx_registered_children",
}
_GENERATED_GRAPH_STATE = {
    "_root", "_used_names", "_insert", "_len", "_owning_module",
    "_tracer_cls", "_tracer_extras", "_codegen",
}
_NODE_STATE = {
    "graph", "name", "op", "target", "meta", "users", "type", "_prev", "_next",
    "_erased", "_args", "_kwargs", "_input_nodes",
}


def _default_ops_filter(name):
    return name.startswith(("torch.ops.aten.", "torch.ops.fbgemm."))


def _default_metadata_filter(key):
    return key not in {"source_fn_stack", "nn_module_stack", "fwd_source_fn_stack"}


@dataclass
class Options:
    ops_filter: Optional[Callable[[str], bool]] = _default_ops_filter
    node_metadata_key_filter: Optional[Callable[[str], bool]] = _default_metadata_filter
    ignore_raw_node: bool = False


@dataclass(frozen=True)
class _NodeReference:
    index: int


def _load_module(name, lazy, graph_description, state, children):
    if (set(state) & _GENERATED_MODULE_STATE or set(state) & set(children)
            or any(type(key) is not str or not key.isidentifier()
                   or key.startswith("__") or key == "forward" for key in (*state, *children))):
        raise pickle.UnpicklingError("Invalid FX module state")
    tracer, tracer_extras, rows = graph_description
    graph = Graph(tracer_cls=tracer, tracer_extras=tracer_extras)
    nodes = []

    def resolve(value):
        return nodes[value.index] if isinstance(value, _NodeReference) else value

    for op, target, name_in_graph, type_expr, args, kwargs, meta in rows:
        node = graph.create_node(op, target, map_aggregate(args, resolve),
                                 map_aggregate(kwargs, resolve), name_in_graph, type_expr)
        if node.name != name_in_graph:
            raise pickle.UnpicklingError(f"Invalid FX node name {name_in_graph}")
        node.meta = meta
        nodes.append(node)
    graph.lint()
    with _use_lazy_graph_module(lazy):
        result = _make_graph_module({**state, **children}, graph, name)
    return result


def _load_operator(namespace, name, overload):
    import torch

    if not all(atom.isidentifier() for atom in (namespace, name, overload or "default")):
        raise pickle.UnpicklingError("Invalid FX operator identifier")
    packet = getattr(getattr(torch.ops, namespace), name)
    return packet if overload is None else getattr(packet, overload)


def _load_fake(shape, dtype_name, device, inference, storage):
    import torch
    from ..compiler_metadata import _CompilerFakeTensorMode, _FakeStorage

    mode = _LOAD_MODE.get()
    if not isinstance(mode, _CompilerFakeTensorMode):
        raise pickle.UnpicklingError("FX examples require a checked static FakeTensor mode")
    if (dtype_name != "float32" or type(storage) is not _FakeStorage or type(shape) is not tuple
            or any(type(dim) is not int or dim <= 0 for dim in shape)
            or math.prod(shape) * 4 != storage.nbytes() or type(inference) is not bool):
        raise pickle.UnpicklingError("Unsupported static FX example metadata")
    example = SimpleNamespace(shape=shape, dtype=torch.float32, device=torch.device(device))
    return mode._make(example, inference=inference, storage=storage)


def _load_storage(nbytes):
    import torch
    from ..compiler_metadata import _FakeStorage

    if type(nbytes) is not int or nbytes < 0:
        raise pickle.UnpicklingError("Invalid FX metadata storage size")
    return _FakeStorage(nbytes, torch.device("meta"))


def _load_none():
    return None


def _load_device(device):
    import torch

    return torch.device(device)


def _load_dtype(name):
    import torch

    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise pickle.UnpicklingError("Invalid FX metadata dtype")
    return dtype


def _load_size(shape):
    import torch

    return torch.Size(shape)


_LOCAL_GLOBALS = {value.__name__: value for value in (
    _NodeReference, _load_module, _load_operator, _load_fake, _load_storage,
    _load_none, _load_device, _load_dtype, _load_size,
)}


class _GraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == __name__ and name in _LOCAL_GLOBALS:
            return _LOCAL_GLOBALS[name]
        if module in ("_operator", "operator") and name in _OPERATORS:
            return _OPERATORS[name]
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "builtins" and name in _BUILTIN_TYPES:
            return _BUILTIN_TYPES[name]
        if module == "torch" and name == "Tensor":
            import torch

            return torch.Tensor
        raise pickle.UnpicklingError(f"Unsupported FX graph global {module}.{name}")


class GraphPickler(pickle.Pickler):
    """Pickle FX graph structure, allowed operator targets and static examples."""

    def __init__(self, stream, options=None):
        super().__init__(stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.options = Options() if options is None else options

    def _reduce_module(self, module):
        graph = module.graph
        if (not _is_factory_graph_module(module) or type(graph._codegen) is not CodeGen
                or module._has_hooks() or "forward" in vars(module)
                or tuple(module._parameters) or tuple(module._buffers)
                or set(vars(graph)) - _GENERATED_GRAPH_STATE):
            raise pickle.PicklingError("FX graph serialization requires a standard parameter-free GraphModule")
        graph.lint()
        addresses = {node: _NodeReference(index) for index, node in enumerate(graph.nodes)}
        metadata_filter = self.options.node_metadata_key_filter
        rows = []
        for node in graph.nodes:
            if set(vars(node)) - _NODE_STATE:
                raise pickle.PicklingError(f"Unsupported extra FX node state on {node.name}")
            metadata = {key: value for key, value in node.meta.items()
                        if metadata_filter is None or metadata_filter(key)}
            rows.append((node.op, node.target, node.name, node.type,
                         map_arg(node.args, addresses.__getitem__),
                         map_arg(node.kwargs, addresses.__getitem__), metadata))
        children = dict(module._modules.items())
        for name, child in children.items():
            if name in vars(module) and vars(module)[name] is not child:
                raise pickle.PicklingError(f"Conflicting FX submodule binding {name}")
        state = {key: value for key, value in vars(module).items()
                 if key not in _GENERATED_MODULE_STATE and key not in children}
        return _load_module, (module._get_name(), isinstance(module, _LazyGraphCodegen),
                             (graph._tracer_cls, graph._tracer_extras, rows), state, children)

    def _reduce_operator(self, value):
        if isinstance(value, OpOverloadPacket):
            qualified = value._qualified_op_name
            namespace, name = qualified.split("::", 1)
            name, separator, overload = name.partition(".")
            overload = overload if separator else None
        else:
            namespace, name = value.overloadpacket._qualified_op_name.split("::", 1)
            overload = value._overloadname
        qualified = f"torch.ops.{namespace}.{name}"
        if overload is not None:
            qualified += "." + overload
        if self.options.ops_filter is not None and not self.options.ops_filter(qualified):
            raise pickle.PicklingError(f"FX operator excluded by filter: {qualified}")
        return _load_operator, (namespace, name, overload)

    def reducer_override(self, value):
        import torch
        from ..compiler_metadata import _CompilerFakeTensor, _FakeStorage
        from ..wrapper_subclass import _compute_contiguous_strides

        if isinstance(value, GraphModule):
            return self._reduce_module(value)
        if isinstance(value, (OpOverload, OpOverloadPacket)):
            return self._reduce_operator(value)
        if isinstance(value, _CompilerFakeTensor):
            shape = tuple(value.shape)
            if (value.requires_grad or value.storage_offset() != 0
                    or value.stride() != _compute_contiguous_strides(shape)):
                raise pickle.PicklingError("Unsupported static FX example layout")
            return _load_fake, (shape, str(value.dtype).removeprefix("torch."), str(value.device),
                                value.is_inference(), value.untyped_storage())
        if isinstance(value, _FakeStorage):
            return _load_storage, (value.nbytes(),)
        if isinstance(value, Node):
            if self.options.ignore_raw_node:
                return _load_none, ()
            raise pickle.PicklingError("Unexpected raw Node during FX graph serialization")
        if isinstance(value, torch.device):
            return _load_device, (str(value),)
        if isinstance(value, torch.dtype):
            return _load_dtype, (str(value).removeprefix("torch."),)
        if isinstance(value, torch.Size):
            return _load_size, (tuple(value),)
        if (type(value) in (_NodeReference, OrderedDict, range, slice)
                or any(value is global_ for global_ in _LOCAL_GLOBALS.values())
                or any(value is kind for kind in (*_BUILTIN_TYPES.values(), torch.Tensor, OrderedDict))
                or (isinstance(value, BuiltinFunctionType)
                    and _OPERATORS.get(value.__name__) is value)):
            return NotImplemented
        raise pickle.PicklingError(f"Unsupported value for static FX graph serialization: {type(value).__name__}")

    @classmethod
    def dumps(cls, obj, options=None):
        with io.BytesIO() as stream:
            cls(stream, options).dump(obj)
            return stream.getvalue()

    @staticmethod
    def loads(data, fake_mode):
        token = _LOAD_MODE.set(fake_mode)
        try:
            return _GraphUnpickler(io.BytesIO(data)).load()
        finally:
            _LOAD_MODE.reset(token)
