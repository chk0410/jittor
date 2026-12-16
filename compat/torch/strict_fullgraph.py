"""Strict single-graph compilation for a static CPU inference subset."""

import dis
import functools
import inspect
import math
import operator
from threading import RLock
from types import FunctionType, MethodType

from .fx import Graph, Node, _public_graph_module_class


_REPLAY_LOCK = RLock()


_BINARY_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
_LEGACY_BINARY_OPS = {
    "BINARY_ADD": "+",
    "BINARY_SUBTRACT": "-",
    "BINARY_MULTIPLY": "*",
    "BINARY_TRUE_DIVIDE": "/",
}


def _lower(function):
    body = function.__func__ if type(function) is MethodType else function
    if type(body) is not FunctionType or body.__closure__:
        raise RuntimeError("Jittor fullgraph requires a Python function without free variables")
    code = body.__code__
    if (getattr(code, "co_exceptiontable", b"") or "__signature__" in vars(body)
            or code.co_flags & (inspect.CO_GENERATOR | inspect.CO_COROUTINE
                                | inspect.CO_ASYNC_GENERATOR)):
        raise RuntimeError("Jittor fullgraph cannot lower this function")
    signature = inspect.signature(function, follow_wrapped=False)
    graph = Graph()
    locals_ = {}
    for name, parameter in signature.parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise RuntimeError("Jittor fullgraph requires a fixed argument list")
        locals_[name] = graph.placeholder(name)
    stack = []
    for instr in dis.get_instructions(code):
        op = instr.opname
        if op in ("RESUME", "NOP", "CACHE", "EXTENDED_ARG"):
            continue
        if op in ("LOAD_FAST", "LOAD_FAST_CHECK") and instr.argval in locals_:
            stack.append(locals_[instr.argval])
        elif op == "STORE_FAST":
            locals_[instr.argval] = stack.pop()
        elif op == "LOAD_CONST":
            value = instr.argval
            if (type(value) not in (int, float) or abs(value) > 2**31 - 1
                    or not math.isfinite(value)):
                raise RuntimeError("Jittor fullgraph requires finite real scalar literals")
            stack.append(value)
        elif op in _LEGACY_BINARY_OPS or op == "BINARY_OP":
            target = _BINARY_OPS.get(_LEGACY_BINARY_OPS.get(op, instr.argrepr))
            rhs, lhs = stack.pop(), stack.pop()
            if target is None or not any(isinstance(v, Node) for v in (lhs, rhs)):
                raise RuntimeError("Jittor fullgraph cannot lower binary operation " + instr.argrepr)
            stack.append(graph.call_function(target, (lhs, rhs)))
        elif op == "UNARY_NEGATIVE" and isinstance(stack[-1], Node):
            stack.append(graph.call_function(operator.neg, (stack.pop(),)))
        elif op == "RETURN_VALUE" and len(stack) == 1:
            result = stack.pop()
            if isinstance(result, Node) and result.op == "call_function":
                graph.output(result)
                return signature, _public_graph_module_class()({}, graph)
            raise RuntimeError("Jittor fullgraph requires a computed Tensor result")
        else:
            raise RuntimeError("Jittor fullgraph cannot lower " + op)
    raise RuntimeError("Jittor fullgraph requires a single computed Tensor result")


def compile_static_cpu(function):
    import jittor as jt
    import torch
    from jittor._runtime.amp_context import torch_autocast_active
    from jittor._runtime.graph_replay import GraphReplay

    signature, graph_module = _lower(function)
    replay = GraphReplay(graph_module)

    @functools.wraps(function)
    def compiled(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = tuple(bound.arguments.values())
        for value in values:
            if (type(value) is not torch.Tensor or value.device.type != "cpu"
                    or value.dtype != torch.float32 or value.requires_grad
                    or value.ndim == 0 or not value.numel()
                    or not value.is_contiguous() or value.storage_offset() != 0):
                raise RuntimeError("Jittor fullgraph requires nonempty contiguous CPU float32 "
                                   "Tensor arguments without gradients or storage offsets")
        if any(value.shape != values[0].shape for value in values[1:]):
            raise RuntimeError("Jittor fullgraph requires equal Tensor argument shapes")
        if torch_autocast_active() or jt.flags.amp_reg:
            raise RuntimeError("Jittor fullgraph does not support autocast")
        with _REPLAY_LOCK, jt.flag_scope(use_cuda=0):
            return replay._call_strict(values)

    compiled._graph_replay = replay
    return compiled
