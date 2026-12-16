"""Strict single-graph compilation for a static CPU inference subset."""

import dis
import functools
import inspect
import math
import operator
from threading import RLock
from types import FunctionType, MethodType

from .fx import Graph, GraphModule, Node, _public_graph_module_class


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


def _lower_fx(graph_module, torch):
    """Validate a functional FX graph before it can reach native execution."""
    aten = torch.ops.aten
    arithmetic = (
        (aten.add.Tensor, operator.add, 2), (aten.sub.Tensor, operator.sub, 2),
        (aten.mul.Tensor, operator.mul, 2), (aten.div.Tensor, operator.truediv, 2),
        (aten.neg.default, operator.neg, 1),
    )
    graph = Graph()
    remapped = {}
    shape_dimensions = set()
    alias_outputs = set()
    parameters = []
    uses_linear = False
    for node in graph_module.graph.nodes:
        if node.op == "placeholder" and not node.args and not node.kwargs:
            parameters.append(inspect.Parameter(node.target, inspect.Parameter.POSITIONAL_OR_KEYWORD))
            remapped[node] = graph.placeholder(node.target)
            continue
        if node.op == "output" and len(node.args) == 1:
            output = node.args[0]
            multiple = isinstance(output, tuple)
            values = output if multiple else (output,)
            if not values or any(
                not isinstance(value, Node) or value not in remapped
                or remapped[value].op != "call_function"
                or value in alias_outputs or value in shape_dimensions
                for value in values
            ):
                raise RuntimeError("Jittor fullgraph requires computed outputs with independent storage")
            mapped = tuple(remapped[value] for value in values)
            graph.output(mapped if multiple else mapped[0])
            return inspect.Signature(parameters), _public_graph_module_class()({}, graph), uses_linear
        if node.op == "call_function" and (node.target is torch.cat or node.target is aten.cat.default):
            if (len(node.args) not in (1, 2) or set(node.kwargs) - {"dim"}
                    or (len(node.args) == 2 and node.kwargs)):
                raise RuntimeError("Jittor fullgraph requires functional cat without an out buffer")
            tensors = node.args[0]
            dim = node.args[1] if len(node.args) == 2 else node.kwargs.get("dim", 0)
            if (not isinstance(tensors, (tuple, list)) or len(tensors) < 2
                    or type(dim) is not int
                    or any(not isinstance(tensor, Node) or tensor not in remapped
                           or tensor in shape_dimensions for tensor in tensors)):
                raise RuntimeError("Jittor fullgraph requires Tensor operands and a static cat dimension")
            inputs = tuple(remapped[tensor] for tensor in tensors)
            remapped[node] = graph.call_function(torch.cat, (inputs, dim))
            continue
        if node.kwargs:
            raise RuntimeError("Jittor fullgraph cannot lower keyword arguments")
        is_unsqueeze = ((node.op == "call_method" and node.target == "unsqueeze")
                        or (node.op == "call_function" and node.target is aten.unsqueeze.default))
        if is_unsqueeze:
            if (len(node.args) != 2 or not isinstance(node.args[0], Node)
                    or node.args[0] not in remapped or node.args[0] in shape_dimensions
                    or type(node.args[1]) is not int):
                raise RuntimeError("Jittor fullgraph requires a Tensor and static dimension for unsqueeze")
            remapped[node] = graph.call_method("unsqueeze", (remapped[node.args[0]], node.args[1]))
            alias_outputs.add(node)
            continue
        if node.op == "call_function" and node.target is aten.sym_size.int:
            if (len(node.args) != 2 or not isinstance(node.args[0], Node)
                    or node.args[0] not in remapped or node.args[0] in shape_dimensions
                    or type(node.args[1]) is not int):
                raise RuntimeError("Jittor fullgraph requires a Tensor and static dimension for sym_size")
            remapped[node] = graph.call_function(aten.sym_size.int, (remapped[node.args[0]], node.args[1]))
            shape_dimensions.add(node)
            continue
        if (node.op == "call_function" and node.target is operator.mul
                and any(isinstance(arg, Node) and arg in shape_dimensions for arg in node.args)):
            if (len(node.args) != 2
                    or any(not (isinstance(arg, Node) and arg in shape_dimensions)
                           and not (type(arg) is int and 1 <= arg < (1 << 31))
                           for arg in node.args)):
                raise RuntimeError("Jittor fullgraph requires checked positive factors for a shape")
            operands = tuple(remapped[arg] if isinstance(arg, Node) else arg for arg in node.args)
            remapped[node] = graph.call_function(operator.mul, operands)
            shape_dimensions.add(node)
            continue
        is_reshape = node.op == "call_function" and node.target is aten.reshape.default
        is_view = node.op == "call_method" and node.target == "view"
        if is_reshape or is_view:
            if not node.args:
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            value, *shape = node.args
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = shape[0]
            elif is_reshape:
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            if (not isinstance(value, Node) or value not in remapped or value in shape_dimensions
                    or any(not (type(dim) is int and dim >= -1 and dim != 0)
                           and not (isinstance(dim, Node) and dim in shape_dimensions)
                           for dim in shape)
                    or sum(type(dim) is int and dim == -1 for dim in shape) > 1):
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            dimensions = tuple(remapped[dim] if isinstance(dim, Node) else dim for dim in shape)
            if is_view:
                remapped[node] = graph.call_method("view", (remapped[value], dimensions))
            else:
                remapped[node] = graph.call_function(aten.reshape.default, (remapped[value], dimensions))
            alias_outputs.add(node)
            continue
        if node.op != "call_function":
            raise RuntimeError("Jittor fullgraph cannot lower FX node " + node.op)
        if node.target is torch._C._autograd._get_data_attr:
            if (len(node.args) != 1 or not isinstance(node.args[0], Node)
                    or node.args[0] not in remapped or node.args[0] in shape_dimensions):
                raise RuntimeError("Jittor fullgraph requires a Tensor for a read-only data alias")
            # Inference inputs already have no grad. Keep the graph's dependency
            # on the captured input; a separate eager view could hide it.
            remapped[node] = remapped[node.args[0]]
            alias_outputs.add(node)
            continue
        if (node.target is torch._C._nn.linear
                or node.target is torch.nn.functional.linear or node.target is aten.linear.default):
            if len(node.args) not in (2, 3):
                raise RuntimeError("Jittor fullgraph requires Tensor input and weight for linear")
            operands = node.args
            if len(operands) == 3 and operands[2] is None:
                operands = operands[:2]
            if any(not isinstance(arg, Node) or arg not in remapped or arg in shape_dimensions
                   for arg in operands):
                raise RuntimeError("Jittor fullgraph requires Tensor operands for linear")
            remapped[node] = graph.call_function(
                torch.nn.functional.linear, tuple(remapped[arg] for arg in operands))
            uses_linear = True
            continue
        if node.target is aten.clone.default:
            if (len(node.args) != 1 or not isinstance(node.args[0], Node)
                    or node.args[0] not in remapped or node.args[0] in shape_dimensions):
                raise RuntimeError("Jittor fullgraph requires a Tensor operand for clone")
            remapped[node] = graph.call_function(aten.clone.default, (remapped[node.args[0]],))
            continue
        for target, op, count in arithmetic:
            if node.target is target or node.target is op:
                if (len(node.args) != count or any(not isinstance(arg, Node) or arg not in remapped
                                                   or arg in shape_dimensions for arg in node.args)):
                    raise RuntimeError("Jittor fullgraph requires Tensor FX arithmetic operands")
                remapped[node] = graph.call_function(op, tuple(remapped[arg] for arg in node.args))
                break
        else:
            raise RuntimeError("Jittor fullgraph cannot lower this FX target")
    raise RuntimeError("Jittor fullgraph requires a single computed Tensor result")


def compile_static_cpu(function):
    import jittor as jt
    import torch
    from jittor._runtime.amp_context import torch_autocast_active
    from jittor._runtime.graph_replay import GraphReplay

    source_fx = type(function) in (GraphModule, _public_graph_module_class())
    if source_fx:
        source_graph = function.graph
        source_forward = vars(function).get("_compiled_forward")
        if function._has_hooks() or "forward" in vars(function):
            raise RuntimeError("Jittor fullgraph requires an FX module without hooks or forward overrides")
        signature, graph_module, uses_linear = _lower_fx(function, torch)
    else:
        signature, graph_module = _lower(function)
        uses_linear = False
    replay = GraphReplay(graph_module)

    @functools.wraps(function)
    def compiled(*args, **kwargs):
        if source_fx and (function.graph is not source_graph or function._has_hooks()
                          or "forward" in vars(function)
                          or vars(function).get("_compiled_forward") is not source_forward):
            raise RuntimeError("Jittor fullgraph FX source changed after compilation")
        if graph_module._has_hooks():
            raise RuntimeError("Jittor fullgraph cannot execute module hooks during capture")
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
        if not uses_linear and any(value.shape != values[0].shape for value in values[1:]):
            raise RuntimeError("Jittor fullgraph requires equal Tensor argument shapes")
        if torch_autocast_active() or jt.flags.amp_reg:
            raise RuntimeError("Jittor fullgraph does not support autocast")
        with _REPLAY_LOCK, jt.flag_scope(use_cuda=0):
            return replay._call_strict(values)

    compiled._graph_replay = replay
    return compiled
