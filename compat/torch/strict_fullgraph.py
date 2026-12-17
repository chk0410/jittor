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


def _select_cache_rows(cache, positions):
    import torch

    positions = positions.long()
    # The native CPU gather accepts negative advanced indices. Move those
    # values out of range so index_select rejects them during graph replay.
    positions = torch.where(positions < 0, cache.size(0), positions)
    return cache.index_select(0, positions)


def _read_strided_input(value, size, stride, offset):
    import torch

    # Capture snapshots the logical dense input, including when its caller
    # passed a view that happens to own a larger backing Storage.
    if all(size) and offset + sum((dim - 1) * step for dim, step in zip(size, stride)) >= value.numel():
        raise RuntimeError("Jittor fullgraph layout exceeds the logical input span")
    return torch.as_strided(value, size, stride, offset)


def _shape_floordiv(numerator, divisor):
    if divisor <= 0:
        raise RuntimeError("Jittor fullgraph requires a positive shape divisor")
    return numerator // divisor


def _split_by_shape(value, sizes, dim):
    import torch

    if any(not 0 < size < 2**31 for size in sizes):
        raise RuntimeError("Jittor fullgraph requires positive shape-derived split sizes")
    return torch.split(value, sizes, dim)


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


def _lower_fx(graph_module, torch, view_outputs):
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
    shape_inputs = set()
    alias_outputs = set()
    parameters = []
    flattened_positions = {}
    row_selections = {}
    section_sequences = set()
    uses_layout_reads = False
    uses_linear = False
    for node in graph_module.graph.nodes:
        if node.op == "placeholder" and not node.args and not node.kwargs:
            parameters.append(inspect.Parameter(node.target, inspect.Parameter.POSITIONAL_OR_KEYWORD))
            remapped[node] = graph.placeholder(node.target)
            if node.type is int:
                shape_dimensions.add(node)
                shape_inputs.add(node.target)
            continue
        if node.op == "output" and len(node.args) == 1:
            output = node.args[0]
            multiple = isinstance(output, tuple)
            values = output if multiple else (output,)
            if view_outputs:
                if not values or any(
                    not isinstance(value, Node) or value not in alias_outputs for value in values
                ):
                    raise RuntimeError("Jittor fullgraph requires only input-backed views")
            elif not values or any(
                not isinstance(value, Node) or value not in remapped
                or remapped[value].op != "call_function"
                or value in alias_outputs or value in shape_dimensions
                for value in values
            ):
                raise RuntimeError("Jittor fullgraph requires computed outputs with independent storage")
            index_operands = set(row_selections.values())
            direct_vectors = {index for index in index_operands if index.op == "placeholder"}
            index_inputs = direct_vectors | set(flattened_positions.values())
            for value in index_inputs | set(flattened_positions):
                if not value.users or any(
                    flattened_positions.get(user) is not value
                    and (row_selections.get(user) is not value or user.args[0] is value)
                    for user in value.users
                ):
                    raise RuntimeError("Jittor fullgraph requires read-only positions used only for index_select")
            mapped = tuple(remapped[value] for value in values)
            graph.output(mapped if multiple else mapped[0])
            index_ranks = {index.target: 1 if index in direct_vectors else None for index in index_inputs}
            # Layout rearrangement only moves BF16 data. Arithmetic needs its
            # own precision contract before it can execute on BF16 arguments.
            lowered_dimensions = {remapped[node] for node in shape_dimensions}
            view_roots = []
            if view_outputs:
                view_functions = (_read_strided_input, _split_by_shape, torch.chunk, torch.split, operator.getitem)
                if any(
                    lowered not in lowered_dimensions and lowered.op not in ("placeholder", "output")
                    and not (lowered.op == "call_method" and lowered.target in ("view", "unsqueeze"))
                    and not (lowered.op == "call_function" and lowered.target in view_functions)
                    for lowered in graph.nodes
                ):
                    raise RuntimeError("Jittor fullgraph requires only input-backed views")
                for view in mapped:
                    while view.op != "placeholder":
                        view = view.args[0]
                    view_roots.append(view.target)
            preserves_bfloat16 = (view_outputs or bool(row_selections or lowered_dimensions) or uses_layout_reads) and all(
                lowered in lowered_dimensions or lowered.op in ("placeholder", "output")
                or (lowered.op == "call_method" and lowered.target in ("view", "unsqueeze"))
                or (lowered.op == "call_function" and lowered.target in (
                    _select_cache_rows, _read_strided_input, _split_by_shape, torch.chunk,
                    torch.split, operator.getitem, torch.cat, aten.clone.default, aten.reshape.default))
                for lowered in graph.nodes
            )
            return (inspect.Signature(parameters), _public_graph_module_class()({}, graph),
                    uses_linear or bool(index_inputs) or view_outputs, index_ranks, shape_inputs,
                    preserves_bfloat16, view_roots)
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
        is_chunk = ((node.op == "call_method" and node.target == "chunk")
                    or (node.op == "call_function"
                        and (node.target is torch.chunk or node.target is aten.chunk.default)))
        is_split = ((node.op == "call_method" and node.target == "split")
                    or (node.op == "call_function" and (
                        node.target is torch.split or node.target is aten.split_with_sizes.default)))
        if is_chunk or is_split:
            operands = node.args
            operation = "split" if is_split else "chunk"
            if (len(operands) not in (2, 3) or set(node.kwargs) - {"dim"}
                    or (len(operands) == 3 and node.kwargs)):
                raise RuntimeError("Jittor fullgraph requires a static " + operation + " dimension")
            tensor, sections = operands[:2]
            dim = operands[2] if len(operands) == 3 else node.kwargs.get("dim", 0)
            if is_split:
                if (not isinstance(sections, (tuple, list)) or len(sections) < 2
                        or any(not (isinstance(size, Node) and size in shape_dimensions)
                               and not (type(size) is int and 0 < size < 2**31) for size in sections)):
                    raise RuntimeError("Jittor fullgraph requires fixed split sizes or guarded shape dimensions")
                sections = tuple(remapped[size] if isinstance(size, Node) else size for size in sections)
                count = len(sections)
                target = _split_by_shape if any(isinstance(size, Node) for size in sections) else torch.split
                dimension_error = "fixed split sizes in the last dimension"
                uses_layout_reads = True
            else:
                if type(sections) is not int or sections != 2:
                    raise RuntimeError("Jittor fullgraph requires two chunks in the last dimension")
                count = sections
                target = torch.chunk
                dimension_error = "two chunks in the last dimension"
            if (not isinstance(tensor, Node) or tensor not in remapped or tensor in shape_dimensions
                    or type(dim) is not int or dim != -1):
                raise RuntimeError("Jittor fullgraph requires " + dimension_error)
            if any(user.op != "call_function" or user.target is not operator.getitem
                   or len(user.args) != 2 or user.args[0] is not node or user.kwargs
                   or type(user.args[1]) is not int or not 0 <= user.args[1] < count
                   for user in node.users):
                raise RuntimeError("Jittor fullgraph requires fixed read-only " + operation + " projections")
            remapped[node] = graph.call_function(target, (remapped[tensor], sections, dim))
            section_sequences.add(node)
            continue
        if (node.op == "call_function"
                and (node.target is torch.as_strided or node.target is aten.as_strided.default)):
            if (len(node.args) not in (3, 4) or set(node.kwargs) - {"storage_offset"}
                    or (len(node.args) == 4 and node.kwargs)):
                raise RuntimeError("Jittor fullgraph requires a literal strided input view")
            value, size, stride = node.args[:3]
            offset = node.args[3] if len(node.args) == 4 else node.kwargs.get("storage_offset", 0)
            if offset is None:
                offset = 0
            if (not isinstance(value, Node) or value not in remapped or value.op != "placeholder"
                    or value in shape_dimensions):
                raise RuntimeError("Jittor fullgraph requires a direct dense input for a strided view")
            if (not isinstance(size, (tuple, list)) or not isinstance(stride, (tuple, list))
                    or not size or len(size) != len(stride)
                    or any(type(item) is not int or not 0 <= item < 2**31
                           for item in (*size, *stride, offset))):
                raise RuntimeError("Jittor fullgraph requires a nonnegative integer layout")
            remapped[node] = graph.call_function(
                _read_strided_input, (remapped[value], tuple(size), tuple(stride), offset))
            uses_layout_reads = True
            alias_outputs.add(node)
            continue
        if node.kwargs:
            raise RuntimeError("Jittor fullgraph cannot lower keyword arguments")
        if (node.op == "call_function" and node.target is operator.getitem and len(node.args) == 2
                and isinstance(node.args[0], Node) and node.args[0] in section_sequences):
            sections, index = node.args
            remapped[node] = graph.call_function(operator.getitem, (remapped[sections], index))
            alias_outputs.add(node)
            continue
        if node.op == "call_function" and node.target is operator.getitem:
            if len(node.args) != 2:
                raise RuntimeError("Jittor fullgraph requires a unit-step final-dimension slice")
            value, selector = node.args
            if (not isinstance(value, Node) or value not in remapped or value in shape_dimensions
                    or not isinstance(selector, tuple) or len(selector) != 2
                    or selector[0] is not Ellipsis or type(selector[1]) is not slice):
                raise RuntimeError("Jittor fullgraph requires a unit-step final-dimension slice")
            part = selector[1]
            if (part.step is not None and (type(part.step) is not int or part.step != 1)
                    or any(bound is not None and (type(bound) is not int or not 0 <= bound < 2**31)
                           for bound in (part.start, part.stop))):
                raise RuntimeError("Jittor fullgraph requires a unit-step final-dimension slice")
            remapped[node] = graph.call_function(operator.getitem, (remapped[value], selector))
            alias_outputs.add(node)
            continue
        if node.op == "call_method" and node.target == "flatten":
            if (len(node.args) != 1 or not isinstance(node.args[0], Node)
                    or node.args[0] not in remapped or node.args[0].op != "placeholder"
                    or node.args[0] in shape_dimensions):
                raise RuntimeError("Jittor fullgraph requires a direct positions input for flatten")
            positions = node.args[0]
            remapped[node] = graph.call_method("view", (remapped[positions], -1))
            alias_outputs.add(node)
            flattened_positions[node] = positions
            continue
        is_index_select = ((node.op == "call_method" and node.target == "index_select")
                           or (node.op == "call_function"
                               and (node.target is aten.index_select.default
                                    or node.target is torch.index_select)))
        if is_index_select:
            if (len(node.args) != 3 or type(node.args[1]) is not int or node.args[1] != 0
                    or any(not isinstance(arg, Node) or arg not in remapped
                           for arg in (node.args[0], node.args[2]))
                    or node.args[0] in shape_dimensions or node.args[2] in shape_dimensions
                    or (node.args[2].op != "placeholder" and node.args[2] not in flattened_positions)):
                raise RuntimeError("Jittor fullgraph requires dimension zero and direct positions for index_select")
            cache, _, positions = node.args
            remapped[node] = graph.call_function(_select_cache_rows, (remapped[cache], remapped[positions]))
            row_selections[node] = positions
            continue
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
        if (node.op == "call_function" and node.target in (operator.mul, operator.add, operator.floordiv)
                and any(isinstance(arg, Node) and arg in shape_dimensions for arg in node.args)):
            if (len(node.args) != 2
                    or any(not (isinstance(arg, Node) and arg in shape_dimensions)
                           and not (type(arg) is int and 1 <= arg < (1 << 31))
                           for arg in node.args)):
                raise RuntimeError("Jittor fullgraph requires checked positive factors for a shape")
            operands = tuple(remapped[arg] if isinstance(arg, Node) else arg for arg in node.args)
            target = _shape_floordiv if node.target is operator.floordiv else node.target
            remapped[node] = graph.call_function(target, operands)
            shape_dimensions.add(node)
            continue
        is_aten_reshape = node.op == "call_function" and node.target is aten.reshape.default
        is_method_reshape = node.op == "call_method" and node.target in ("view", "reshape")
        if is_aten_reshape or is_method_reshape:
            if not node.args:
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            value, *shape = node.args
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = shape[0]
            elif is_aten_reshape:
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            if (not isinstance(value, Node) or value not in remapped or value in shape_dimensions
                    or any(not (type(dim) is int and dim >= -1 and dim != 0)
                           and not (isinstance(dim, Node) and dim in shape_dimensions)
                           for dim in shape)
                    or sum(type(dim) is int and dim == -1 for dim in shape) > 1):
                raise RuntimeError("Jittor fullgraph requires a static reshape")
            dimensions = tuple(remapped[dim] if isinstance(dim, Node) else dim for dim in shape)
            if view_outputs or (is_method_reshape and node.target == "view"):
                remapped[node] = graph.call_method("view", (remapped[value], dimensions))
            else:
                remapped[node] = graph.call_function(aten.reshape.default, (remapped[value], dimensions))
            alias_outputs.add(node)
            continue
        if node.op != "call_function":
            raise RuntimeError("Jittor fullgraph cannot lower FX node " + node.op)
        if node.target is torch._C._autograd._get_data_attr:
            if view_outputs:
                raise RuntimeError("Jittor fullgraph requires only input-backed views")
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


def compile_static_cpu(function, *, view_outputs=False):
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
        (signature, graph_module, allows_heterogeneous_shapes, index_ranks,
         shape_inputs, preserves_bfloat16, view_roots) = _lower_fx(function, torch, view_outputs)
    else:
        if view_outputs:
            raise RuntimeError("Jittor fullgraph view outputs require a checked FX module")
        signature, graph_module = _lower(function)
        allows_heterogeneous_shapes = False
        index_ranks = {}
        shape_inputs = set()
        preserves_bfloat16 = False
        view_roots = []
    replay = None if view_roots else GraphReplay(graph_module)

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
        data_dtype = None
        tensor_shapes = []
        for name, value in bound.arguments.items():
            if name in shape_inputs:
                if type(value) is not int or not 0 < value < 2**31:
                    raise RuntimeError("Jittor fullgraph requires positive integer shape inputs")
                continue
            if (type(value) is not torch.Tensor or value.device.type != "cpu"
                    or value.requires_grad or value.ndim == 0 or not value.numel()
                    or not value.is_contiguous() or value.storage_offset() != 0):
                raise RuntimeError("Jittor fullgraph requires nonempty contiguous CPU "
                                   "Tensor arguments without gradients or storage offsets")
            tensor_shapes.append(tuple(value.shape))
            if name in index_ranks:
                if (value.dtype not in (torch.int32, torch.int64)
                        or (index_ranks[name] == 1 and value.ndim != 1)):
                    raise RuntimeError("Jittor fullgraph requires signed int32 or int64 positions "
                                       "and a vector when passed directly to index_select")
                continue
            if value.dtype != torch.float32 and not (preserves_bfloat16 and value.dtype == torch.bfloat16):
                raise RuntimeError("Jittor fullgraph requires float32 Tensor data outside read-only BF16 rearrangement")
            if data_dtype is not None and data_dtype != value.dtype:
                raise RuntimeError("Jittor fullgraph requires a single dtype for Tensor data")
            data_dtype = value.dtype
        if not tensor_shapes:
            raise RuntimeError("Jittor fullgraph requires at least one Tensor input")
        if not allows_heterogeneous_shapes and any(shape != tensor_shapes[0] for shape in tensor_shapes[1:]):
            raise RuntimeError("Jittor fullgraph requires equal Tensor argument shapes")
        if torch_autocast_active() or jt.flags.amp_reg:
            raise RuntimeError("Jittor fullgraph does not support autocast")
        with _REPLAY_LOCK, jt.flag_scope(use_cuda=0):
            if view_roots:
                # This code-generated graph consists only of metadata/view
                # operations. It must use the actual caller storage rather
                # than the copies GraphReplay uses for independent results.
                result = graph_module(*values)
                outputs = result if isinstance(result, tuple) else (result,)
                for output, name in zip(outputs, view_roots):
                    backing = bound.arguments[name]
                    if output.untyped_storage().data_ptr() != backing.untyped_storage().data_ptr():
                        raise RuntimeError("Jittor fullgraph view output lost its input storage")
                return result
            return replay._call_strict(values)

    if replay is not None:
        compiled._graph_replay = replay
    return compiled
