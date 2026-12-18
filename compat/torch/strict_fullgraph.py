"""Strict single-graph compilation for a static inference subset."""

import dis
import functools
import inspect
import math
import operator
import weakref
from threading import RLock
from types import FunctionType, MethodType

from .fx import CodeGen, Graph, Node, _LazyGraphCodegen, _is_factory_graph_module, _public_graph_module_class


_REPLAY_LOCK = RLock()
_CALLABLE_CACHE_LOCK = RLock()
_CALLABLE_CACHES = weakref.WeakSet()


class _CallableCache:
    def __init__(self, code):
        self.code = code
        self.lock = RLock()
        self.generation = 0
        self.result = None
        with _CALLABLE_CACHE_LOCK:
            _CALLABLE_CACHES.add(self)


def evict_static_callable_cache(code):
    # Keep the evicted results alive until the registry lock is released.
    # Backend artifacts can run Python cleanup when their final owner drops them.
    retired = []
    with _CALLABLE_CACHE_LOCK:
        caches = tuple(_CALLABLE_CACHES)
        for cache in caches:
            if code is None or cache.code is code:
                cache.generation += 1
                retired.append(cache.result)
                cache.result = None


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


def _lower(function, *, tuple_result=False):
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
                graph.output((result,) if tuple_result else result)
                return signature, _public_graph_module_class()({}, graph)
            raise RuntimeError("Jittor fullgraph requires a computed Tensor result")
        else:
            raise RuntimeError("Jittor fullgraph cannot lower " + op)
    raise RuntimeError("Jittor fullgraph requires a single computed Tensor result")


def _slice_flat_view(value, start, stop):
    if value.ndim != 1 or any(bound is not None and not 0 <= bound < 2**31
                              for bound in (start, stop)):
        raise RuntimeError("Jittor fullgraph requires a bounded one-dimensional slice")
    return value[start:stop]


def _view_output_graphs(data_graph, outputs, multiple, dimensions, torch):
    # A freshly computed cat allocation can be returned by strict replay.
    # Create views afterwards so replay's output copies cannot break aliasing.
    aten = torch.ops.aten
    view_functions = (_read_strided_input, _split_by_shape, _slice_flat_view,
                      torch.chunk, torch.split, operator.getitem, aten.reshape.default)
    error = "Jittor fullgraph requires only input-backed views or views of a cat result"
    roots = []
    for output in outputs:
        root = output
        while root.op != "placeholder" and root.target is not torch.cat:
            root = root.args[0]
        roots.append(root)
    computed_roots = tuple(dict.fromkeys(root for root in roots if root.op != "placeholder"))
    for node in data_graph.nodes:
        if (node in dimensions or node.op == "placeholder"
                or (node.op == "call_method" and node.target in ("view", "unsqueeze"))
                or (node.op == "call_function" and node.target in view_functions)
                or (computed_roots and node.op == "call_function" and node.target is torch.cat)):
            continue
        raise RuntimeError(error)

    view_graph = Graph()
    mapped = {node: view_graph.node_copy(node) for node in data_graph.nodes if node.op == "placeholder"}
    for root in computed_roots:
        mapped[root] = view_graph.placeholder(root.name)
    dependencies = set(outputs)
    for node in reversed(data_graph.nodes):
        if node in dependencies and node not in mapped:
            dependencies.update(node.all_input_nodes)
    for node in data_graph.nodes:
        if node not in dependencies or node in mapped:
            continue
        if node.target is torch.cat:
            raise RuntimeError(error)
        if node.target is aten.reshape.default:
            source, shape = node.args
            dimensions = tuple(mapped[dim] if isinstance(dim, Node) else dim for dim in shape)
            mapped[node] = view_graph.call_method("view", (mapped[source], dimensions))
        else:
            mapped[node] = view_graph.node_copy(node, mapped.__getitem__)
    view_graph.output(tuple(mapped[node] for node in outputs) if multiple else mapped[outputs[0]])
    graph_module = _public_graph_module_class()
    if computed_roots:
        data_graph.output(computed_roots)
        data_graph.eliminate_dead_code()
        compiled_data = graph_module({}, data_graph)
    else:
        compiled_data = None
    source_names = tuple(node.target for node in data_graph.nodes if node.op == "placeholder")
    storage_indices = tuple((source_names.index(root.target) if root.op == "placeholder"
                             else len(source_names) + computed_roots.index(root)) for root in roots)
    return compiled_data, graph_module({}, view_graph), storage_indices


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
            index_ranks = {index.target: 1 if index in direct_vectors else None for index in index_inputs}
            # Layout rearrangement only moves BF16 data. Arithmetic needs its
            # own precision contract before it can execute on BF16 arguments.
            lowered_dimensions = {remapped[node] for node in shape_dimensions}
            preserves_bfloat16 = (view_outputs or bool(row_selections or lowered_dimensions) or uses_layout_reads) and all(
                lowered in lowered_dimensions or lowered.op in ("placeholder", "output")
                or (lowered.op == "call_method" and lowered.target in ("view", "unsqueeze"))
                or (lowered.op == "call_function" and lowered.target in (
                    _select_cache_rows, _read_strided_input, _split_by_shape, _slice_flat_view, torch.chunk,
                    torch.split, operator.getitem, torch.cat, aten.clone.default, aten.reshape.default))
                for lowered in graph.nodes
            )
            view_graph, storage_indices = None, ()
            if view_outputs:
                computation, view_graph, storage_indices = _view_output_graphs(
                    graph, mapped, multiple, lowered_dimensions, torch)
            else:
                graph.output(mapped if multiple else mapped[0])
                computation = _public_graph_module_class()({}, graph)
            return (inspect.Signature(parameters), computation,
                    uses_linear or bool(index_inputs) or view_outputs, index_ranks, shape_inputs,
                    preserves_bfloat16, view_graph, storage_indices)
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
                        node.target in (torch.split, torch.functional.split, aten.split_with_sizes.default))))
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
            if (view_outputs and type(selector) is slice and isinstance(value, Node)
                    and value in remapped and value not in shape_dimensions
                    and (selector.step is None or type(selector.step) is int and selector.step == 1)
                    and all(bound is None or type(bound) is int and 0 <= bound < 2**31
                            or isinstance(bound, Node) and bound in shape_dimensions
                            for bound in (selector.start, selector.stop))):
                bounds = tuple(remapped[bound] if isinstance(bound, Node) else bound
                               for bound in (selector.start, selector.stop))
                remapped[node] = graph.call_function(_slice_flat_view, (remapped[value], *bounds))
                alias_outputs.add(node)
                continue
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
        if node.op == "call_function" and node.target is torch.sym_sum:
            operands = node.args
            if len(operands) == 1 and isinstance(operands[0], (tuple, list)):
                operands = operands[0]
            if not operands or any(not (isinstance(arg, Node) and arg in shape_dimensions)
                                   and not (type(arg) is int and 0 <= arg < 2**31) for arg in operands):
                raise RuntimeError("Jittor fullgraph requires shape dimensions for sym_sum")
            terms = tuple(remapped[arg] if isinstance(arg, Node) else arg for arg in operands)
            remapped[node] = graph.call_function(torch.sym_sum, terms)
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
            if is_method_reshape and node.target == "view":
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


def compile_static_callable(function, backend, *, guard_filter=None):
    """Compile audited tensor arithmetic as one graph through a user backend."""
    import jittor as jt
    import torch
    from jittor._runtime.amp_context import torch_autocast_active
    from .compiler_guards import select_guard_checks
    from .compiler_metadata import populate_example_values
    from .convert_frame import publish_checked_bytecode

    signature, graph_module = _lower(function, tuple_result=True)
    is_bound = type(function) is MethodType
    body = function.__func__ if is_bound else function
    original_code = body.__code__
    cache = _CallableCache(original_code)
    published_code = None
    compiled_ref = None

    @functools.wraps(function)
    def compiled(*args, **kwargs):
        nonlocal graph_module, published_code
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = tuple(bound.arguments.values())
        if not values or any(
                type(value) is not torch.Tensor
                or value.device.type not in ("cpu", "cuda")
                or value.dtype != torch.float32 or value.requires_grad
                or value.ndim == 0 or not value.numel()
                or not value.is_contiguous() or value.storage_offset() != 0
                for value in values):
            raise RuntimeError(
                "Jittor callable fullgraph requires nonempty contiguous CPU or CUDA "
                "float32 tensors without gradients or storage offsets")
        device = values[0].device
        if any(value.device != device for value in values[1:]):
            raise RuntimeError("Jittor callable fullgraph requires all inputs on the same device")
        shape = tuple(values[0].shape)
        if any(tuple(value.shape) != shape for value in values[1:]):
            raise RuntimeError("Jittor callable fullgraph requires matching input shapes")
        if torch_autocast_active() or jt.flags.amp_reg:
            raise RuntimeError("Jittor callable fullgraph does not support autocast")

        with cache.lock:
            with _CALLABLE_CACHE_LOCK:
                cached, generation = cache.result, cache.generation
            needs_compile = cached is None
            if cached is not None:
                compiled_graph, input_shape, compiled_device, active_guards = cached
                needs_compile = (device != compiled_device
                                 or any(not guard.matches(values) for guard in active_guards))
                if not needs_compile and shape != input_shape:
                    if guard_filter is not None:
                        raise AssertionError(f"Static callable artifact expected input shape {input_shape}, got {shape}")
                    raise RuntimeError("Jittor callable fullgraph input shape changed")
            if needs_compile:
                if graph_module is None:
                    source = function
                    if body.__code__ is published_code:
                        source = FunctionType(original_code, body.__globals__, body.__name__, body.__defaults__)
                        source.__kwdefaults__ = body.__kwdefaults__
                        if is_bound:
                            source = MethodType(source, function.__self__)
                    _, graph_module = _lower(source, tuple_result=True)
                # A backend may edit its graph before compilation fails. A
                # retry needs a fresh graph from the original function.
                attempt, graph_module = graph_module, None
                active_guards = (() if guard_filter is None
                                 else select_guard_checks(guard_filter, signature, values))
                populate_example_values(attempt, values)
                compiled_graph = backend(attempt, list(values))
                if not callable(compiled_graph):
                    raise TypeError("A callable torch.compile backend must return a callable")
                with _CALLABLE_CACHE_LOCK:
                    if cache.generation == generation:
                        cache.result = (compiled_graph, shape, device, active_guards)

        outputs = compiled_graph(*values)
        if not isinstance(outputs, tuple) or len(outputs) != 1 or not isinstance(outputs[0], torch.Tensor):
            raise TypeError("The compiled graph must return one tensor in a tuple")
        if needs_compile:
            with cache.lock:
                with _CALLABLE_CACHE_LOCK:
                    live_artifact = cache.result is not None and cache.result[0] is compiled_graph
                if published_code is None and live_artifact:
                    try:
                        published_code = publish_checked_bytecode(function, compiled_ref(), original_code, args, kwargs)
                    except BaseException:
                        with _CALLABLE_CACHE_LOCK:
                            if cache.result is not None and cache.result[0] is compiled_graph:
                                cache.result = None
                        raise
        return outputs[0]

    compiled_ref = weakref.ref(compiled)
    return compiled


def compile_static_cpu(function, *, view_outputs=False):
    import jittor as jt
    import torch
    from jittor._runtime.amp_context import torch_autocast_active
    from jittor._runtime.graph_replay import GraphReplay

    source_fx = _is_factory_graph_module(function)
    if source_fx:
        if function._has_hooks() or "forward" in vars(function):
            raise RuntimeError("Jittor fullgraph requires an FX module without hooks or forward overrides")
        source_graph = function.graph
        (signature, graph_module, allows_heterogeneous_shapes, index_ranks,
         shape_inputs, preserves_bfloat16, view_graph, storage_indices) = _lower_fx(function, torch, view_outputs)
        if isinstance(function, _LazyGraphCodegen):
            if type(source_graph._codegen) is not CodeGen:
                raise RuntimeError("Jittor fullgraph requires the standard FX code generator for lazy graphs")
            _LazyGraphCodegen.real_recompile(function)
        source_forward = vars(function).get("_compiled_forward")
    else:
        if view_outputs:
            raise RuntimeError("Jittor fullgraph view outputs require a checked FX module")
        signature, graph_module = _lower(function)
        allows_heterogeneous_shapes = False
        index_ranks = {}
        shape_inputs = set()
        preserves_bfloat16 = False
        view_graph, storage_indices = None, ()
    replay = GraphReplay(graph_module) if graph_module is not None else None

    @functools.wraps(function)
    def compiled(*args, **kwargs):
        if source_fx and (function.graph is not source_graph or function._has_hooks()
                          or "forward" in vars(function)
                          or vars(function).get("_compiled_forward") is not source_forward):
            raise RuntimeError("Jittor fullgraph FX source changed after compilation")
        if graph_module is not None and graph_module._has_hooks():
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
            computed = replay._call_strict(values) if replay is not None else ()
            if view_graph is None:
                return computed
            sources = values + computed
            result = view_graph(*sources)
            outputs = result if isinstance(result, tuple) else (result,)
            for output, index in zip(outputs, storage_indices):
                if output.untyped_storage().data_ptr() != sources[index].untyped_storage().data_ptr():
                    raise RuntimeError("Jittor fullgraph view output lost its backing storage")
            return result

    if replay is not None:
        compiled._graph_replay = replay
    return compiled
