"""Checked single-node FX patterns and graph ordering for compiler passes."""

from collections import defaultdict
from heapq import heapify, heappop, heappush

from .fx import Graph, Node, _is_factory_graph_module, symbolic_trace


class CallFunctionVarArgs:
    """Match one call_function with an exact function or overload target."""

    def __init__(self, fns, users=1):
        from .library import OpOverloadPacket

        targets = tuple([fns] if callable(fns) else fns)
        if any(not callable(target) for target in targets):
            raise TypeError("CallFunctionVarArgs requires callable targets")
        if type(users) is not int or users < 0:
            raise NotImplementedError("Only single-node call-function patterns are supported")
        expanded = {target for target in targets}
        for target in targets:
            if isinstance(target, OpOverloadPacket):
                overloads = getattr(target, "overloads", None)
                if callable(overloads):
                    expanded.update(getattr(target, name) for name in overloads())
                elif hasattr(target, "default"):
                    expanded.add(target.default)
        self.targets = frozenset(expanded)
        self.users = users


class Match:
    """A single matched FX node and the exact input bindings it matched."""

    def __init__(self, pattern, node):
        self.pattern = pattern
        self.nodes = [node]
        self.args = list(node.args)
        self.kwargs = dict(node.kwargs)
        self.targets = {pattern: node.target}

    @property
    def graph(self):
        return self.nodes[0].graph

    def replace_by_example(self, replacement_fn, args, trace_fn=None, run_functional_passes=True):
        if trace_fn is not None:
            raise NotImplementedError("Custom replacement tracers are unsupported")
        replacement = symbolic_trace(replacement_fn)
        replacement.graph.lint()
        if run_functional_passes:
            replacement.graph.eliminate_dead_code()
        placeholders = replacement.graph.placeholder_nodes()
        if len(args) != len(placeholders):
            raise ValueError("Replacement input count differs from the matched arguments")
        if any(isinstance(arg, Node) and arg.graph is not self.graph for arg in args):
            raise ValueError("Replacement arguments belong to another FX graph")
        original = self.nodes[0]
        graph = self.graph
        output, = replacement.graph.output_node().args
        if not isinstance(output, Node):
            raise NotImplementedError("Only single-tensor FX replacements are supported")
        values = dict(zip(placeholders, args))
        calls = [node for node in replacement.graph.nodes if node.op not in ("placeholder", "output")]
        if any(node.op != "call_function" for node in calls):
            raise NotImplementedError("FX replacement cannot refer to independent attributes or submodules")
        if output in values and not isinstance(values[output], Node):
            raise NotImplementedError("FX replacement must return a graph value")

        with graph.inserting_before(original):
            for node in calls:
                values[node] = graph.node_copy(node, values.__getitem__)
        result = values[output]
        if output not in placeholders:
            result.meta.update(original.meta)
        original.replace_all_uses_with(result)
        graph.erase_node(original)
        return [result]


class PatternMatcherPass:
    """Dispatch supported patterns to callbacks in reverse FX node order."""

    def __init__(self, pass_name=None, subsystem=None):
        self.patterns = defaultdict(list)
        self.pass_name = pass_name
        self.subsystem = subsystem

    def __getitem__(self, key):
        return self.patterns[key]

    def apply(self, graph_or_module):
        graph = graph_or_module.graph if _is_factory_graph_module(graph_or_module) else graph_or_module
        if not isinstance(graph, Graph):
            raise TypeError("PatternMatcherPass requires an FX graph or GraphModule")
        matched = 0
        for node in reversed(tuple(graph.nodes)):
            if node.op != "call_function":
                continue
            for pattern, check, handler in self.patterns.get((node.op, node.target), ()):
                if node._erased:
                    break
                match = Match(pattern, node)
                accepted = check(match)
                if type(accepted) is not bool:
                    raise NotImplementedError("Symbolic FX pattern predicates are unsupported")
                if accepted:
                    with graph.inserting_before(node):
                        handler(match, *match.args, **match.kwargs)
                    matched += 1
        return matched


def _accept(match):
    return True


def register_graph_pattern(pattern, extra_check=_accept, *, pass_dict, prepend=False):
    if not isinstance(pattern, CallFunctionVarArgs) or not isinstance(pass_dict, PatternMatcherPass):
        raise NotImplementedError("Only exact single-node call-function pattern registration is supported")
    if not callable(extra_check):
        raise TypeError("Pattern predicate must be callable")

    def register(handler):
        if not callable(handler):
            raise TypeError("Pattern handler must be callable")
        record = (pattern, extra_check, handler)
        for target in pattern.targets:
            target_patterns = pass_dict[("call_function", target)]
            if prepend:
                target_patterns.insert(0, record)
            else:
                target_patterns.append(record)
        return handler

    return register


def register_replacement(*args, **kwargs):
    raise NotImplementedError("General Inductor replacement patterns are unsupported")


def stable_topological_sort(graph):
    """Respect original node priority among nodes with ready predecessors."""
    if not isinstance(graph, Graph):
        raise TypeError("stable_topological_sort requires an FX graph")
    nodes = tuple(graph.nodes)
    positions = {node: index for index, node in enumerate(nodes)}
    dependents = defaultdict(list)
    dependencies = {}
    last_impure = None
    for node in nodes:
        inputs = set(node.all_input_nodes)
        if node.is_impure():
            if last_impure is not None:
                inputs.add(last_impure)
            last_impure = node
        for value in inputs:
            if value not in positions:
                raise ValueError("FX graph has a dependency outside the graph")
            dependents[value].append(node)
        dependencies[node] = len(inputs)
    ready = [positions[node] for node in nodes if dependencies[node] == 0]
    heapify(ready)
    ordered = []
    while ready:
        node = nodes[heappop(ready)]
        ordered.append(node)
        for user in dependents[node]:
            dependencies[user] -= 1
            if dependencies[user] == 0:
                heappush(ready, positions[user])
    if len(ordered) != len(nodes):
        raise ValueError("FX graph has cyclic dependencies or effect order")
    if tuple(ordered) != nodes:
        graph._reorder_nodes(ordered)
