"""Real single-node registration, replacement, and stable cleanup ordering."""

import operator

import pytest
import torch
from torch._inductor.pattern_matcher import (
    CallFunctionVarArgs,
    PatternMatcherPass,
    register_graph_pattern,
    register_replacement,
    stable_topological_sort,
)


def source_graph():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    added = graph.call_function(operator.add, (x, y))
    result = graph.call_function(operator.neg, (added,))
    graph.output(result)
    return graph, added, result


def test_registered_match_runs_guard_and_replacement_with_live_bindings():
    graph, added, _ = source_graph()
    owner = torch.fx.GraphModule({}, graph)
    arithmetic = PatternMatcherPass("test")
    seen = []

    @register_graph_pattern(CallFunctionVarArgs([operator.add, operator.sub]), pass_dict=arithmetic)
    def replace(match, x, y):
        seen.append((match.nodes[0], x, y))
        replacement = match.replace_by_example(lambda a, b: a * b, (x, y))
        assert replacement[0].target is operator.mul

    @register_graph_pattern(CallFunctionVarArgs(operator.neg), lambda m: False, pass_dict=arithmetic)
    def refused(*args):
        pytest.fail("guarded non-match ran its handler")

    assert arithmetic.apply(owner) == 1
    assert seen == [(added, *graph.placeholder_nodes())]
    assert added._erased
    graph.lint()
    owner.recompile()
    assert owner(torch.tensor([2.0]), torch.tensor([3.0])).tolist() == [-6.0]
    assert arithmetic.apply(graph) == 0
    with pytest.raises(NotImplementedError, match="General Inductor"):
        register_replacement(None)


def test_stable_topological_sort_repairs_graph_without_changing_membership():
    graph, add, neg = source_graph()
    x, y = graph.placeholder_nodes()
    output = graph.output_node()
    graph._reorder_nodes([x, y, neg, add, output])
    stable_topological_sort(graph)
    assert list(graph.nodes) == [x, y, add, neg, output]
    assert len(graph.nodes) == 5
    graph.lint()

    # A cycle must fail without partially reordering the source graph.
    add.args = (x, neg)
    before = tuple(graph.nodes)
    with pytest.raises(ValueError, match="cyclic"):
        stable_topological_sort(graph)
    assert tuple(graph.nodes) == before
