import operator

import pytest
import torch
from torch.fx.passes.split_module import split_module


@pytest.mark.parametrize("tuple_return", [False, True])
def test_split_module_wires_fanout_and_preserves_nested_outputs(tuple_return):
    graph = torch.fx.Graph()
    value = graph.placeholder("input_tensor")
    negated = graph.call_function(operator.neg, (value,))
    doubled = graph.call_function(operator.add, (negated, negated))
    difference = graph.call_function(operator.sub, (negated, doubled))
    graph.output({"values": (doubled, difference), "input": value})
    marker = object()
    negated.meta["example_value"] = marker
    gm = torch.fx.GraphModule({}, graph)

    parts = {negated: 0, doubled: 0, difference: 1}
    split = split_module(gm, None, parts.__getitem__, keep_original_order=True,
                         partition_affix="slice", tuple_return=tuple_return)
    assert split.meta["partition_names"] == {"submod_slice_0", "submod_slice_1"}
    second_graph = split.submod_slice_1.graph
    assert [node.target for node in second_graph.placeholder_nodes()] == [negated.name, doubled.name]
    assert second_graph.placeholder_nodes()[0].meta["example_value"] is marker
    assert isinstance(second_graph.output_node().args[0], tuple) is tuple_return
    assert gm.graph is graph and not hasattr(gm, "submod_slice_0")

    input_tensor = torch.tensor([1.0, -2.0])
    result = split(input_tensor)
    expected = gm(input_tensor)
    assert result["input"] is expected["input"] is input_tensor
    for actual, reference in zip(result["values"], expected["values"]):
        torch.testing.assert_close(actual, reference)


def test_split_module_preserves_call_order_with_interleaved_tuple_projection():
    events = []

    def make_tuple(value):
        events.append("tuple")
        return (value, -value)

    def record(value):
        events.append("next")
        return value

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    pair = graph.call_function(make_tuple, (x,))
    barrier = graph.call_function(record, (x,))
    first = graph.call_function(operator.getitem, (pair, 1))
    total = graph.call_function(operator.add, (first, barrier))
    graph.output(total)
    pair.meta["example_value"] = (object(), object())
    gm = torch.fx.GraphModule({}, graph)
    mapping = {pair: 0, barrier: 1, first: 0, total: 2}
    split = split_module(gm, None, mapping.__getitem__, keep_original_order=True)
    assert events == []
    torch.testing.assert_close(split(torch.ones(2)), torch.zeros(2))
    assert events == ["tuple", "next"]

    pair.meta.clear()
    with pytest.raises(NotImplementedError, match="only tuple projections"):
        split_module(gm, None, mapping.__getitem__, keep_original_order=True)


def test_split_module_shares_original_attributes_and_call_modules():
    root = torch.nn.Module()
    root.group = torch.nn.Module()
    root.group.weight = torch.nn.Parameter(torch.tensor([2.0, -2.0]))
    root.group.relu = torch.nn.ReLU()
    graph = torch.fx.Graph()
    x = graph.placeholder("value")
    weight = graph.get_attr("group.weight")
    added = graph.call_function(operator.add, (x, weight))
    result = graph.call_module("group.relu", (added,))
    graph.output(result)
    gm = torch.fx.GraphModule(root, graph)
    qualnames = {}
    mapping = {added: 0, result: 1}
    split = split_module(m=gm, root_m=root, split_callback=mapping.__getitem__,
                         qualname_map=qualnames, keep_original_input_name=False)
    assert split.group.weight is root.group.weight
    assert split.submod_1.group_relu is root.group.relu
    assert qualnames == {"submod_1.group_relu": "group.relu"}
    assert [node.target for node in split.submod_0.graph.placeholder_nodes()] == ["arg_0", "arg_1"]
    torch.testing.assert_close(split(torch.zeros(2)), torch.tensor([2.0, 0.0]))


def test_ordered_split_children_are_checked_lazy_compiler_inputs(monkeypatch):
    from torch.fx._lazy_graph_module import _LazyGraphModule, _use_lazy_graph_module

    graph = torch.fx.Graph()
    argument = graph.placeholder("value")
    negated = graph.call_function(operator.neg, (argument,))
    graph.output((negated,))
    gm = torch.fx.GraphModule({}, graph)

    with _use_lazy_graph_module(True):
        split = split_module(gm, None, lambda node: 0, tuple_return=True)
    child = split.submod_0
    assert isinstance(child, _LazyGraphModule) and child._compiled_forward is None
    artifact = torch.compile(child, fullgraph=True, backend="jittor")
    for value in (torch.tensor([1.0, -2.0]), torch.tensor([-3.0, 4.0])):
        output, = artifact(value)
        torch.testing.assert_close(output, -value)
    assert artifact._graph_replay.stats["captured"] == 1
    assert artifact._graph_replay.stats["replayed"] == 2
    monkeypatch.setattr(child, "forward", lambda value: (value,))
    with pytest.raises(RuntimeError, match="FX source changed"):
        artifact(torch.ones(2))


def test_checked_lazy_compiler_rejects_custom_codegen_without_running_it():
    from torch.fx._lazy_graph_module import _LazyGraphModule

    class UnexpectedCodegen(torch.fx.graph.CodeGen):
        def _gen_python_code(self, *args, **kwargs):
            raise AssertionError("unexpected user code generation")

    graph = torch.fx.Graph()
    argument = graph.placeholder("value")
    negated = graph.call_function(operator.neg, (argument,))
    graph.output(negated)
    graph.set_codegen(UnexpectedCodegen())
    child = _LazyGraphModule({}, graph)
    with pytest.raises(RuntimeError, match="standard FX code generator"):
        torch.compile(child, fullgraph=True, backend="jittor")
    assert child._compiled_forward is None


def test_fx_registered_children_survive_direct_callable_shadow():
    child_graph = torch.fx.Graph()
    child_arg = child_graph.placeholder("x")
    child_graph.output(child_arg)
    child = torch.fx.GraphModule({}, child_graph)

    root_graph = torch.fx.Graph()
    root_arg = root_graph.placeholder("x")
    root_graph.output(root_graph.call_module("child", (root_arg,)))
    root = torch.fx.GraphModule({"child": child}, root_graph)

    shadow = lambda x: -x
    root.__dict__["child"] = shadow
    assert root.child is shadow
    assert dict(root.named_children()) == {"child": child}
    assert root(torch.tensor([3.0])).tolist() == [-3.0]
    root.child = child
    assert root(torch.tensor([3.0])).tolist() == [3.0]
    del root.child
    assert not list(root.named_children())
