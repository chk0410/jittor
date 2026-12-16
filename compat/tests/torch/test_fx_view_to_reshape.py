"""Normalize actual FX aten view nodes while retaining graph structure."""

import torch
from torch._inductor.fx_passes.post_grad import view_to_reshape


def _view_graph():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    view = graph.call_function(torch.ops.aten.view.default, (x, [3, 2]))
    graph.output(view)
    return torch.fx.GraphModule({}, graph), view


def test_post_grad_normalizes_view_and_executes_graph():
    gm, node = _view_graph()
    x = torch.arange(6)
    args = node.args
    node.meta["tag"] = "view metadata"
    assert view_to_reshape(gm) is None
    gm.graph.lint()
    gm.recompile()
    assert node.target is torch.ops.aten.reshape.default
    assert node.args == args and node.meta["tag"] == "view metadata"
    out = gm(x)
    assert out.data_ptr() == x.data_ptr()
    torch.testing.assert_close(out, x.reshape(3, 2))


def test_post_grad_rewrites_referenced_graphs_only():
    child, child_view = _view_graph()
    untouched, untouched_view = _view_graph()
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    ref = graph.get_attr("referenced")
    result = graph.call_function(torch.ops.aten.view.default, (x, [2, 3]))
    other = graph.call_method("view", (x, [6]))
    graph.output((ref, result, other))
    gm = torch.fx.GraphModule({"referenced": child, "unreferenced": untouched}, graph)
    view_to_reshape(gm)
    assert child_view.target is result.target is torch.ops.aten.reshape.default
    assert untouched_view.target is torch.ops.aten.view.default
    assert other.target == "view"
    assert list(gm.graph.nodes)[1] is ref
