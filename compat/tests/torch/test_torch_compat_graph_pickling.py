import operator
import pickle
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake
from torch.fx._graph_pickler import GraphPickler, Options
from torch.fx._lazy_graph_module import _LazyGraphModule, _use_lazy_graph_module
from torch.fx.passes.split_module import split_module
from torch.utils import _pytree as pytree


def test_graph_pickler_roundtrip_executable_lazy_graph_and_shared_examples():
    def compute(x):
        return -(x + x)

    restored_graphs = []

    def backend(graph_module, samples):
        with _use_lazy_graph_module(True):
            split = split_module(graph_module, None, lambda node: 0)
        placeholder = split.submod_0.graph.placeholder_nodes()[0]
        fake = placeholder.meta["example_value"]
        placeholder.meta["shared_example"] = fake
        placeholder.meta["nested_metadata"] = {"window": slice(None, 2, 1), "shape": torch.Size((2,))}
        data = GraphPickler.dumps(split)
        with pytest.raises(pickle.UnpicklingError, match="checked static FakeTensor mode"):
            GraphPickler.loads(data, FakeTensorMode())

        restored = GraphPickler.loads(data, fake.fake_mode)
        assert isinstance(restored, _LazyGraphModule)
        assert isinstance(restored.submod_0, _LazyGraphModule)
        assert restored.meta == split.meta and restored is not split
        node = restored.submod_0.graph.placeholder_nodes()[0]
        restored_fake = node.meta["example_value"]
        assert node.meta["nested_metadata"] == placeholder.meta["nested_metadata"]
        assert is_fake(restored_fake) and restored_fake.fake_mode is fake.fake_mode
        assert restored_fake is node.meta["shared_example"] and restored_fake is not fake
        assert restored_fake.shape == fake.shape and restored_fake.stride() == fake.stride()
        assert restored_fake.device == samples[0].device and restored_fake.untyped_storage().device.type == "meta"
        with pytest.raises(RuntimeError, match="data pointer"):
            restored_fake.data_ptr()
        with pytest.raises(RuntimeError, match="data pointer"):
            restored_fake.untyped_storage().data_ptr()
        restored_graphs.append(restored)
        return restored

    compiled = torch.compile(compute, fullgraph=True, dynamic=False, backend=backend)
    torch.testing.assert_close(compiled(torch.tensor([1.0, -2.0])), torch.tensor([-2.0, 4.0]))
    assert len(restored_graphs) == 1


def test_graph_pickler_preserves_operator_identity_and_obeys_requested_filters():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    negated = graph.call_function(torch.ops.aten.neg.default, (x,))
    negated.meta["source_fn_stack"] = object()
    negated.meta["kept"] = 7
    graph.output(negated)
    module = torch.fx.GraphModule({}, graph)

    names = []
    options = Options(ops_filter=lambda name: names.append(name) or False)
    with pytest.raises(pickle.PicklingError, match="operator excluded by filter"):
        GraphPickler.dumps(module, options)
    assert names == ["torch.ops.aten.neg.default"]
    with pytest.raises(pickle.PicklingError, match="Unsupported value"):
        GraphPickler.dumps(module, Options(node_metadata_key_filter=None))

    restored = GraphPickler.loads(GraphPickler.dumps(module), None)
    node = restored.graph.find_nodes("call_function")[0]
    assert node.target is torch.ops.aten.neg.default and node.meta == {"kept": 7}
    torch.testing.assert_close(restored(torch.arange(3.0)), -torch.arange(3.0))


def test_graph_pickler_rejects_unselected_state_and_globals():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.call_function(operator.neg, (x,))
    graph.output(y)
    module = torch.fx.GraphModule({}, graph)

    assert GraphPickler.loads(GraphPickler.dumps(x, Options(ignore_raw_node=True)), None) is None
    with pytest.raises(pickle.PicklingError, match="Unexpected raw Node"):
        GraphPickler.dumps(x)
    y.extra_state = "unsupported field"
    with pytest.raises(pickle.PicklingError, match="extra FX node state"):
        GraphPickler.dumps(module)
    with pytest.raises(pickle.UnpicklingError, match="Unsupported FX graph global"):
        GraphPickler.loads(pickle.dumps(Path("test")), None)


def test_graph_pickler_rejects_real_tensor_payloads_and_model_parameters():
    with pytest.raises(pickle.PicklingError, match="Unsupported value"):
        GraphPickler.dumps(torch.ones(2))

    root = torch.nn.Module()
    root.weight = torch.nn.Parameter(torch.ones(2))
    graph = torch.fx.Graph()
    weight = graph.get_attr("weight")
    graph.output(weight)
    parameterized = torch.fx.GraphModule(root, graph)
    with pytest.raises(pickle.PicklingError, match="parameter-free"):
        GraphPickler.dumps(parameterized)


def test_private_pytree_slice_registration_has_real_cleanup():
    assert slice not in pytree.SUPPORTED_NODES
    flatten = lambda value: ([value.start, value.stop, value.step], None)
    unflatten = lambda values, context: slice(*values)
    pytree._private_register_pytree_node(slice, flatten, unflatten)
    try:
        value = slice(1, 8, 2)
        leaves, spec = pytree.tree_flatten(value)
        assert leaves == [1, 8, 2] and pytree.tree_unflatten(leaves, spec) == value
        with pytest.raises(ValueError, match="already registered"):
            pytree.register_pytree_node(slice, flatten, unflatten)
    finally:
        pytree._deregister_pytree_node(slice)
    assert slice not in pytree.SUPPORTED_NODES
    assert pytree.tree_leaves(slice(1, 8, 2)) == [slice(1, 8, 2)]
