"""Concrete lowering must produce the requested storage, never a metadata alias."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import ir, lowering
from torch._inductor.virtualized import V


def test_stride_order_preserves_native_inner_first_ties():
    assert ir.get_stride_order((32, 8, 8, 1)) == [3, 2, 1, 0]
    assert ir.get_stride_order((24, 1, 8, 2)) == [3, 0, 2, 1]
    assert ir.get_stride_order(()) == []


def test_shape_and_storage_change_are_not_silently_reused():
    value = torch.arange(12, dtype=torch.float32).view(3, 4)
    concrete = ir.TensorInput.from_tensor(value)
    assert ir.ExternKernel.require_stride_order(concrete, [1, 0]) is concrete
    transposed = ir.ExternKernel.require_stride_order(concrete, [0, 1])
    result = transposed.materialize(value)
    assert result.stride() == (1, 3)
    assert torch.equal(result, value)
    assert result.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    result[2, 1].fill_(99)
    assert value[2, 1].item() == 9
    with pytest.raises(RuntimeError, match="changed after lowering"):
        transposed.materialize(value.view(4, 3))
    with pytest.raises(ValueError, match="stride permutation"):
        ir.ExternKernel.require_stride_order(concrete, [0, 0])


def test_singleton_strides_do_not_force_a_copy():
    value = torch.arange(12, dtype=torch.float32).view(3, 1, 4)
    concrete = ir.TensorInput.from_tensor(value)
    assert ir.ExternKernel.require_stride_order(concrete, [1, 2, 0]) is concrete


def test_fx_stride_contract_and_graph_handler_restore():
    value = torch.arange(12, dtype=torch.float32).view(3, 4)
    meta = torch.empty_strided((3, 4), (1, 3))
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = meta
    opaque = graph.placeholder("opaque")
    opaque.meta["val"] = object()
    call = graph.call_function(torch.add, (source, opaque), {"other": source})
    concrete = ir.TensorInput.from_tensor(value)
    outer = SimpleNamespace(sizevars=SimpleNamespace(shape_env=None))
    inner = SimpleNamespace(sizevars=SimpleNamespace(shape_env=None))
    with V.set_graph_handler(outer):
        with V.set_graph_handler(inner):
            assert V.graph is inner
            args, kwargs = lowering.constrain_to_fx_strides(call, concrete, concrete, other=concrete)
        assert V.graph is outer
    with pytest.raises(RuntimeError, match="No Jittor layout graph"):
        _ = V.graph
    assert args[1] is concrete
    assert torch.equal(args[0].materialize(value), value)
    assert args[0].get_stride() == kwargs["other"].get_stride() == (1, 3)
