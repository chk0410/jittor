"""Meta migration discards storage but preserves module and tensor metadata."""

import operator
import weakref

import pytest
import torch


def test_module_to_meta_preserves_roles_and_original_alias():
    layer = torch.nn.Linear(3, 2)
    layer.weight.grad = torch.ones_like(layer.weight)
    layer.register_buffer("indices", torch.arange(4), persistent=False)
    original = layer.weight
    alias = original.detach()
    before = alias.clone()
    assert layer.to("meta", dtype=torch.float64) is layer
    assert isinstance(layer.weight, torch.nn.Parameter)
    assert layer.weight.shape == (2, 3)
    assert layer.weight.is_meta and layer.bias.is_meta and layer.indices.is_meta
    assert layer.weight.requires_grad and layer.weight.grad.is_meta
    assert layer.weight.dtype == layer.weight.grad.dtype == torch.float64
    assert layer.indices.dtype == torch.int64
    assert "indices" not in layer.state_dict()
    assert layer.weight.data_ptr() == layer.weight.untyped_storage().data_ptr() == 0
    assert layer.weight.untyped_storage().nbytes() == 48
    torch.testing.assert_close(original, before)
    torch.testing.assert_close(alias, before)
    with pytest.raises(NotImplementedError, match="no data"):
        layer.weight.to("cpu")
    assert layer.weight.is_meta


def test_to_meta_does_not_keep_original_parameter_and_to_empty_reloads():
    net = torch.nn.Linear(2, 2, bias=False)
    original = weakref.ref(net.weight)
    state = {"weight": torch.tensor([[1., 2.], [3., 4.]])}
    net.to(device=torch.device("meta"))
    assert original() is None
    assert net.to_empty(device="cpu") is net
    assert not net.weight.is_meta and net.weight.requires_grad
    net.load_state_dict(state)
    torch.testing.assert_close(net(torch.tensor([[2., 3.]])), torch.tensor([[8., 18.]]))


def test_meta_tensor_move_retains_dense_strides_and_cannot_read_values():
    tensor = torch.arange(24.).reshape(4, 6).T
    meta = tensor.to("meta")
    assert meta.shape == tensor.shape and meta.stride() == tensor.stride()
    assert meta.storage_offset() == 0
    assert meta.to(dtype=meta.dtype) is meta
    assert meta.to(dtype=torch.int8).dtype == torch.int8
    assert meta.detach().is_meta and meta.clone().is_meta
    with pytest.raises((TypeError, RuntimeError)):
        meta.numpy()
    with pytest.raises(RuntimeError):
        meta.item()


def test_meta_to_empty_preserves_noncontiguous_weight_layout():
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.arange(24.).reshape(4, 6).T)
    original_stride = layer.weight.stride()
    layer.to("meta")
    assert layer.weight.stride() == original_stride
    layer.to_empty(device="cpu")
    assert layer.weight.stride() == original_stride and not layer.weight.is_meta


def test_meta_storage_cannot_be_rebound_to_real_data():
    from jittor.compat.torch.meta_conversion import is_metadata_only

    real = torch.arange(8)
    meta = real.to("meta")
    assert is_metadata_only(meta)
    for method in ("set_", "fill_", "sum"):
        with pytest.raises(NotImplementedError, match="No meta implementation"):
            getattr(meta, method)
    assert meta.data_ptr() == 0 and meta.shape == real.shape


@pytest.mark.parametrize(
    "make_input, expected_stride",
    [
        (lambda: torch.ones(2, 3), (3, 1)),
        (lambda: torch.ones(3, 2).T, (1, 2)),
        (lambda: torch.ones(3, 1).T, (3, 1)),
        (lambda: torch.ones(0, 3), (3, 1)),
        (lambda: torch.tensor(-2.0), ()),
    ],
)
def test_meta_neg_preserves_storage_free_output_layout(make_input, expected_stride):
    meta = make_input().to("meta")
    for negate in (operator.neg, torch.neg, torch.negative, torch.ops.aten.neg.default,
                   lambda value: value.neg(), lambda value: value.negative()):
        result = negate(meta)
        assert result is not meta
        assert result.is_meta and result.dtype == torch.float32 and result.shape == meta.shape
        assert result.stride() == expected_stride and result.storage_offset() == 0
        assert result.data_ptr() == result.untyped_storage().data_ptr() == 0
        with pytest.raises(RuntimeError, match="meta"):
            result.item()


def test_callable_fullgraph_runs_storage_free_fx_negation():
    def negate(value):
        return -value

    def backend(graph, examples):
        meta_args = [value.to("meta") for value in examples]
        output, = torch.fx.Interpreter(graph).run(*meta_args)
        metadata.append((output.device.type, tuple(output.shape), output.stride(), output.data_ptr()))
        return torch.compile(graph, fullgraph=True, backend="jittor")

    metadata = []
    compiled = torch.compile(negate, fullgraph=True, dynamic=False, backend=backend)
    example = torch.tensor([[1.0, -2.0], [3.0, -4.0]])
    torch.testing.assert_close(compiled(example), torch.neg(example))
    torch.testing.assert_close(compiled(-example), example)
    assert metadata == [("meta", (2, 2), (2, 1), 0)]


def test_meta_neg_rejects_unsupported_metadata_before_touching_storage():
    meta = torch.ones(2, 3).to("meta")
    out = torch.zeros(2, 3)
    with pytest.raises(NotImplementedError, match="does not support out"):
        torch.neg(meta, out=out)
    torch.testing.assert_close(out, torch.zeros(2, 3))
    with pytest.raises(NotImplementedError, match="without gradients"):
        torch.neg(meta.requires_grad_(True))
    with pytest.raises(NotImplementedError, match="float32"):
        torch.neg(torch.ones(2, dtype=torch.float64).to("meta"))
    ambiguous = (
        torch.arange(6.).as_strided((2, 1, 3), (1, 99, 2)),
        torch.arange(6.).as_strided((2, 1, 1, 3), (3, 0, 1, 1)),
    )
    for value in ambiguous:
        with pytest.raises(NotImplementedError, match="physical axis order"):
            torch.neg(value.to("meta"))
