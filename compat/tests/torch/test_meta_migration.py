"""Meta migration discards storage but preserves module and tensor metadata."""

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
