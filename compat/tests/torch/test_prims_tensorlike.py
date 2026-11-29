"""Public prims Tensor alias; no prims interpreter is advertised."""
import importlib
import typing

import torch


def test_prims_common_tensorlike_is_the_public_tensor_class():
    import torch._prims_common as prims
    from torch._prims_common import TensorLikeType

    assert torch._prims_common is prims
    assert importlib.import_module("torch._prims_common") is prims
    assert TensorLikeType is torch.Tensor
    assert TensorLikeType.__module__ == torch.Tensor.__module__
    assert TensorLikeType.__qualname__ == torch.Tensor.__qualname__


def test_prims_common_tensorlike_preserves_annotations_and_subclasses():
    from torch._prims_common import TensorLikeType

    def identity(value: TensorLikeType) -> TensorLikeType:
        return value

    class DerivedTensor(TensorLikeType):
        pass

    assert typing.get_type_hints(identity) == {
        "value": torch.Tensor, "return": torch.Tensor,
    }
    assert issubclass(DerivedTensor, torch.Tensor)
    assert not isinstance(object(), TensorLikeType)
    assert not isinstance([1.0], TensorLikeType)


def test_prims_common_tensorlike_accepts_real_frontend_tensors():
    from torch._prims_common import TensorLikeType

    tensor = torch.tensor([1.0, 2.0], device="cpu")
    assert isinstance(tensor, TensorLikeType)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.tolist() == [1.0, 2.0]


def test_prims_common_tensorlike_repeated_install_keeps_identity():
    from jittor.compat.torch import install
    from torch._prims_common import TensorLikeType

    assert install(torch) is torch
    from torch._prims_common import TensorLikeType as again

    assert again is TensorLikeType is torch.Tensor
