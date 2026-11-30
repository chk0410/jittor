"""Submodule imports refer to the existing executable public normalization types."""
import numpy as np
import pytest
import torch
from torch.nn.modules import instancenorm


@pytest.mark.parametrize('name', ['InstanceNorm1d', 'InstanceNorm2d', 'InstanceNorm3d'])
def test_submodule_export_is_public_type(name):
    cls = getattr(instancenorm, name)
    assert cls is getattr(torch.nn, name)
    assert isinstance(cls(2, affine=False), instancenorm._InstanceNorm)


@pytest.mark.parametrize('name,shape', [('InstanceNorm1d', (2, 2, 4)),
                                        ('InstanceNorm2d', (2, 2, 2, 2)),
                                        ('InstanceNorm3d', (2, 2, 2, 2, 2))])
def test_existing_public_implementation_executes_real_normalization(name, shape):
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    axes = tuple(range(2, len(shape)))
    expected = (values - values.mean(axis=axes, keepdims=True)) / np.sqrt(values.var(axis=axes, keepdims=True) + 1e-5)
    result = getattr(instancenorm, name)(2, affine=False)(torch.tensor(values, device='cpu'))
    np.testing.assert_allclose(result.detach().numpy(), expected, rtol=1e-5, atol=1e-5)
