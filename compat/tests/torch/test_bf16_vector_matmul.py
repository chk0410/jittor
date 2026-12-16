"""A GEMV rounds once, after summing full-precision BF16 products."""

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("rank", [4, 8, 2048])
def test_bf16_vector_matrix_fp32_accumulation(rank):
    rng = np.random.default_rng(12)
    x = torch.tensor(rng.integers(0, 256, rank).astype(np.float32) / 256,
                     dtype=torch.bfloat16)
    w = torch.tensor(rng.integers(0, 256, (704, rank)).astype(np.float32) / 256,
                     dtype=torch.bfloat16)
    expected = (x.float() @ w.float().T).to(torch.bfloat16)
    for result in (x @ w.T, w @ x):
        assert result.dtype == torch.bfloat16
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_bf16_vector_matrix_operand_gradients():
    x = torch.tensor([1., 2.], dtype=torch.bfloat16, requires_grad=True)
    w = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16, requires_grad=True)
    for result in (x @ w.T, w @ x):
        dx, dw = torch.autograd.grad(result.float().sum(), (x, w), create_graph=True)
        torch.testing.assert_close(dx, torch.tensor([4., 6.], dtype=x.dtype))
        torch.testing.assert_close(dw, torch.tensor([[1., 2.], [1., 2.]], dtype=w.dtype))
        second, = torch.autograd.grad(dx.float().sum(), w)
        torch.testing.assert_close(second, torch.ones_like(w))
