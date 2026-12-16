"""Static guards must never coerce a value or read a Tensor."""

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import statically_known_false, statically_known_true


def test_concrete_shape_proofs():
    assert statically_known_true(2 * 3 == 6) is True
    assert statically_known_true(2 * 3 == 8) is False
    assert statically_known_false(2 * 3 == 8) is True
    assert statically_known_false(2 * 3 == 6) is False


@pytest.mark.parametrize("prover", [statically_known_true, statically_known_false])
def test_shape_proofs_refuse_runtime_truthiness(prover):
    class RuntimeValue:
        def __bool__(self):
            raise RuntimeError("shape proof evaluated a runtime value")

    for value in (1, None, torch.tensor(True), RuntimeValue()):
        with pytest.raises(AssertionError, match="Expected bool"):
            prover(value)
