"""CPU behavior of schema-driven higher-order operator functionalization."""
import unittest

import torch


class TestAutoFunctionalized(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from torch._higher_order_ops.auto_functionalize import auto_functionalized
        cls.hop = staticmethod(auto_functionalized)
        library = cls.library = torch.library.Library("compat_functionalize_regression", "DEF")
        library.define("update(Tensor(a!) dst, Tensor value, *, float gain=2.) -> (Tensor, Tensor)")
        library.define("clear(Tensor(a!) dst, Tensor(b!)? next_value) -> ()")
        library.define("shift(Tensor(a!)[] values, int step) -> ()")

        def update(dst, value, *, gain=2.0):
            dst.add_(value * gain)
            return dst + 1.0, dst + 2.0

        def clear(dst, next_value):
            dst.zero_()
            if next_value is not None:
                next_value.fill_(7.0)

        def shift(values, step):
            for index, value in enumerate(values):
                value.add_(step + index)

        for name, implementation in (("update", update), ("clear", clear), ("shift", shift)):
            library.impl(name, implementation, "CPU")
        cls.ops = torch.ops.compat_functionalize_regression

    def test_transpose_and_original_alias_remain_intact(self):
        self.assertIs(torch.ops.higher_order.auto_functionalized, self.hop)
        backing = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
        view = backing.t()
        original_stride = view.stride()
        original_ptr = view.data_ptr()
        first, second, mutated = self.hop(self.ops.update.default, dst=view, value=view)
        torch.testing.assert_close(mutated, 3 * view)
        torch.testing.assert_close(first, mutated + 1)
        torch.testing.assert_close(second, mutated + 2)
        self.assertEqual(mutated.stride(), original_stride)
        self.assertNotEqual(mutated.data_ptr(), original_ptr)
        self.assertEqual(view.data_ptr(), original_ptr)
        torch.testing.assert_close(backing, torch.arange(1, 13, dtype=torch.float32).reshape(3, 4))

    def test_void_returns_and_optional_mutable_input(self):
        original = torch.ones(3)
        result, mutated, other = self.hop(self.ops.clear.default, next_value=None, dst=original)
        self.assertIsNone(result)
        self.assertIsNone(other)
        torch.testing.assert_close(original, torch.ones(3))
        torch.testing.assert_close(mutated, torch.zeros(3))

    def test_mutable_list_clones_each_element(self):
        value = torch.ones(3)
        result, shifted = self.hop(self.ops.shift.default, values=[value, value], step=4)
        self.assertIsNone(result)
        torch.testing.assert_close(value, torch.ones(3))
        torch.testing.assert_close(shifted[0], torch.full((3,), 5.0))
        torch.testing.assert_close(shifted[1], torch.full((3,), 6.0))
        self.assertNotEqual(shifted[0].data_ptr(), shifted[1].data_ptr())

    def test_fx_preserves_single_higher_order_node_and_executable_outputs(self):
        from torch.fx import symbolic_trace
        from torch._ops import HigherOrderOperator

        hop, op = self.hop, self.ops.update.default

        def apply(value):
            a, _, updated = hop(op, dst=value, value=value, gain=1.0)
            return a + updated

        self.assertIsInstance(hop, HigherOrderOperator)
        graph = symbolic_trace(apply)
        nodes = [node for node in graph.graph.nodes if node.target is hop]
        self.assertEqual(len(nodes), 1)
        self.assertIs(nodes[0].args[0], op)
        values = torch.tensor([2.0, 4.0])
        torch.testing.assert_close(graph(values), torch.tensor([9.0, 17.0]))
        torch.testing.assert_close(values, torch.tensor([2.0, 4.0]))

    def test_invalid_layout_and_unregistered_op_are_rejected_without_writes(self):
        from torch._higher_order_ops.auto_functionalize import can_auto_functionalize

        value = torch.ones(2, 3)
        self.assertFalse(can_auto_functionalize(torch.add))
        with self.assertRaises(NotImplementedError):
            self.hop(torch.add, dst=value)
        view = value[:, ::2]
        with self.assertRaisesRegex(NotImplementedError, "layout"):
            self.hop(self.ops.clear.default, dst=view, next_value=None)
        torch.testing.assert_close(value, torch.ones(2, 3))
