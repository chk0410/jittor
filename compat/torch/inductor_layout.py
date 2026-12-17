"""Concrete layout lowering for Jittor's checked FX compiler."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .fx import Node


def get_stride_order(stride, shape_env=None):
    """Return ranks from inner to outer, with inner dimensions winning ties."""
    stride = tuple(stride)
    if any(type(step) is not int or step < 0 for step in stride):
        raise NotImplementedError("Jittor layout lowering requires concrete nonnegative strides")
    dimensions = sorted(range(len(stride)), key=lambda dim: (stride[dim], -dim))
    order = [0] * len(stride)
    for rank, dim in enumerate(dimensions):
        order[dim] = rank
    return order


class IRNode:
    """A tensor layout in a lowered graph, before a concrete input is bound."""

    def get_size(self):
        return self.size

    def get_stride(self):
        return self.stride


@dataclass(frozen=True)
class TensorInput(IRNode):
    size: tuple
    stride: tuple

    @classmethod
    def from_tensor(cls, tensor):
        return cls(tuple(tensor.shape), tuple(tensor.stride()))

    def materialize(self, tensor):
        if tuple(tensor.shape) != self.size or tuple(tensor.stride()) != self.stride:
            raise RuntimeError("Jittor layout input changed after lowering")
        return tensor


@dataclass(frozen=True)
class _LayoutCopy(IRNode):
    source: IRNode
    stride: tuple

    @property
    def size(self):
        return self.source.size

    def materialize(self, tensor):
        import torch

        value = self.source.materialize(tensor)
        if value.requires_grad:
            raise NotImplementedError("Jittor layout lowering does not handle autograd")
        output = torch.empty_strided(self.size, self.stride, dtype=value.dtype, device=value.device)
        return output.copy_(value)


class ExternKernel:
    @classmethod
    def require_stride_order(cls, value, order, allow_padding=False):
        """Retain matching layouts, or plan an independent dense copy."""
        if not isinstance(value, IRNode):
            raise TypeError("Jittor layout lowering expects a tensor IR node")
        if allow_padding:
            raise NotImplementedError("Jittor layout lowering does not support padding")
        shape, stride = value.get_size(), value.get_stride()
        if (len(shape) != len(stride)
                or any(type(length) is not int or length < 0 for length in shape)):
            raise NotImplementedError("Jittor layout lowering requires concrete sizes")
        get_stride_order(stride)
        order = tuple(order)
        if any(type(rank) is not int for rank in order) or sorted(order) != list(range(len(shape))):
            raise ValueError("Jittor layout lowering requires a stride permutation")
        dimensions = sorted(range(len(shape)), key=order.__getitem__)
        significant = tuple(stride[dim] for dim in dimensions if shape[dim] != 1)
        if significant == tuple(sorted(significant)):
            return value
        contiguous = [0] * len(shape)
        width = 1
        for dim in dimensions:
            contiguous[dim] = width
            width *= max(shape[dim], 1)
        return _LayoutCopy(value, tuple(contiguous))


_graph = ContextVar("jittor_inductor_graph")


class _Virtualized:
    @property
    def graph(self):
        try:
            return _graph.get()
        except LookupError as error:
            raise RuntimeError("No Jittor layout graph is active") from error

    @contextmanager
    def set_graph_handler(self, graph):
        previous = _graph.set(graph)
        try:
            yield
        finally:
            _graph.reset(previous)


V = _Virtualized()


def constrain_to_fx_strides(fx_node, *args, **kwargs):
    import torch

    def constrain(value, fx_value):
        meta = fx_value.meta.get("val") if isinstance(fx_value, Node) else fx_value
        if isinstance(value, IRNode) and isinstance(meta, torch.Tensor):
            return ExternKernel.require_stride_order(
                value, get_stride_order(meta.stride(), V.graph.sizevars.shape_env))
        if isinstance(value, dict) and isinstance(meta, dict):
            return {key: constrain(item, meta[key]) for key, item in value.items()}
        if isinstance(value, (tuple, list)) and isinstance(meta, (tuple, list)):
            return type(value)(constrain(item, fx_item) for item, fx_item in zip(value, meta))
        return value

    return (tuple(constrain(value, fx_value) for value, fx_value in zip(args, fx_node.args)),
            {key: constrain(value, fx_node.kwargs[key]) for key, value in kwargs.items()})
