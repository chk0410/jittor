"""A minimal ``torch.fx`` for the Jittor shim: Graph, Node, GraphModule,
symbolic tracing through ``Proxy``, and an eager ``Interpreter``.

Why this exists: DeepSpeed's ``runtime.engine`` imports ``deepspeed.compile.*``
at module scope, and those modules import ``torch.fx.{Node, Graph,
GraphModule, Interpreter}`` plus ``torch.fx.node.{map_arg, map_aggregate,
Argument}``.  Without them ``import deepspeed`` -- and therefore any
``accelerate launch --use_deepspeed`` -- fails before a model is built.

The implementation keeps PyTorch's graph data model: nodes carry an ``op``
(``placeholder``/``get_attr``/``call_function``/``call_method``/
``call_module``/``output``), a ``target``, ``args``/``kwargs`` that may contain
other nodes, a ``users`` set, and ``meta``.  Graphs record the same structure
and execute them eagerly through Jittor's tensor and module operations.  It is
not a bytecode-transforming compiler: graphs are interpreted, generated
``forward`` code is plain Python over Jittor ops, and pickled/aten-level FX
artifacts from real PyTorch are not produced or consumed.

Fidelity: APPROXIMATE.  Operator, method, module and parameter access are
traced; Python control flow over proxies, variadic signatures, and keyword-only
parameters are not (they raise ``TraceError`` or ``RuntimeError`` rather than
guess).  ``Interpreter`` executes nodes eagerly against the shim's ops, so
results are correct but there is no graph compilation, shape propagation or
aten dispatch.
"""

from __future__ import absolute_import

from contextlib import contextmanager
from contextvars import ContextVar

import jittor as jt

from .graph import CodeGen, Graph, PythonCode, _Namespace
from .interpreter import GraphModule, Interpreter, Transformer
from .node import (
    Argument, Node, Target, TraceError, _get_qualified_name, _legal_ops,
    _side_effectful_functions, has_side_effect, map_aggregate, map_arg,
)
from .proxy import (
    Attribute, GraphAppendingTracer, ParameterProxy, Proxy, Tracer,
    _COPY_META_FIELDS, is_fx_tracing, wrap,
)


__all__ = [
    "Argument", "Attribute", "CodeGen", "Graph", "GraphAppendingTracer", "GraphModule",
    "Interpreter", "Node", "ParameterProxy", "Proxy", "PythonCode",
    "TraceError", "Tracer", "Transformer", "has_side_effect", "is_fx_tracing",
    "map_aggregate", "map_arg", "symbolic_trace", "wrap",
]


_public_graph_module_cls = None
_lazy_graph_module_cls = None
_use_lazy_graph = ContextVar("fx_use_lazy_graph", default=False)
_skip_lazy_graph = ContextVar("fx_skip_lazy_graph", default=False)


class _LazyGraphCodegen:
    """Defer generation of a real Python forward until code or execution is needed."""

    def recompile(self):
        self.__dict__["_compiled_forward"] = None
        self.__dict__["_lazy_python_code"] = None

    def real_recompile(self):
        if self.__dict__["_compiled_forward"] is None:
            self.__dict__["_lazy_python_code"] = super().recompile()

    @property
    def code(self):
        self.real_recompile()
        return self.__dict__["_lazy_python_code"].src

    def forward(self, *args, **kwargs):
        self.real_recompile()
        return super().forward(*args, **kwargs)

    @classmethod
    def from_graphmodule(cls, gm):
        return gm if isinstance(gm, cls) else cls(gm, gm.graph, gm._get_name())

    @staticmethod
    def force_recompile(gm):
        if isinstance(gm, _LazyGraphCodegen):
            gm.real_recompile()


@contextmanager
def _use_lazy_graph_module(should_use):
    token = _use_lazy_graph.set(bool(should_use) and not _skip_lazy_graph.get())
    try:
        yield
    finally:
        _use_lazy_graph.reset(token)


@contextmanager
def _force_skip_lazy_graph_module():
    token = _skip_lazy_graph.set(True)
    try:
        yield
    finally:
        _skip_lazy_graph.reset(token)


def _public_graph_module_class():
    if _use_lazy_graph.get() and _lazy_graph_module_cls is not None:
        return _lazy_graph_module_cls
    return _public_graph_module_cls or GraphModule


def _is_factory_graph_module(module):
    return type(module) in (GraphModule, _public_graph_module_cls, _lazy_graph_module_cls)


def _make_graph_module(*args, graph_module_cls=None, **kwargs):
    cls = graph_module_cls or _public_graph_module_class()
    return cls(*args, **kwargs)


def set_public_graph_module_class(cls, lazy_cls=None):
    """Install the nn-frontend-adapted GraphModule classes used by tracing."""
    global _public_graph_module_cls, _lazy_graph_module_cls
    _public_graph_module_cls = cls
    _lazy_graph_module_cls = lazy_cls


def symbolic_trace(root, concrete_args=None):
    """Trace a module or function and return a :class:`GraphModule`."""
    tracer = Tracer()
    graph = tracer.trace(root, concrete_args)
    if isinstance(root, jt.nn.Module):
        name = type(root).__name__
    else:
        name = getattr(root, "__name__", "GraphModule")
    return _make_graph_module(tracer.root, graph, name)
