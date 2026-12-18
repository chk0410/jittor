"""Local, forward-only compiler entry points for a checked CPU FX graph."""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from threading import local
from types import ModuleType

from .aot_artifact import CheckedFxArtifact, _compile_metadata, _key, _program, compile_checked_fx


_LOCAL_INDUCTOR_POLICY = dict(
    fx_graph_cache=True, fx_graph_remote_cache=False, force_disable_caches=False,
    max_autotune=False, coordinate_descent_tuning=False,
)


class ScopedCompilerConfig(ModuleType):
    """Validate these private boolean flags and isolate nested overrides."""

    def __init__(self, name, **defaults):
        super().__init__(name)
        self._defaults = defaults
        self._overrides = ContextVar(name, default={})

    def __getattr__(self, name):
        if name in self._defaults:
            return self._overrides.get().get(name, self._defaults[name])
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self.__dict__.get("_defaults", {}):
            self._validate({name: value})
            self._defaults[name] = value
        else:
            super().__setattr__(name, value)

    def _validate(self, changes):
        for name, value in changes.items():
            if name not in self._defaults:
                raise NotImplementedError(f"Checked FX does not implement compiler option {name!r}")
            if type(value) is not bool:
                raise TypeError(f"Compiler option {name!r} requires a bool")

    @contextmanager
    def patch(self, arg1=None, arg2=None, **kwargs):
        if isinstance(arg1, str):
            changes = {arg1: arg2}
            changes.update(kwargs)
        else:
            if arg2 is not None:
                raise TypeError("Unexpected value without a compiler option name")
            changes = dict(arg1 or {}, **kwargs)
        self._validate(changes)
        token = self._overrides.set({**self._overrides.get(), **changes})
        try:
            yield
        finally:
            self._overrides.reset(token)

    def save_config_portable(self):
        return {**self._defaults, **self._overrides.get()}


def inductor_config():
    return ScopedCompilerConfig("torch._inductor.config", **_LOCAL_INDUCTOR_POLICY)


def functorch_config():
    return ScopedCompilerConfig(
        "torch._functorch.config", bundled_autograd_cache=False,
        enable_autograd_cache=False, enable_remote_autograd_cache=False,
        autograd_cache_normalize_inputs=False,
    )


_TLS = local()


class TracingContext:
    """The active static input contract of a checked FX compilation."""

    def __init__(self, inputs):
        self.shape_env = tuple(tuple(tensor.shape) for tensor in inputs)

    @classmethod
    def try_get(cls):
        return getattr(_TLS, "tracing_context", None)

    @contextmanager
    def activate(self):
        previous = self.try_get()
        _TLS.tracing_context = self
        try:
            yield
        finally:
            _TLS.tracing_context = previous


class AOTAutogradCache:
    """Own the forward-only cache-key subset of AOTAutograd's private ABI."""

    @staticmethod
    def _get_shape_env():
        context = TracingContext.try_get()
        return None if context is None else context.shape_env

    @classmethod
    def key(cls, graph, inputs, config, compiler_config_extra=None):
        import torch

        if config is not None or compiler_config_extra is not None:
            raise NotImplementedError("Checked FX supports forward-only AOT cache keys")
        policy = torch._functorch.config.save_config_portable()
        normalized = policy.pop("autograd_cache_normalize_inputs")
        cls.check_policy(policy)
        artifact = _compile_metadata(graph, inputs)
        names = [] if normalized else [node.target for node in graph.graph.nodes if node.op == "placeholder"]
        key = _key({"artifact": artifact, "inputs": names,
                    "policy": torch._inductor.config.save_config_portable()})
        return key, [f"Checked CPU FX: {key}"]

    @staticmethod
    def check_policy(policy):
        for name, enabled in policy.items():
            if enabled and name != "autograd_cache_normalize_inputs":
                raise NotImplementedError(f"Checked forward-only FX does not implement {name}")


def autograd_cache_key(graph, example_inputs, config, compiler_config_extra=None):
    return AOTAutogradCache.key(graph, example_inputs, config, compiler_config_extra)


def compiled_fx_graph_hash(graph, example_inputs):
    metadata = _compile_metadata(graph, example_inputs)
    return _key(metadata), metadata


def graph_returns_tuple(graph):
    import torch

    return _program(graph, torch)[3]


def compile_fx_inner(graph, example_inputs):
    import torch

    cache_root = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not cache_root:
        raise ValueError("Checked FX compilation requires TORCHINDUCTOR_CACHE_DIR")
    expected, _ = torch._inductor.codecache.compiled_fx_graph_hash(graph, example_inputs)
    artifact = compile_checked_fx(graph, example_inputs, cache_root)
    if artifact._fx_graph_cache_key != expected:
        raise RuntimeError("Checked FX executable identity differs from its graph key")
    return artifact


def compile_fx(graph, example_inputs, *, inner_compile=None, config_patches=None):
    import torch

    config = torch._inductor.config
    autograd_cache = torch._functorch._aot_autograd.autograd_cache
    autograd_cache.AOTAutogradCache.check_policy(torch._functorch.config.save_config_portable())
    with config.patch(config_patches), TracingContext(example_inputs).activate():
        policy = config.save_config_portable()
        if policy != _LOCAL_INDUCTOR_POLICY:
            raise NotImplementedError("Checked FX requires the local, untuned CPU executable cache")
        autograd_cache.autograd_cache_key(graph, example_inputs, None)
        torch._inductor.codecache.FxGraphCache._check_can_cache(graph, example_inputs)
        compiler = compile_fx_inner if inner_compile is None else inner_compile
        artifact = compiler(graph, example_inputs)
        if not isinstance(artifact, CheckedFxArtifact):
            raise TypeError("Checked FX compiler must return a validated executable artifact")
        return artifact.unboxed
