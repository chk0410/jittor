"""Local, forward-only compiler entry points for a checked CPU or CUDA FX graph."""

import copy
import os
from contextlib import contextmanager
from contextvars import ContextVar
from threading import local
from types import ModuleType

from .aot_artifact import CheckedFxArtifact, _compile_metadata, _key, _program, compile_checked_fx


_LOCAL_INDUCTOR_POLICY = dict(
    fx_graph_cache=True, fx_graph_remote_cache=False, force_disable_caches=False,
    max_autotune=False, coordinate_descent_tuning=False,
    enable_auto_functionalized_v2=False, size_asserts=False, alignment_asserts=False,
    scalar_asserts=False, nan_asserts=False, epilogue_fusion=True,
    **{"cpp.dynamic_threads": True},
)
_GRAPH_PASSES = ("pre_grad_custom_pass", "post_grad_custom_post_pass")
_COMBO_KERNEL_OPTIONS = ("combo_kernels", "benchmark_combo_kernel")


class ScopedCompilerConfig(ModuleType):
    """Validate these private boolean flags and isolate nested overrides."""

    def __init__(self, name, **defaults):
        super().__init__(name)
        self._defaults = {name: self._copy(value) for name, value in defaults.items()}
        self._overrides = ContextVar(name, default={})

    def __getattr__(self, name):
        if name in self._defaults:
            return self._overrides.get().get(name, self._defaults[name])
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self.__dict__.get("_defaults", {}):
            self._validate({name: value})
            self._defaults[name] = self._copy(value)
        else:
            super().__setattr__(name, value)

    @staticmethod
    def _copy(value):
        return value.copy() if isinstance(value, list) else value

    def _validate(self, changes):
        for name, value in changes.items():
            if name not in self._defaults:
                raise NotImplementedError(f"Checked FX does not implement compiler option {name!r}")
            if name == "_cache_config_ignore_prefix":
                if type(value) is not list or any(type(prefix) is not str or not prefix for prefix in value):
                    raise TypeError("Compiler cache ignore prefixes must be a list of nonempty strings")
            elif name in _GRAPH_PASSES:
                if value is not None and (not callable(value) or not callable(getattr(value, "uuid", None))):
                    raise TypeError(f"Compiler option {name!r} requires a graph pass with a UUID")
            elif type(value) is not bool:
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
        values = {name: self._copy(value) for name, value in changes.items()}
        token = self._overrides.set({**self._overrides.get(), **values})
        try:
            yield
        finally:
            self._overrides.reset(token)

    def settings(self):
        return {**self._defaults, **self._overrides.get()}

    def save_config_portable(self, *, ignore_private_configs=True, readonly_values=False):
        values = self.settings()
        prefixes = tuple(values.get("_cache_config_ignore_prefix", []))
        if ignore_private_configs:
            prefixes += ("_",)
        return {
            name: value if readonly_values else self._copy(value)
            for name, value in values.items() if not name.startswith(prefixes)
        }


def inductor_config():
    return ScopedCompilerConfig(
        "torch._inductor.config", **_LOCAL_INDUCTOR_POLICY, dce=False,
        combo_kernels=False, benchmark_combo_kernel=False,
        pre_grad_custom_pass=None, post_grad_custom_post_pass=None,
        _cache_config_ignore_prefix=[
            "pre_grad_custom_pass", "post_grad_custom_post_pass",
            "fx_graph_cache", "fx_graph_remote_cache",
        ],
    )


def functorch_config():
    return ScopedCompilerConfig(
        "torch._functorch.config", bundled_autograd_cache=False,
        enable_autograd_cache=False, enable_remote_autograd_cache=False,
        autograd_cache_normalize_inputs=False,
    )


_TLS = local()


def _mode_from_inputs(inputs):
    from .compiler_metadata import _CompilerFakeTensor

    modes = {value.fake_mode for value in inputs if isinstance(value, _CompilerFakeTensor)}
    if len(modes) > 1:
        raise ValueError("Checked FX inputs belong to different FakeTensor modes")
    return next(iter(modes), None)


def detect_fake_mode(inputs=None):
    context = TracingContext.try_get()
    mode = None if context is None else context.fake_mode
    direct = _mode_from_inputs(inputs) if inputs is not None else None
    if direct is not None and mode is not None and direct is not mode:
        raise ValueError("Checked FX tracing context and inputs disagree on the FakeTensor mode")
    return mode if direct is None else direct


class TracingContext:
    """The active static input contract of a checked FX compilation."""

    def __init__(self, inputs, recipe=None, lowered=None):
        self.shape_env = tuple(tuple(tensor.shape) for tensor in inputs)
        self.fake_mode = _mode_from_inputs(inputs)
        self.recipe = recipe
        self.lowered = lowered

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
        policy = torch._functorch.config.settings()
        normalized = policy.pop("autograd_cache_normalize_inputs")
        cls.check_policy(policy)
        artifact = _partition_metadata(graph, inputs)
        names = [] if normalized else [node.target for node in graph.graph.nodes if node.op == "placeholder"]
        key = _key({"artifact": artifact, "inputs": names,
                    "policy": torch._inductor.config.save_config_portable()})
        return key, [f"Checked FX: {key}"]

    @staticmethod
    def check_policy(policy):
        for name, enabled in policy.items():
            if enabled and name != "autograd_cache_normalize_inputs":
                raise NotImplementedError(f"Checked forward-only FX does not implement {name}")


def autograd_cache_key(graph, example_inputs, config, compiler_config_extra=None):
    return AOTAutogradCache.key(graph, example_inputs, config, compiler_config_extra)


def _partition_metadata(graph, example_inputs):
    context = TracingContext.try_get()
    recipe = context.recipe if context is not None and context.lowered is graph else None
    return _compile_metadata(graph, example_inputs, recipe=recipe)


def compiled_fx_graph_hash(graph, example_inputs):
    metadata = _partition_metadata(graph, example_inputs)
    return _key(metadata), metadata


def graph_returns_tuple(graph):
    import torch

    return _program(graph, torch)[3]


def compile_fx_inner(graph, example_inputs):
    import torch

    cache_root = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if not cache_root:
        raise ValueError("Checked FX compilation requires TORCHINDUCTOR_CACHE_DIR")
    expected, metadata = torch._inductor.codecache.compiled_fx_graph_hash(graph, example_inputs)
    artifact = compile_checked_fx(graph, example_inputs, cache_root, recipe=metadata.get("recipe"))
    if artifact._fx_graph_cache_key != expected:
        raise RuntimeError("Checked FX executable identity differs from its graph key")
    return artifact


def _apply_graph_passes(graph, inputs, callbacks, dce, combo_options):
    if not any(callbacks.values()) and not dce and not any(combo_options.values()):
        return graph, None
    source = _compile_metadata(graph, inputs)
    lowered = copy.deepcopy(graph)
    pre, post = (callbacks[name] for name in _GRAPH_PASSES)
    identities = {}
    for name, graph_pass in callbacks.items():
        if graph_pass is not None:
            identity = graph_pass.uuid()
            if type(identity) is not str or not identity:
                raise NotImplementedError(f"Checked FX graph pass {name!r} requires a stable string UUID")
            identities[name] = identity
    if pre is not None:
        if pre(lowered.graph) is not None:
            raise TypeError("Checked FX pre-grad pass must modify its graph in place")
        lowered.graph.lint()
    if dce:
        lowered.graph.eliminate_dead_code()
    _compile_metadata(lowered, inputs)
    if post is not None:
        if post(lowered.graph) is not None:
            raise TypeError("Checked FX post-grad pass must modify its graph in place")
        lowered.graph.lint()
    target = _compile_metadata(lowered, inputs)
    source_args = tuple(node.target for node in graph.graph.placeholder_nodes())
    target_args = tuple(node.target for node in lowered.graph.placeholder_nodes())
    if source_args != target_args or target["program"][3] != source["program"][3]:
        raise NotImplementedError("Checked FX passes changed the partition's call signature")
    recipe = {"source": _key(source), "passes": identities, "dce": dce}
    if any(combo_options.values()):
        # This validated arithmetic partition emits one device kernel, so
        # there are no pairs of kernels to group or benchmark.
        recipe.update(combo_options)
    return lowered, recipe


def compile_fx(graph, example_inputs, *, inner_compile=None, config_patches=None):
    import torch

    config = torch._inductor.config
    autograd_cache = torch._functorch._aot_autograd.autograd_cache
    autograd_cache.AOTAutogradCache.check_policy(torch._functorch.config.settings())
    with config.patch(config_patches):
        policy = config.settings()
        ignored = policy.pop("_cache_config_ignore_prefix")
        callbacks = {name: policy.pop(name) for name in _GRAPH_PASSES}
        for name, graph_pass in callbacks.items():
            if graph_pass is not None and not name.startswith(tuple(ignored)):
                raise NotImplementedError("Custom graph pass identity must be recorded separately")
        dce = policy.pop("dce")
        combo_options = {name: policy.pop(name) for name in _COMBO_KERNEL_OPTIONS}
        # This compiler emits a single untuned arithmetic loop. The boxed
        # entry validates its ABI independently of optional native assert code.
        # Mutable or otherwise unsupported graphs fail before executing passes.
        if policy != _LOCAL_INDUCTOR_POLICY:
            raise NotImplementedError("Checked FX requires the local, untuned executable cache")
        lowered, recipe = _apply_graph_passes(graph, example_inputs, callbacks, dce, combo_options)
        with TracingContext(example_inputs, recipe=recipe, lowered=lowered).activate():
            autograd_cache.autograd_cache_key(lowered, example_inputs, None)
            torch._inductor.codecache.FxGraphCache._check_can_cache(lowered, example_inputs)
            compiler = compile_fx_inner if inner_compile is None else inner_compile
            artifact = compiler(lowered, example_inputs)
            if not isinstance(artifact, CheckedFxArtifact):
                raise TypeError("Checked FX compiler must return a validated executable artifact")
            return artifact.unboxed
