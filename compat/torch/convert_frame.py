"""Bytecode hooks for successfully compiled, checked Python functions."""

import ast
import inspect
import itertools
import sys
import weakref
from collections import OrderedDict
from threading import RLock
from types import CodeType, MethodType


_hooks = OrderedDict()
_hooks_lock = RLock()
_hook_ids = itertools.count()
_dispatch_ids = itertools.count()


class _HookHandle:
    def __init__(self, identifier):
        self.id = identifier

    def remove(self):
        with _hooks_lock:
            _hooks.pop(self.id, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def register_bytecode_hook(hook):
    """Register a callback receiving the real original and transformed code."""
    if not callable(hook):
        raise TypeError("A bytecode hook must be callable")
    with _hooks_lock:
        handle = _HookHandle(next(_hook_ids))
        _hooks[handle.id] = hook
    return handle


class _FrameIntercepted(BaseException):
    pass


def _probe_frame():
    return None


def _intercept_frame(function, code, args, kwargs):
    def observer(frame, event, unused):
        if event == "call" and frame.f_code is code:
            raise _FrameIntercepted(frame)
        return None

    sys.settrace(observer)
    try:
        function(*args, **kwargs)
    except _FrameIntercepted as intercepted:
        return intercepted.args[0]
    finally:
        sys.settrace(None)
    raise RuntimeError("The checked bytecode hook could not intercept the Python call")


def _capture_frame(function, code, args, kwargs):
    if (sys.implementation.name != "cpython" or sys.gettrace() is not None
            or sys.getprofile() is not None):
        raise NotImplementedError("Checked bytecode hooks require an untraced CPython thread")
    _intercept_frame(_probe_frame, _probe_frame.__code__, (), {})
    return _intercept_frame(function, code, args, kwargs)


def _signature_of_code(code):
    count = code.co_argcount + code.co_kwonlyargcount
    calling_flags = (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS | inspect.CO_GENERATOR
                     | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR)
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags & calling_flags, code.co_varnames[:count], code.co_freevars, code.co_cellvars)


def _make_dispatch_code(function, original, dispatcher_name):
    signature = inspect.signature(function, follow_wrapped=False)
    positional_only = []
    positional = []
    keyword_only = []
    call_args = []
    call_keywords = []
    for name, parameter in signature.parameters.items():
        argument = ast.arg(arg=name)
        variable = ast.Name(id=name, ctx=ast.Load())
        if parameter.kind is parameter.POSITIONAL_ONLY:
            positional_only.append(argument)
            call_args.append(variable)
        elif parameter.kind is parameter.POSITIONAL_OR_KEYWORD:
            positional.append(argument)
            call_args.append(variable)
        elif parameter.kind is parameter.KEYWORD_ONLY:
            keyword_only.append(argument)
            call_keywords.append(ast.keyword(arg=name, value=variable))
        else:
            raise TypeError("Checked bytecode hooks require a fixed argument list")
    arguments = ast.arguments(posonlyargs=positional_only, args=positional, vararg=None,
                              kwonlyargs=keyword_only, kw_defaults=[None] * len(keyword_only),
                              kwarg=None, defaults=[])
    call = ast.Call(func=ast.Name(id=dispatcher_name, ctx=ast.Load()),
                    args=call_args, keywords=call_keywords)
    forward = ast.FunctionDef(name="forward", args=arguments, body=[ast.Return(value=call)],
                              decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[forward], type_ignores=[]))
    code = compile(module, __file__, "exec")
    generated = next(value for value in code.co_consts if isinstance(value, CodeType))
    if _signature_of_code(generated) != _signature_of_code(original):
        raise RuntimeError("The transformed code does not preserve the original calling convention")
    return generated.replace(co_name=original.co_name)


def _compile(frame, transformed, hooks):
    """Run registered hooks with the live captured frame during transformation."""
    original = frame.f_code
    for hook in hooks:
        replacement = hook(original, transformed)
        if replacement is not None:
            if not isinstance(replacement, CodeType) or _signature_of_code(replacement) != _signature_of_code(original):
                raise TypeError("A bytecode hook must preserve the original calling convention")
            transformed = replacement
    return transformed


def _release_dispatch(namespace, name, dispatcher):
    if namespace.get(name) is dispatcher:
        del namespace[name]


def publish_checked_bytecode(function, compiled, original_code, args, kwargs):
    """Publish actual replacement code after the checked artifact has run."""
    with _hooks_lock:
        hooks = tuple(_hooks.values())
    if not hooks:
        return None

    bound = type(function) is MethodType
    body = function.__func__ if bound else function
    if body.__code__ is not original_code:
        raise RuntimeError("The original Python code changed before bytecode publication")
    with _hooks_lock:
        namespace = body.__globals__
        dispatcher_name = f"__jittor_checked_dispatch_{next(_dispatch_ids)}"
        while dispatcher_name in namespace:
            dispatcher_name = f"__jittor_checked_dispatch_{next(_dispatch_ids)}"
    transformed = _make_dispatch_code(body, original_code, dispatcher_name)
    frame = _capture_frame(function, original_code, args, kwargs)
    compiled_ref = weakref.ref(compiled)
    owner_ref = weakref.ref(function.__self__) if bound else None

    def dispatch(*call_args, **call_kwargs):
        target = compiled_ref()
        if target is None:
            raise RuntimeError("The owner of this compiled bytecode has been released")
        if owner_ref is not None:
            if not call_args or call_args[0] is not owner_ref():
                raise RuntimeError("Compiled bytecode was called with a different receiver")
            call_args = call_args[1:]
        return target(*call_args, **call_kwargs)

    with _hooks_lock:
        if dispatcher_name in namespace:
            raise RuntimeError("The generated compiled dispatch slot changed unexpectedly")
        namespace[dispatcher_name] = dispatch
    try:
        transformed = _compile(frame, transformed, hooks)
    except BaseException:
        _release_dispatch(namespace, dispatcher_name, dispatch)
        raise
    weakref.finalize(compiled, _release_dispatch, namespace, dispatcher_name, dispatch)
    return transformed
