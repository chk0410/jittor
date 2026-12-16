"""Schema-driven functionalization for registered mutable Torch operators."""

import ast
import inspect
import re
from functools import lru_cache

import jittor as jt

from ..transaction import set_attr
from .frontend import clone
from .fx.proxy import _find_proxy
from .library import HigherOrderOperator, _RegisteredOp


_SCHEMA = re.compile(r"[^()]+\((.*)\)\s*->\s*(.+)")
_MUTABLE_TENSOR = re.compile(r"Tensor\([A-Za-z_]\w*!\)(\??(?:\[\]\??)?)")
_SCHEMA_DELIMITERS = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[][(){},]""")
_MISSING_DEFAULT = object()


def _schema_items(text):
    start = depth = 0
    for match in _SCHEMA_DELIMITERS.finditer(text):
        token = match.group()
        if token in ("(", "[", "{"):
            depth += 1
        elif token in (")", "]", "}"):
            depth -= 1
        elif token == "," and not depth:
            yield text[start:match.start()].strip()
            start = match.end()
    if text[start:].strip():
        yield text[start:].strip()


@lru_cache(maxsize=256)
def _parse_schema(schema):
    match = _SCHEMA.fullmatch(schema)
    if match is None:
        raise NotImplementedError("auto_functionalized requires a registered operator schema")
    arguments, returns = match.groups()
    returns = returns.strip()
    result_types = list(_schema_items(returns[1:-1])) if returns.startswith("(") and returns.endswith(")") else [returns]
    if returns not in ("()", "None", "NoneType") and any(
        re.fullmatch(r"Tensor(?:\s+\w+)?", item) is None for item in result_types
    ):
        raise NotImplementedError("auto_functionalized requires independent Tensor returns or no return")
    parameters = []
    mutable = []
    for item in _schema_items(arguments):
        if item == "*":
            continue
        declaration, separator, default = item.partition("=")
        kind, name = declaration.strip().rsplit(None, 1)
        default_value = inspect.Parameter.empty
        if separator:
            try:
                default_value = ast.literal_eval(default.strip())
            except (ValueError, SyntaxError):
                default_value = _MISSING_DEFAULT
        parameters.append(inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY,
                                            default=default_value))
        if "!" in kind:
            tensor = _MUTABLE_TENSOR.fullmatch(kind)
            if tensor is None:
                raise NotImplementedError("unsupported mutable argument: " + declaration)
            mutable.append((name, tensor.group(1)))
    if not mutable:
        raise NotImplementedError("auto_functionalized requires at least one mutable argument")
    # The higher-order operator reserves one slot for a void return.
    return inspect.Signature(parameters), tuple(mutable), max(1, len(result_types))


def _operator_schema(op):
    if not isinstance(op, _RegisteredOp) or op.namespace in ("aten", "prim", "prims"):
        raise NotImplementedError("auto_functionalized requires a registered custom operator")
    if not isinstance(op._schema, str) or op.has_kernel_for_dispatch_key("Functionalize"):
        raise NotImplementedError("operator does not expose an eligible mutable schema")
    return _parse_schema(op._schema)


def can_auto_functionalize(op):
    try:
        _operator_schema(op)
    except (NotImplementedError, ValueError):
        return False
    return True


def _clone_tensor(value, optional):
    if value is None and optional:
        return None
    if not isinstance(value, jt.Var):
        raise TypeError("auto_functionalized mutable arguments must be tensors")
    result = clone(value, memory_format="preserve_format")
    if tuple(result.stride()) != tuple(value.stride()):
        raise NotImplementedError("auto_functionalized cannot preserve this mutable tensor layout")
    return result


def _clone_mutable(value, suffix):
    if "[]" not in suffix:
        return _clone_tensor(value, suffix == "?")
    if value is None and suffix.endswith("?"):
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError("auto_functionalized expected a list of mutable tensors")
    return [_clone_tensor(member, suffix.startswith("?")) for member in value]


class _AutoFunctionalized(HigherOrderOperator):
    """Call the real kernel on copies of its schema-declared mutable inputs."""

    __module__ = "torch.ops.higher_order"
    __name__ = "auto_functionalized"

    def __call__(self, _mutable_op, /, **kwargs):
        signature, mutable, num_returns = _operator_schema(_mutable_op)
        bound = signature.bind(**kwargs)
        bound.apply_defaults()
        if any(value is _MISSING_DEFAULT for value in bound.arguments.values()):
            raise NotImplementedError("unsupported auto_functionalized schema default")

        proxy = _find_proxy(bound.arguments)
        if proxy is not None:
            result = proxy.tracer.create_proxy(
                "call_function", self, (_mutable_op,), bound.arguments)
            return tuple(result[index] for index in range(num_returns + len(mutable)))

        updated = []
        for name, suffix in mutable:
            cloned = _clone_mutable(bound.arguments[name], suffix)
            bound.arguments[name] = cloned
            updated.append(cloned)
        output = _mutable_op(**bound.arguments)
        original = output if isinstance(output, tuple) else (output,)
        return (*original, *updated)


auto_functionalized = _AutoFunctionalized()

def install_auto_functionalize(ctx):
    parent = ctx.registry.ensure("torch._higher_order_ops", package=True)
    module = ctx.registry.ensure("torch._higher_order_ops.auto_functionalize")
    set_attr(module, "auto_functionalized", auto_functionalized, ctx)
    set_attr(module, "can_auto_functionalize", can_auto_functionalize, ctx)
    set_attr(parent, "auto_functionalized", auto_functionalized, ctx)
    higher_order = ctx.registry.target_namespace.ops.higher_order
    set_attr(higher_order, "auto_functionalized", auto_functionalized, ctx)
