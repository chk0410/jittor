"""Persist a checked CPU or CUDA FX partition as a native executable artifact."""

import ctypes
import errno
import hashlib
import json
import math
import operator
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .cache_identity import CacheBase, _canonical_bytes, _file_sha256, torch_key
from .fx import Node, _is_factory_graph_module
from .strict_fullgraph import _lower_fx


_FORMAT = 1
_ENTRY = b"def call(inputs):\n    return execute(inputs)\n"
_OPERATORS = {operator.add: "+", operator.sub: "-", operator.mul: "*", operator.truediv: "/"}


def _tensor_shape(tensor, torch, device_type, *, examples=False):
    from .compiler_metadata import _CompilerFakeTensor

    if type(tensor) is not torch.Tensor and not (examples and isinstance(tensor, _CompilerFakeTensor)):
        raise TypeError(f"Checked AOT artifacts require {device_type} float32 tensors")
    shape = tuple(tensor.shape)
    if (tensor.device.type != device_type or tensor.dtype is not torch.float32 or tensor.requires_grad
            or not shape or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or not tensor.is_contiguous() or tensor.storage_offset() != 0):
        raise ValueError(f"Checked AOT artifacts require nonempty contiguous {device_type} float32 tensors without gradients")
    return shape


def _program(graph, torch):
    if not _is_factory_graph_module(graph) or graph._has_hooks() or "forward" in vars(graph):
        raise ValueError("Checked AOT compilation requires a native FX graph without hooks")
    signature, lowered, *_ = _lower_fx(graph, torch, False)
    inputs = (node for node in lowered.graph.nodes if node.op == "placeholder")
    values = {node: index for index, node in enumerate(inputs)}
    instructions = []
    for node in lowered.graph.nodes:
        if node.op == "placeholder":
            continue
        if node.op == "output":
            value, = node.args
            is_tuple = isinstance(value, tuple)
            outputs = value if is_tuple else (value,)
            if len(outputs) != 1:
                raise ValueError("Checked AOT compilation requires a single computed tensor")
            return len(signature.parameters), instructions, values[outputs[0]], is_tuple
        operation = "-" if node.target is operator.neg else _OPERATORS.get(node.target)
        if (node.op != "call_function" or operation is None
                or any(not isinstance(arg, Node) or arg not in values for arg in node.args)):
            raise ValueError("Checked AOT compilation only supports tensor arithmetic")
        result = len(values)
        instructions.append([result, operation, [values[arg] for arg in node.args]])
        values[node] = result
    raise ValueError("Checked AOT compilation requires an FX output")


def _source(program, count):
    arity, instructions, result, _ = program
    lines = ['extern "C" void execute(const float *const *inputs, float *out) {',
             f"    for (long long i = 0; i < {count}; ++i) {{"]
    lines.extend(f"        const float v{k} = inputs[{k}][i];" for k in range(arity))
    for result_slot, operation, operands in instructions:
        expression = (f"{operation}v{operands[0]}" if len(operands) == 1
                      else f"v{operands[0]} {operation} v{operands[1]}")
        lines.append(f"        const float v{result_slot} = {expression};")
    lines.extend([f"        out[i] = v{result};", "    }", "}"])
    return "\n".join(lines) + "\n"


def _runtime_identity(target):
    device_type = target["device"]["type"]
    if device_type not in ("cpu", "cuda") or target["version"]["os"] != "Linux":
        raise NotImplementedError("Checked AOT artifacts compile for Linux CPU and CUDA")
    runtime = [target["hash"], torch_key().hex(), _file_sha256(Path(__file__))]
    if device_type == "cuda":
        from .cuda_fx_artifact import compiler_version

        runtime.append(compiler_version())
    return runtime


def _key(metadata):
    return hashlib.sha256(_canonical_bytes(metadata)).hexdigest()


class CheckedFxArtifact:
    """A checked boxed callable backed by an executable CPU or CUDA artifact."""

    def __init__(self, directory, metadata, cuda_execute=None):
        import torch

        shape = tuple(metadata["shape"])
        arity, _, _, returns_tuple = metadata["program"]
        device_type = "cpu" if cuda_execute is None else "cuda"
        if cuda_execute is None:
            library = ctypes.CDLL(str(directory / "kernel.so"))
            execute_native = library.execute
            pointer_array = ctypes.c_void_p * arity
            execute_native.argtypes = [pointer_array, ctypes.c_void_p]
            execute_native.restype = None

        def execute(inputs):
            import jittor as jt
            from jittor._runtime.amp_context import torch_autocast_active

            if type(inputs) is not list or len(inputs) != arity:
                raise ValueError("Checked AOT artifacts expect a boxed list of the recorded arity")
            if any(_tensor_shape(tensor, torch, device_type) != shape for tensor in inputs):
                raise ValueError("Checked AOT artifact input shape differs from the recorded shape")
            if torch_autocast_active() or jt.flags.amp_reg:
                raise RuntimeError("Checked AOT artifacts do not support autocast")
            if any(tensor.device != inputs[0].device for tensor in inputs):
                raise ValueError("Checked AOT artifact inputs must share a device")
            output = torch.empty(shape, dtype=torch.float32, device=inputs[0].device)
            if cuda_execute is None:
                addresses = pointer_array(*(tensor.data_ptr() for tensor in inputs))
                execute_native(addresses, output.data_ptr())
            else:
                cuda_execute(output, inputs)
            return (output,)

        entry = directory / "wrapper.py"
        namespace = {"execute": execute}
        exec(compile(_ENTRY, str(entry), "exec"), namespace)
        self.current_callable = namespace["call"]
        self._fx_graph_cache_key = directory.name
        self.returns_tuple = returns_tuple

    def __call__(self, inputs):
        return self.current_callable(inputs)

    def unboxed(self, *inputs):
        outputs = self(list(inputs))
        return outputs if self.returns_tuple else outputs[0]


class CompiledFxGraphConstantsWithGm:
    """Bind lookup to the FX source used by the caller."""

    def __init__(self, gm):
        self.gm = gm


class FxGraphCache:
    @staticmethod
    def _get_shape_env():
        from .legacy_fx_compiler import AOTAutogradCache

        return AOTAutogradCache._get_shape_env()

    @staticmethod
    def _check_can_cache(graph, example_inputs):
        _compile_metadata(graph, example_inputs)

    @staticmethod
    def _lookup_graph(key, example_inputs, local, remote_cache, constants, evaluate_guards=None):
        """Check the exact static graph and input ABI before loading a local artifact."""
        if not local or remote_cache is not None or evaluate_guards is not None:
            raise NotImplementedError("Checked FX cache lookup supports local static artifacts")
        cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if not cache_dir:
            raise ValueError("Checked FX cache lookup requires TORCHINDUCTOR_CACHE_DIR")
        metadata = _compile_metadata(constants.gm, example_inputs)
        shape_env = FxGraphCache._get_shape_env()
        if type(shape_env) is tuple and shape_env != tuple(tuple(arg.shape) for arg in example_inputs):
            return None, {"cache_state": "miss"}
        if not _valid_key(key):
            raise ValueError("Invalid checked FX artifact key")
        manifest = Path(cache_dir) / key / "manifest.json"
        if not manifest.is_file():
            return None, {"cache_state": "miss"}
        stored = json.loads(manifest.read_bytes())["metadata"]
        recipe = stored.get("recipe")
        source_key = _key(metadata)
        if key != source_key and (recipe is None or recipe.get("source") != source_key):
            return None, {"cache_state": "miss"}
        return load_checked_fx(cache_dir, key), {"cache_state": "hit"}


def _valid_key(key):
    return type(key) is str and re.fullmatch("[0-9a-f]{64}", key) is not None


def load_checked_fx(cache_dir, key):
    """Load a compiled partition from the caller-owned cache without lowering or recompiling."""
    if not _valid_key(key):
        raise ValueError("Invalid checked FX artifact key")
    directory = Path(cache_dir).resolve() / key
    record = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    metadata = record["metadata"]
    target = CacheBase.get_system()
    if (metadata["format"] != _FORMAT or _key(metadata) != key
            or metadata["runtime"] != _runtime_identity(target)):
        raise ValueError("Checked FX artifact identity does not match this process")
    cuda = target["device"]["type"] == "cuda"
    payload = "kernel.cubin" if cuda else "kernel.so"
    if (directory.joinpath("wrapper.py").read_bytes() != _ENTRY
            or _file_sha256(directory / payload) != record["kernel_sha256"]):
        raise ValueError("Checked FX artifact files differ from their recorded contents")
    if cuda:
        from .cuda_fx_artifact import load_kernel

        execute = load_kernel(directory, metadata["program"], metadata["sm"], record["launch"])
        return CheckedFxArtifact(directory, metadata, cuda_execute=execute)
    return CheckedFxArtifact(directory, metadata)


def _compile_metadata(graph, examples, *, recipe=None):
    import torch

    target = CacheBase.get_system()
    device = target["device"]
    runtime = _runtime_identity(target)
    program = _program(graph, torch)
    arity, _, _, _ = program
    if arity == 0 or len(examples) != arity:
        raise ValueError("FX inputs do not match the partition signature")
    device_type = device["type"]
    shapes = [_tensor_shape(value, torch, device_type, examples=True) for value in examples]
    shape = shapes[0]
    if any(other != shape for other in shapes):
        raise ValueError("Checked AOT arithmetic requires equal input shapes")
    if math.prod(shape) >= 2**63:
        raise ValueError("Checked AOT partition exceeds the native index range")
    metadata = {"format": _FORMAT, "runtime": runtime, "shape": shape, "program": program}
    if device_type == "cuda":
        if math.prod(shape) > 2**31 - 128:
            raise ValueError("Checked CUDA FX partition exceeds the device index range")
        if any(value.device != examples[0].device for value in examples):
            raise ValueError("Checked CUDA FX examples must share a device")
        major, minor = device["capability"]
        metadata["sm"] = major * 10 + minor
    if recipe is not None:
        metadata["recipe"] = recipe
    return metadata


def compile_checked_fx(graph, examples, cache_dir, *, recipe=None):
    """Lower the bounded arithmetic partition and publish its executable files."""
    import jittor as jt

    metadata = _compile_metadata(graph, examples, recipe=recipe)
    key = _key(metadata)
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    final_directory = root / key
    if final_directory.exists():
        return load_checked_fx(root, key)
    with tempfile.TemporaryDirectory(prefix=".checked-fx-", dir=root) as temporary:
        staging = Path(temporary)
        record = {"metadata": metadata}
        if "sm" in metadata:
            from .cuda_fx_artifact import compile_kernel

            record["launch"] = compile_kernel(staging, metadata["program"], metadata["sm"])
            library = staging / "kernel.cubin"
        else:
            source = staging / "kernel.cc"
            source.write_text(_source(metadata["program"], math.prod(metadata["shape"])), encoding="utf-8")
            library = staging / "kernel.so"
            try:
                subprocess.run(
                    [jt.compiler.build_config.cc_path, "-std=c++11", "-O2", "-fno-fast-math",
                     "-ffp-contract=off", "-fPIC", "-shared", str(source), "-o", str(library)],
                    check=True, capture_output=True, text=True,
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Native checked FX compilation failed: {error.stderr}") from error
        staging.joinpath("wrapper.py").write_bytes(_ENTRY)
        record["kernel_sha256"] = _file_sha256(library)
        staging.joinpath("manifest.json").write_bytes(_canonical_bytes(record))
        # The trust boundary is the owner's compilation cache. Publish the whole
        # entry at once, and reuse a validated winner if another process raced.
        try:
            os.rename(staging, final_directory)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
    return load_checked_fx(root, key)
