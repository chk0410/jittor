"""Compile and replay a bounded FX arithmetic program as CUDA device code."""

from dataclasses import fields

from jittor.compat.triton import backend
from jittor.compat.triton.persistent_launcher import CachingAutotuner


_BLOCK = 128
_OPTIONS = {"num_warps": 4, "num_stages": 3, "enable_fp_fusion": False}


def _triton():
    triton = backend.real_triton()
    if triton is None:
        raise RuntimeError("Checked CUDA FX requires the installed Triton compiler")
    return triton


def compiler_version():
    return _triton().__version__


def _signature(arity):
    return {"out": "*fp32", **{f"x{i}": "*fp32" for i in range(arity)},
            "n": "i32", "block": "constexpr"}


def source(program):
    arity, instructions, result, _ = program
    args = ", ".join(_signature(arity))
    lines = ["import triton", "import triton.language as tl", "", "@triton.jit",
             f"def checked_fx({args}: tl.constexpr):",
             "    i = tl.program_id(0) * block + tl.arange(0, block)",
             "    in_bounds = i < n"]
    lines.extend(f"    v{i} = tl.load(x{i} + i, mask=in_bounds, other=0)" for i in range(arity))
    for slot, operation, operands in instructions:
        left = f"v{operands[0]}"
        if len(operands) == 1:
            expression = (f"(({left}.to(tl.uint32, bitcast=True) ^ "
                          "tl.full((block,), 0x80000000, tl.uint32)).to(tl.float32, bitcast=True))")
        else:
            right = f"v{operands[1]}"
            # Normal floating-point operators preserve subnormals. Compiling
            # without fusion keeps the rounding of each original FX node.
            if operation == "/":
                # Triton's precise division lowers to div.rn.ftz on CUDA.
                expression = ("tl.inline_asm_elementwise('div.rn.f32 $0, $1, $2;', '=f,f,f', "
                              f"[{left}, {right}], dtype=tl.float32, is_pure=True, pack=1)")
            else:
                expression = f"{left} {operation} {right}"
        lines.append(f"    v{slot} = {expression}")
    lines.extend([f"    tl.store(out + i, v{result}, mask=in_bounds)", ""])
    return "\n".join(lines).encode()


def _kernel(path, data):
    _triton()
    namespace = {"__name__": __name__}
    # The real file gives Triton inspect access to the generated function.
    exec(compile(data, str(path), "exec"), namespace)
    return namespace["checked_fx"]


def compile_kernel(directory, program, sm):
    data = source(program)
    path = directory / "kernel.py"
    path.write_bytes(data)
    kernel = _kernel(path, data)
    tuner = CachingAutotuner.compile(kernel, _signature(program[0]), {"block": _BLOCK},
                                    arch=sm, options=_OPTIONS)
    if backend._written_param_indices(dict(tuner.launch), program[0] + 2) != frozenset({0}):
        raise ValueError("Checked CUDA FX kernel must write only its output argument")
    (directory / "kernel.cubin").write_bytes(tuner.cubin)
    return {field.name: getattr(tuner, field.name) for field in fields(tuner) if field.name != "cubin"}


def load_kernel(directory, program, sm, recorded):
    path = directory / "kernel.py"
    data = path.read_bytes()
    if data != source(program):
        raise ValueError("Checked CUDA FX source differs from the recorded program")
    identity = recorded.copy()
    for name in ("signature", "constants", "options", "launch"):
        identity[name] = tuple(map(tuple, identity[name]))
    tuner = CachingAutotuner(cubin=(directory / "kernel.cubin").read_bytes(), **identity)
    if (tuner.arch != sm or dict(tuner.signature) != _signature(program[0])
            or dict(tuner.constants) != {"block": _BLOCK} or dict(tuner.options) != _OPTIONS):
        raise ValueError("Checked CUDA FX executable ABI differs from its recorded program")
    kernel = _kernel(path, data)
    if kernel.cache_key != tuner.source_key:
        raise ValueError("Checked CUDA FX executable differs from its recorded source")

    def execute(output, inputs):
        from .installers.cuda.graph import _record_external_graph_inputs

        _record_external_graph_inputs(inputs)
        count = output.numel()
        tuner.run(kernel, output, *inputs, count, _BLOCK, grid=((count + _BLOCK - 1) // _BLOCK,))

    return execute
