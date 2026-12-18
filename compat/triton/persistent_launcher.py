"""Persist a selected Triton specialization and replay it through the CUDA bridge."""

import hashlib
import re
from dataclasses import astuple, dataclass

from . import backend


_SUPPORTED_TYPE = re.compile(r"(?:\*(?:fp16|bf16|fp32|i32)|i32|i64|constexpr)")
_LAUNCH_FIELDS = (
    "name", "num_warps", "shared", "scratch", "scratch_align", "has_scratch",
    "profile_scratch", "profile_scratch_align", "has_profile_scratch",
    "launch_cooperative_grid", "launch_pdl", "has_tensordesc", "n_ptx_params", "ttir",
)


def _key(jitfn):
    source_key = getattr(jitfn, "cache_key", None)
    if not isinstance(source_key, str) or not source_key:
        raise TypeError("Triton persistent launch requires a JITFunction with a source identity")
    return source_key


def _configuration(signature, constants, options):
    if not signature or any(not isinstance(name, str) or not name.isidentifier()
                            or not isinstance(kind, str) or not _SUPPORTED_TYPE.fullmatch(kind)
                            for name, kind in signature.items()):
        raise NotImplementedError("Unsupported persistent Triton argument signature")
    if {name for name, kind in signature.items() if kind == "constexpr"} != set(constants):
        raise ValueError("Persistent Triton constants must match the constexpr arguments")
    if any(type(value) is not int for value in constants.values()):
        raise NotImplementedError("Persistent Triton constants must be integers")
    for name, value in options.items():
        if name == "enable_fp_fusion" and type(value) is bool:
            continue
        if name in ("num_warps", "num_stages") and type(value) is int and value > 0:
            continue
        raise NotImplementedError(f"Unsupported persistent Triton compiler option {name!r}")
    return tuple(signature.items()), tuple(sorted(constants.items())), tuple(sorted(options.items()))


def _digest(source_key, arch, signature, constants, options, launch, cubin):
    identity = repr((source_key, arch, signature, constants, options, launch)).encode("utf-8")
    digest = hashlib.sha256(identity)
    digest.update(cubin)
    return digest.hexdigest()


@dataclass(frozen=True)
class CachingAutotuner:
    """A selected single-config CUDA executable; autotuning is outside this scope."""

    source_key: str
    arch: int
    signature: tuple
    constants: tuple
    options: tuple
    launch: tuple
    cubin: bytes
    digest: str

    def __post_init__(self):
        self._verify()

    @classmethod
    def compile(cls, jitfn, signature, constants, *, arch, options=None):
        if type(arch) is not int or arch < 50:
            raise ValueError("Persistent Triton compilation requires a CUDA SM target")
        stated = _configuration(signature, constants, options or {})
        source_key = _key(jitfn)
        with backend._compile_lock:
            info = backend._compile_target(jitfn, signature, constants, options, arch, ())
        cubin = bytes(info["cubin"])
        launch = tuple((field, info[field]) for field in _LAUNCH_FIELDS)
        digest = _digest(source_key, arch, *stated, launch, cubin)
        return cls(source_key, arch, *stated, launch, cubin, digest)

    def _verify(self):
        if type(self.cubin) is not bytes or not self.cubin.startswith(b"\x7fELF"):
            raise ValueError("Invalid persistent Triton cubin")
        fields = astuple(self)
        if self.digest != _digest(*fields[:-1]):
            raise ValueError("Persistent Triton executable differs from its recorded digest")
        stated = _configuration(dict(self.signature), dict(self.constants), dict(self.options))
        if stated != (self.signature, self.constants, self.options) or type(self.arch) is not int or self.arch < 50:
            raise ValueError("Invalid persistent Triton specialization")
        if tuple(name for name, _ in self.launch) != _LAUNCH_FIELDS:
            raise ValueError("Invalid persistent Triton launcher metadata")
        info = dict(self.launch)
        if any(info[name] for name in ("scratch", "profile_scratch", "launch_cooperative_grid",
                                       "launch_pdl", "has_tensordesc")):
            raise NotImplementedError("Persistent Triton does not support this CUDA launcher ABI")
        expected = sum(kind != "constexpr" for _, kind in self.signature)
        expected += info["has_scratch"] + info["has_profile_scratch"]
        if info["n_ptx_params"] != expected:
            raise ValueError("Persistent Triton cubin parameter layout does not match its signature")

    def prepare_for_pickle(self):
        # Launch state is process-local to the bridge, not part of this artifact.
        self._verify()

    def __reduce__(self):
        return type(self), astuple(self)

    def _for_launch(self, signature, constants, options, arch):
        stated = _configuration(signature, constants, options or {})
        if stated != (self.signature, self.constants, self.options) or arch != self.arch:
            raise ValueError("Persistent Triton launch does not match the compiled specialization")
        return {**dict(self.launch), "cubin": self.cubin}

    def run(self, jitfn, *args, grid, **kwargs):
        import jittor as jt

        if _key(jitfn) != self.source_key:
            raise ValueError("Persistent Triton source differs from the compiled kernel")
        if backend.current_batch() is not None:
            raise NotImplementedError("Persistent Triton cannot enqueue into a deferred launch batch")
        kwargs = dict(self.options, **kwargs)
        token = backend._persistent_compilation.set((jitfn, self))
        try:
            if jt.core.graph_capture_active():
                if not backend._try_graph_node_launch(jitfn, args, kwargs, grid):
                    raise backend.JittorTritonError("This persistent Triton kernel cannot be recorded in the CUDA graph")
                return None
            return backend.run(jitfn, args, kwargs, grid)
        finally:
            backend._persistent_compilation.reset(token)
