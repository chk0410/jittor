"""The import-time API surface torchao, transformers and peft touch."""
import builtins
import importlib
import io
import typing
from types import SimpleNamespace

import pytest
import torch


def test_optimizer_required_is_a_module_level_sentinel():
    from torch.optim.optimizer import Optimizer, required

    assert required is not None
    assert required is not Optimizer


def test_triton_ops_meta_reports_no_tuned_entry():
    from torch.sparse import _triton_ops_meta, SparseSemiStructuredTensor
    from torch.sparse._triton_ops_meta import get_meta, minimize, update

    assert torch.sparse is importlib.import_module("torch.sparse")
    assert torch.sparse._triton_ops_meta is _triton_ops_meta
    assert _triton_ops_meta is importlib.import_module("torch.sparse._triton_ops_meta")
    assert torch.sparse.SparseSemiStructuredTensor is SparseSemiStructuredTensor
    assert get_meta("bsr_dense_addmm", (1024, 1024)) is None
    assert update("bsr_dense_addmm", (1024, 1024), (0, "float32", 0.5), {}) is None
    with pytest.raises(NotImplementedError):
        minimize("bsr_dense_addmm", (1024,), (0, "float32", 0.5), [{}],
                 None, None, None, None)


def test_library_impl_accepts_the_torch_2_6_call_form():
    library = torch.library.Library("impl_form_probe", "FRAGMENT")
    library.define("double(Tensor x) -> Tensor")

    @torch.library.impl(library, "double", "CPU")
    def double(x):
        return x * 2

    result = torch.ops.impl_form_probe.double(torch.tensor([1.0, 2.0], device="cpu"))
    assert result.tolist() == [2.0, 4.0]


def test_custom_op_definition_matches_its_importable_type():
    def annotated(op: torch._ops.OpOverload | torch._ops.OpOverloadPacket
                  | torch._library.custom_ops.CustomOpDef):
        return op

    from torch._library.custom_ops import CustomOpDef

    assert importlib.import_module("torch._library.custom_ops") is torch._library.custom_ops
    assert torch._library.custom_ops.CustomOpDef is CustomOpDef
    assert CustomOpDef in typing.get_args(typing.get_type_hints(annotated)["op"])

    def increment(x: torch.Tensor) -> torch.Tensor:
        return x + 2

    op = torch.library.custom_op("definition_probe::increment", increment, mutates_args=())
    assert type(op) is CustomOpDef
    assert isinstance(op, CustomOpDef)
    assert not isinstance(increment, CustomOpDef)
    x = torch.tensor([3], device="cpu")
    assert not isinstance(x, CustomOpDef)
    assert op(x).tolist() == [5]
    assert torch.ops.definition_probe.increment(x).tolist() == [5]


def test_infer_schema_accepts_the_optional_scalar_union():
    from torch._library.infer_schema import infer_schema

    def op(x: torch.Tensor,
           qmin: typing.Union[int, float, bool, None] = None) -> torch.Tensor:
        return x

    schema = infer_schema(op, mutates_args={})
    assert isinstance(schema, str)
    assert schema.endswith("-> Tensor")
    assert "Scalar?" in schema


def test_signed_sub_byte_dtypes_exist():
    assert torch.int1 is not torch.int2
    assert torch.int7 is not torch.uint7


def test_pytree_register_constant_returns_the_class():
    class Constant:
        pass

    assert torch.utils._pytree.register_constant(Constant) is Constant


def test_prims_tensor_like_type_is_the_public_tensor_class():
    from torch._prims_common import TensorLikeType

    assert TensorLikeType is torch.Tensor
    assert typing.get_args(typing.Optional[TensorLikeType]) == (torch.Tensor, type(None))
    assert isinstance(torch.tensor([1]), TensorLikeType)
    assert issubclass(torch.nn.Parameter, TensorLikeType)
    assert not isinstance([1], TensorLikeType)
    assert not issubclass(int, TensorLikeType)


def test_prims_common_layout_helpers():
    from torch._prims_common import make_contiguous_strides_for, suggest_memory_format

    tensor = torch.zeros((2, 3, 4, 5))
    assert suggest_memory_format(tensor) == torch.contiguous_format
    assert make_contiguous_strides_for((2, 3)) == (3, 1)


def test_metadata_probes_propagate_runtime_errors():
    from torch._prims_common import suggest_memory_format

    class FailedMetadata:
        @property
        def shape(self):
            raise RuntimeError("tensor metadata read failed")

        @property
        def dtype(self):
            raise RuntimeError("tensor metadata read failed")

    invalid = SimpleNamespace()
    assert suggest_memory_format(invalid) == torch.contiguous_format
    assert not torch._has_compatible_shallow_copy_type(invalid, invalid)

    tensor = FailedMetadata()
    with pytest.raises(RuntimeError, match="tensor metadata read failed"):
        suggest_memory_format(tensor)
    with pytest.raises(RuntimeError, match="tensor metadata read failed"):
        torch._has_compatible_shallow_copy_type(tensor, tensor)


def test_functional_collectives_are_identity_in_one_process():
    from torch.distributed._functional_collectives import all_reduce, wait_tensor

    tensor = torch.tensor([1.0, 2.0])
    assert all_reduce(tensor) is tensor
    assert wait_tensor(tensor) is tensor


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_functional_collectives_copy_single_rank_buffers(device):
    from torch.distributed import _functional_collectives as collectives

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    source = torch.tensor([1.0, 2.0, 3.0], device=device)
    stacked = torch.zeros((1, 3), device=device)
    reduced = torch.zeros_like(source)
    assert collectives.all_gather_into_tensor(stacked, source) is stacked
    assert collectives.reduce_scatter_tensor(reduced, stacked) is reduced
    assert reduced.tolist() == [1.0, 2.0, 3.0]
    assert collectives.wait_tensor(collectives.AsyncCollectiveTensor(reduced)) is reduced
    if device == "cuda":
        assert stacked.location() == reduced.location() == "device"


def test_functional_collectives_refuse_multi_rank_requests_without_mutation(monkeypatch):
    from jittor.compat import functional_collectives as owner
    from torch.distributed import _functional_collectives as collectives

    source = torch.tensor([1.0, 2.0, 3.0], device="cpu")
    output = torch.zeros_like(source)
    ops = torch.ops._c10d_functional
    assert ops.all_gather_into_tensor.default(source, 1, "world") is source
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        ops.all_gather_into_tensor.default(source, 2, "world")
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        ops.reduce_scatter_tensor.default(source, "sum", 2, "world")
    legacy = torch.ops.c10d_functional
    assert legacy.all_gather_into_tensor.default(source, "", [0], 1) is source
    assert legacy.wait_tensor.default(source) is source
    assert ops.wait_tensor.default(source) is source
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        legacy.all_gather_into_tensor.default(source, "", [0, 1], 2)
    with pytest.raises(NotImplementedError, match="c10d.scatter_ is not supported"):
        torch.ops.c10d.scatter_.default(output, source)
    two_rank_group = SimpleNamespace(size=lambda: 2)
    with pytest.raises(NotImplementedError, match="single-process.*group_size=2"):
        collectives.all_gather_into_tensor(output, source, two_rank_group)
    assert output.tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="output shape"):
        collectives.all_gather_into_tensor(torch.zeros((2, 3), device="cpu"), source)
    monkeypatch.setattr(owner, "_world_size", lambda: 2)
    with pytest.raises(NotImplementedError, match="single-process.*world_size=2"):
        collectives.all_reduce(source)
    with pytest.raises(NotImplementedError, match="single-process.*world_size=2"):
        ops.all_gather_into_tensor.default(source, 1, "world")


@pytest.mark.parametrize("namespace", ["_c10d_functional", "c10d", "c10d_functional"])
def test_unknown_collective_has_no_dispatch_entry(namespace):
    with pytest.raises(AttributeError, match="not_a_registered_collective"):
        getattr(torch.ops, namespace).not_a_registered_collective


def test_onnx_and_nn_import_helpers_use_their_existing_owners():
    from jittor.compat.torch.installers import compiler
    from jittor.ops.tuples import _pair
    from torch.nn.modules.batchnorm import BatchNorm2d
    from torch.nn.modules.instancenorm import InstanceNorm2d
    from torch.nn.modules.utils import _pair as published_pair
    from torch.onnx.symbolic_helper import parse_args

    assert parse_args is compiler._api_onnx_parse_args
    assert torch.onnx.register_custom_op_symbolic is compiler._api_onnx_register_custom_op_symbolic
    assert published_pair is _pair
    assert BatchNorm2d is torch.nn.BatchNorm2d
    assert InstanceNorm2d is torch.nn.InstanceNorm2d


def test_aten_overload_falls_back_to_the_eager_function():
    tensor = torch.tensor([1.0, 2.0])
    out = torch.ops.aten.empty_like.default(tensor)
    assert tuple(out.shape) == (2,)


def test_inductor_config_holds_the_tuning_default():
    from torch._inductor.config import max_autotune_gemm_search_space

    assert max_autotune_gemm_search_space == "DEFAULT"


def test_fx_aten_sym_size_reports_tensor_metadata_and_validates_dimension():
    tensor = torch.zeros((2, 3)).transpose(0, 1)
    assert torch.ops.aten.sym_size.default(tensor) == [3, 2]
    assert type(torch.ops.aten.sym_size.int(tensor, 0)) is int
    assert torch.ops.aten.sym_size.int(self=tensor, dim=-1) == 2
    assert torch.ops.aten.sym_size.default(torch.tensor(0)) == []
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.ops.aten.sym_size.int(tensor, 2)
    with pytest.raises(RuntimeError, match="Expected an int"):
        torch.ops.aten.sym_size.int(tensor, 1.0)
    with pytest.raises(RuntimeError, match="Expected a Tensor"):
        torch.ops.aten.sym_size.int(1, 0)


def test_fx_autograd_get_data_attr_preserves_real_storage_and_its_own_version():
    tensor = torch.arange(24, dtype=torch.float32).reshape(4, 6).requires_grad_()
    view = tensor[:, 1:4].transpose(0, 1)
    read = torch._C._autograd._get_data_attr
    alias = read(view)
    assert not alias.requires_grad and alias.grad_fn is None
    assert alias.data_ptr() == view.data_ptr()
    assert alias.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
    assert alias.storage_offset() == view.storage_offset() == 1
    assert alias.stride() == view.stride() == (1, 6)
    initial = view._version, alias._version
    alias.add_(100)
    assert bool(torch.all(view >= 100))
    assert (view._version, alias._version) == (initial[0], initial[1] + 1)
    with pytest.raises(TypeError, match="expects a Tensor"):
        read(1)


@pytest.mark.parametrize("shape,strides,expected_bytes", [
    ((3, 2), (1, 3), 24), ((2, 3), (5, 1), 32),
    ((2, 0), (7, 5), 0), ((3, 2), (0, 1), 8), ((), (), 4),
])
def test_empty_strided_owns_requested_physical_storage(shape, strides, expected_bytes):
    tensor = torch.empty_strided(shape, strides, dtype=torch.float32, requires_grad=True)
    assert tensor.shape == shape and tensor.stride() == strides
    assert tensor.untyped_storage().nbytes() == expected_bytes
    assert tensor.is_leaf and tensor.requires_grad and tensor._base is None
    with torch.no_grad():
        if strides == (0, 1):
            # The allocation intentionally aliases all rows. A non-overlapping
            # row write verifies that storage without testing the separate
            # overlapping fill operator contract.
            tensor[0].fill_(3)
        else:
            tensor.fill_(3)
    assert bool(torch.all(tensor == 3))


def test_empty_strided_materializes_layout_and_rejects_bad_arguments():
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    result = torch.empty_strided((2, 3), (1, 2))
    result.copy_(source)
    assert result.data_ptr() != source.data_ptr()
    assert torch.equal(result, source) and result.stride() == (1, 2)
    assert torch.empty_strided((0, 2), (-1, 3)).stride() == (6, 3)
    with pytest.raises(RuntimeError, match="same rank"):
        torch.empty_strided((2, 3), (1,))
    with pytest.raises(RuntimeError, match="negative dimension"):
        torch.empty_strided((2, -3), (1, 2))
    with pytest.raises(RuntimeError, match="overflowed"):
        torch.empty_strided((2,), (1 << 62,))
    with pytest.raises(TypeError):
        torch.empty_strided((2, 3), (1.5, 2))



@pytest.mark.parametrize(
    ("cpuinfo", "expected"),
    [
        ("flags: sse avx512_bf16\nflags: avx512_bf16 avx2", True),
        ("flags: sse avx512_bf16\nflags: avx2", False),
        ("flags: avx512_bf16_disabled", False),
        ("Features: fp asimd bf16", False),
        ("flags", False),
        (None, False),
    ],
)
def test_cpu_avx512_bf16_reports_actual_os_enabled_features(monkeypatch, cpuinfo, expected):
    original_open = builtins.open

    def open_cpuinfo(path, *args, **kwargs):
        if path != "/proc/cpuinfo":
            return original_open(path, *args, **kwargs)
        if cpuinfo is None:
            raise FileNotFoundError(path)
        return io.StringIO(cpuinfo)

    monkeypatch.setattr(builtins, "open", open_cpuinfo)
    cpu = importlib.import_module("torch.cpu")
    assert torch.cpu is cpu
    assert cpu._is_avx512_bf16_supported() is expected
