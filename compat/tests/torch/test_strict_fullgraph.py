"""The explicit backend must compile supported code or reject the entire graph."""

import operator

import pytest
import torch


def _expression(x, *, y):
    product = x * y
    return -product + (x - 2) / 4


def test_fullgraph_cpu_replays_new_inputs_and_preserves_old_outputs():
    compiled = torch.compile(_expression, backend="jittor", fullgraph=True)
    x = torch.tensor([2., 4.])
    y = torch.tensor([3., 5.])
    first = compiled(x, y=y)
    torch.testing.assert_close(first, torch.tensor([-6., -19.5]))
    second = compiled(y, y=x)
    torch.testing.assert_close(second, torch.tensor([-5.75, -19.25]))
    torch.testing.assert_close(first, torch.tensor([-6., -19.5]))
    torch.testing.assert_close(x, torch.tensor([2., 4.]))
    # A new shape (and input alias pattern) needs a fresh capture.
    z = torch.tensor([1., 2., 3.])
    torch.testing.assert_close(compiled(z, y=z), _expression(z, y=z))
    assert compiled._graph_replay.stats == {
        "captured": 2, "replayed": 3, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_calls_backend_once_and_runs_its_compiled_result():
    class Arithmetic:
        def forward(self, *, value):
            return -value

    calls = []
    artifacts = []

    def backend(graph_module, examples):
        calls.append((graph_module, examples))
        assert torch.is_tensor(examples[0])
        output, = graph_module.graph.output_node().args
        assert isinstance(output, tuple) and len(output) == 1
        artifact = torch.compile(graph_module, backend="jittor", fullgraph=True)
        artifacts.append(artifact)
        return artifact

    compiled = torch.compile(backend=backend, fullgraph=True, dynamic=False)(Arithmetic().forward)
    first = torch.tensor([1., -2.])
    second = torch.tensor([-3., 4.])
    assert not calls
    torch.testing.assert_close(compiled(value=first), torch.tensor([-1., 2.]))
    torch.testing.assert_close(compiled(value=second), torch.tensor([3., -4.]))
    assert len(calls) == 1 and calls[0][1][0] is first
    assert artifacts[0]._graph_replay.stats["captured"] == 1
    assert artifacts[0]._graph_replay.stats["replayed"] == 2
    with pytest.raises(RuntimeError, match="shape changed"):
        compiled(value=torch.ones(3))
    assert len(calls) == 1


def test_fullgraph_callable_rejects_unsupported_code_and_options_before_backend():
    def unsupported(value):
        if value.item() > 0:
            return -value
        return value

    def backend(graph, examples):
        pytest.fail("A backend must not receive a partial or unsupported graph")

    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(unsupported, backend=backend, fullgraph=True)

    def arithmetic(value):
        return -value

    with pytest.raises(RuntimeError, match="only the guard_filter_fn option"):
        torch.compile(arithmetic, backend=backend, fullgraph=True,
                      options={"unrecognized": True})
    with pytest.raises(RuntimeError, match="static fullgraph"):
        torch.compile(arithmetic, backend=backend, fullgraph=True, dynamic=True)
    compiled = torch.compile(arithmetic, backend=backend, fullgraph=True)
    with pytest.raises(RuntimeError, match="without gradients"):
        compiled(torch.ones(2, requires_grad=True))
    with pytest.raises(RuntimeError, match="contiguous CPU"):
        compiled(torch.ones(2).to("meta"))


def test_fullgraph_callable_retries_with_a_fresh_graph_after_backend_failure():
    def arithmetic(value):
        return -value

    attempts = []

    def backend(graph_module, examples):
        attempts.append(graph_module)
        if len(attempts) == 1:
            graph_module.graph.output_node().args = ((graph_module.graph.placeholder_nodes()[0],),)
            raise ValueError("backend compilation failed")
        return torch.compile(graph_module, backend="jittor", fullgraph=True)

    compiled = torch.compile(arithmetic, backend=backend, fullgraph=True)
    value = torch.tensor([1., -2.])
    with pytest.raises(ValueError, match="backend compilation failed"):
        compiled(value)
    torch.testing.assert_close(compiled(value), torch.tensor([-1., 2.]))
    assert attempts[0] is not attempts[1]


def test_fullgraph_callable_rejects_a_noncallable_backend_result():
    def arithmetic(value):
        return -value

    compiled = torch.compile(arithmetic, backend=lambda graph, inputs: None, fullgraph=True)
    with pytest.raises(TypeError, match="backend must return a callable"):
        compiled(torch.ones(2))


def test_fullgraph_cpu_never_runs_unsupported_user_code(capsys):
    def unsupported(x):
        print("must not execute")
        return x + 1

    def branch(x):
        if x.item() > 0:
            return x * 2
        return x * 3

    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(unsupported, backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(branch, backend="jittor", fullgraph=True)
    assert capsys.readouterr().out == ""


def test_fullgraph_cpu_rejects_unsupported_inputs_options_and_capture():
    compiled = torch.compile(backend="jittor", fullgraph=True)(_expression)
    x = torch.tensor([2., 4.], requires_grad=True)
    with pytest.raises(RuntimeError, match="without gradients"):
        compiled(x, y=x)
    with pytest.raises(RuntimeError, match="equal Tensor argument shapes"):
        compiled(x.detach(), y=torch.ones(1))
    with pytest.raises(RuntimeError, match="static fullgraph"):
        torch.compile(_expression, backend="jittor", fullgraph=True, dynamic=True)
    with torch.autocast(device_type="cpu"), pytest.raises(RuntimeError, match="autocast"):
        compiled(x.detach(), y=x.detach())
    replay = compiled._graph_replay
    replay._capture_now = lambda args, kwargs: None
    with pytest.raises(RuntimeError, match="capture failed"):
        compiled(x.detach(), y=x.detach())
    assert replay.stats["rebuilt"] == 0


def test_fullgraph_backend_discovery_and_method_binding():
    from torch._dynamo.backends.registry import list_backends

    assert list_backends is torch._dynamo.list_backends
    assert list_backends() == ["eager"]
    assert list_backends(exclude_tags=()) == ["eager", "jittor"]

    class Arithmetic:
        scale = 2

        def forward(self, x):
            return x + 2

        def reads_state(self, x):
            return x + self.scale

    arithmetic = Arithmetic()
    x = torch.tensor([1., 2.])
    compiled = torch.compile(arithmetic.forward, backend="jittor", fullgraph=True)
    torch.testing.assert_close(compiled(x), torch.tensor([3., 4.]))
    assert compiled._graph_replay.stats["replayed"] == 1
    with pytest.raises(RuntimeError, match="cannot lower"):
        torch.compile(arithmetic.reads_state, backend="jittor", fullgraph=True)


def test_fullgraph_lowers_normalized_fx_reshape_and_real_arithmetic():
    from torch._inductor.fx_passes.post_grad import view_to_reshape

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    y = graph.placeholder("y")
    view = graph.call_function(torch.ops.aten.view.default, (x, [2, 2]))
    other = graph.call_function(torch.ops.aten.reshape.default, (y, [2, 2]))
    out = graph.call_function(torch.ops.aten.mul.Tensor, (view, other))
    graph.output(out)
    program = torch.fx.GraphModule({}, graph)
    view_to_reshape(program)
    compiled = torch.compile(program, backend="jittor", fullgraph=True)
    a, b = torch.arange(4, dtype=torch.float32), torch.ones(4)
    saved = compiled(a, b)
    torch.testing.assert_close(saved, a.reshape(2, 2))
    torch.testing.assert_close(compiled(a, a), a.square().reshape(2, 2))
    torch.testing.assert_close(saved, a.reshape(2, 2))
    assert compiled._graph_replay.stats["rebuilt"] == 0
    assert compiled._graph_replay.stats["replayed"] == 2
    handle = program.register_forward_hook(lambda *_: pytest.fail("compiled FX executed a hook"))
    try:
        with pytest.raises(RuntimeError, match="FX source changed"):
            compiled(a, b)
    finally:
        handle.remove()


def test_fullgraph_rejects_a_view_output_and_opaque_fx_calls():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    view = graph.call_function(torch.ops.aten.reshape.default, (x, [2, 2]))
    graph.output(view)
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(torch.fx.GraphModule({}, graph), backend="jittor", fullgraph=True)

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_method("sin", (x,)))
    with pytest.raises(RuntimeError, match="cannot lower FX node"):
        torch.compile(torch.fx.GraphModule({}, graph), backend="jittor", fullgraph=True)


def _metadata_view_graph(*, return_view=False, use_data_as_shape=False):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    width = x if use_data_as_shape else graph.call_function(torch.ops.aten.sym_size.int, (x, -1))
    left = graph.call_method("view", (x, -1, width))
    right = graph.call_function(torch.ops.aten.reshape.default, (x, (-1, width)))
    value = left if return_view else graph.call_function(torch.ops.aten.mul.Tensor, (left, right))
    graph.output(value)
    return torch.fx.GraphModule({}, graph)


def test_fullgraph_replays_views_using_only_guarded_tensor_shape():
    program = _metadata_view_graph()
    compiled = torch.compile(program, backend="jittor", fullgraph=True)
    a = torch.arange(6, dtype=torch.float32).view(2, 3)
    b = torch.arange(8, dtype=torch.float32).view(2, 4)
    first = compiled(a)
    torch.testing.assert_close(first, program(a))
    torch.testing.assert_close(compiled(a + 1), program(a + 1))
    torch.testing.assert_close(compiled(b), program(b))
    torch.testing.assert_close(first, program(a))
    assert compiled._graph_replay.stats == {
        "captured": 2, "replayed": 3, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_rejects_metadata_views_that_escape_or_depend_on_tensor_data():
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(_metadata_view_graph(return_view=True), backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="static reshape"):
        torch.compile(_metadata_view_graph(use_data_as_shape=True), backend="jittor", fullgraph=True)


def _shape_arithmetic_graph(factor=2):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    width = graph.call_function(torch.ops.aten.sym_size.int, (x, -1))
    flat_width = graph.call_function(operator.mul, (factor, width))
    view = graph.call_function(torch.ops.aten.reshape.default, (x, (1, flat_width)))
    graph.output(graph.call_function(torch.ops.aten.mul.Tensor, (view, view)))
    return torch.fx.GraphModule({}, graph)


def test_fullgraph_supports_checked_integer_shape_arithmetic():
    compiled = torch.compile(_shape_arithmetic_graph(), backend="jittor", fullgraph=True)
    for width in (3, 5):
        x = torch.arange(2 * width, dtype=torch.float32).view(2, width)
        result = compiled(x)
        reference = x.view(1, 2 * width).square()
        assert result.shape == reference.shape
        assert result.stride() == reference.stride()
        assert result.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        torch.testing.assert_close(result, reference, atol=0, rtol=0)
    assert compiled._graph_replay.stats == {
        "captured": 2, "replayed": 2, "rebuilt": 0, "graph": 0
    }


@pytest.mark.parametrize("factor", [0, -1, 2.0, True, 1 << 31])
def test_fullgraph_rejects_unsupported_shape_arithmetic_before_execution(factor):
    with pytest.raises(RuntimeError, match="checked positive factors"):
        torch.compile(_shape_arithmetic_graph(factor), backend="jittor", fullgraph=True)


def _export_style_shape_graph(*, return_view=False):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    width = graph.call_function(torch.ops.aten.sym_size.int, (x, 1))
    flat_width = graph.call_function(operator.mul, (2, width))
    view = graph.call_function(torch.ops.aten.reshape.default, (x, [1, flat_width]))
    square = graph.call_function(torch.ops.aten.mul.Tensor, (view, view))
    clone = graph.call_function(torch.ops.aten.clone.default, (square,))
    graph.output((view if return_view else clone,))
    return torch.fx.GraphModule({}, graph)


def test_fullgraph_replays_the_clone_and_tuple_from_a_shape_graph():
    compiled = torch.compile(_export_style_shape_graph(), backend="jittor", fullgraph=True)
    initial = torch.arange(6, dtype=torch.float32).view(2, 3)
    first, = compiled(initial)
    second, = compiled(initial + 1)
    assert first.untyped_storage().data_ptr() != initial.untyped_storage().data_ptr()
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    torch.testing.assert_close(first, initial.reshape(1, 6).square(), atol=0, rtol=0)
    torch.testing.assert_close(second, (initial + 1).reshape(1, 6).square(), atol=0, rtol=0)
    assert compiled._graph_replay.stats == {
        "captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_still_rejects_export_style_tuple_containing_a_view():
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(_export_style_shape_graph(return_view=True), backend="jittor", fullgraph=True)


def _rotary_join_graph(use_aten, *, invalid=None):
    graph = torch.fx.Graph()
    x, y = graph.placeholder("x"), graph.placeholder("y")
    if use_aten:
        left = graph.call_function(torch.ops.aten.unsqueeze.default, (x, -2))
        right = graph.call_function(torch.ops.aten.unsqueeze.default, (y, -2))
    else:
        left = graph.call_method("unsqueeze", (x, -2))
        right = graph.call_method("unsqueeze", (y, -2))
    sub = graph.call_function(torch.ops.aten.sub.Tensor, (left, right))
    add = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
    if invalid == "out":
        output = graph.call_function(torch.cat, ((sub, add),), {"dim": -1, "out": x})
    elif invalid == "tensor_dim":
        output = graph.call_function(torch.cat, ((sub, add), x))
    elif invalid == "view_output":
        output = left
    elif use_aten:
        joined = graph.call_function(torch.ops.aten.cat.default, ([sub, add], -1))
        output = graph.call_function(torch.ops.aten.cat.default, ([joined, right], -1))
    else:
        joined = graph.call_function(torch.cat, ((sub, add),), {"dim": -1})
        output = graph.call_function(torch.cat, ((joined, right),), {"dim": -1})
    graph.output((output,))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("use_aten", [False, True])
def test_fullgraph_replays_functional_unsqueeze_and_cat(use_aten):
    compiled = torch.compile(_rotary_join_graph(use_aten), backend="jittor", fullgraph=True)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = torch.ones_like(x)
    original = compiled(x, y)[0]
    following = compiled(x + 1, y + 3)[0]
    for a, b, out in ((x, y, original), (x + 1, y + 3, following)):
        reference = torch.cat((a - b, a + b, b), dim=-1).unsqueeze(-2)
        torch.testing.assert_close(out, reference, atol=0, rtol=0)
        assert out.stride() == reference.stride()
        assert out.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
        assert out.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {"captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0}


@pytest.mark.parametrize(
    ("invalid", "message"),
    [("out", "without an out buffer"), ("tensor_dim", "static cat dimension"),
     ("view_output", "independent storage")],
)
def test_fullgraph_refuses_unsupported_rotary_view_and_cat_routes(invalid, message):
    with pytest.raises(RuntimeError, match=message):
        torch.compile(_rotary_join_graph(False, invalid=invalid), backend="jittor", fullgraph=True)


def _read_only_linear_graph(with_bias=True, *, return_weight=False):
    graph = torch.fx.Graph()
    x, w = graph.placeholder("x"), graph.placeholder("w")
    weight_data = graph.call_function(torch._C._autograd._get_data_attr, (w,))
    bias = graph.placeholder("bias") if with_bias else None
    output = graph.call_function(torch._C._nn.linear, (x, weight_data, bias))
    graph.output((weight_data if return_weight else output,))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("with_bias", [False, True])
def test_fullgraph_linear_replays_new_read_only_weight_values(with_bias):
    compiled = torch.compile(_read_only_linear_graph(with_bias), backend="jittor", fullgraph=True)
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    w = (torch.arange(12, dtype=torch.float32) - 3).reshape(4, 3)
    b = torch.arange(4, dtype=torch.float32)
    outputs = []
    for shift in (0, 2):
        a, weights, bias = x + shift, w - shift, b + shift
        args = (a, weights, bias) if with_bias else (a, weights)
        output, = compiled(*args)
        outputs.append(output)
        expected = a @ weights.transpose(0, 1)
        if with_bias:
            expected = expected + bias
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        assert output.stride() == (4, 1)
        assert output.untyped_storage().data_ptr() not in [t.untyped_storage().data_ptr() for t in args]
    expected_first = x @ w.transpose(0, 1)
    torch.testing.assert_close(outputs[0], expected_first + b if with_bias else expected_first)
    assert compiled._graph_replay.stats == {"captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0}


def test_fullgraph_rejects_a_returned_weight_data_alias():
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(_read_only_linear_graph(return_weight=True), backend="jittor", fullgraph=True)


def _cache_row_graph(*, flatten=False, aten=False, extra_use=False, dim=0):
    graph = torch.fx.Graph()
    cache, input_positions = graph.placeholder("cache"), graph.placeholder("positions")
    positions = graph.call_method("flatten", (input_positions,)) if flatten else input_positions
    if aten:
        values = graph.call_function(torch.ops.aten.index_select.default, (cache, dim, positions))
    else:
        values = graph.call_method("index_select", (cache, dim, positions))
    if extra_use:
        values = graph.call_function(operator.add, (values, positions))
    graph.output(values)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("flatten,aten", [(False, True), (True, False)])
def test_fullgraph_replays_changed_cache_positions(flatten, aten):
    compiled = torch.compile(_cache_row_graph(flatten=flatten, aten=aten), backend="jittor", fullgraph=True)
    table = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    saved = None
    for dtype, indices in ((torch.int64, [2, 0]), (torch.int64, [1, 1]), (torch.int32, [0, 2])):
        positions = torch.tensor(indices, dtype=dtype)
        output = compiled(table, positions.reshape(1, 2) if flatten else positions)
        reference = torch.stack((table[indices[0]], table[indices[1]]))
        torch.testing.assert_close(output, reference, atol=0, rtol=0)
        assert output.stride() == (4, 1)
        assert output.untyped_storage().data_ptr() != table.untyped_storage().data_ptr()
        if saved is None:
            saved = output
    torch.testing.assert_close(saved, torch.stack((table[2], table[0])), atol=0, rtol=0)
    assert compiled._graph_replay.stats == {"captured": 2, "replayed": 3, "rebuilt": 0, "graph": 0}


def test_fullgraph_rejects_invalid_cache_positions_and_can_replay_again():
    compiled = torch.compile(_cache_row_graph(flatten=True), backend="jittor", fullgraph=True)
    table = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torch.testing.assert_close(compiled(table, torch.tensor([[2]])), table[2:3])
    for value in (-1, -(2**63), 3, 2**63 - 1):
        with pytest.raises(IndexError, match="out of bounds"):
            compiled(table, torch.tensor([[value]], dtype=torch.int64))
    with pytest.raises(RuntimeError, match="signed int32 or int64"):
        compiled(table, torch.tensor([[1.0]], dtype=torch.float32))
    torch.testing.assert_close(compiled(table, torch.tensor([[1]])), table[1:2])
    assert compiled._graph_replay.stats == {"captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0}


def test_fullgraph_limits_cache_positions_to_their_indexing_role():
    with pytest.raises(RuntimeError, match="used only for index_select"):
        torch.compile(_cache_row_graph(flatten=True, extra_use=True), backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="dimension zero"):
        torch.compile(_cache_row_graph(dim=1), backend="jittor", fullgraph=True)
    compiled = torch.compile(_cache_row_graph(), backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="a vector"):
        compiled(torch.ones(3, 4), torch.tensor([[0, 1]]))


def _rotary_cache_chunk_graph(functional, *, invalid=None):
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    positions = graph.call_method("flatten", (positions,))
    rows = graph.call_method("index_select", (cache, 0, positions))
    dim = 0 if invalid == "dimension" else -1
    chunks = (graph.call_function(torch.chunk, (rows, 2), {"dim": dim}) if functional
              else graph.call_method("chunk", (rows, 2), {"dim": dim}))
    first = graph.call_function(operator.getitem, (chunks, 0))
    second = graph.call_function(operator.getitem, (chunks, 2 if invalid == "index" else 1))
    output = graph.call_function(torch.cat, ((second, first),), {"dim": -1})
    graph.output(first if invalid == "alias" else output)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("functional", [False, True])
def test_fullgraph_reads_two_rotary_cache_chunks(functional):
    compiled = torch.compile(_rotary_cache_chunk_graph(functional), backend="jittor", fullgraph=True)
    for width in (4, 5):
        cache = torch.arange(3 * width, dtype=torch.float32).reshape(3, width)
        cut = (width + 1) // 2
        for indices in ([2, 0], [1, 2]):
            positions = torch.tensor([indices], dtype=torch.int64)
            result = compiled(cache, positions)
            rows = cache.index_select(0, positions.flatten())
            expected = torch.cat((rows[:, cut:], rows[:, :cut]), dim=-1)
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
            assert result.is_contiguous()
            assert result.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {"captured": 2, "replayed": 4, "rebuilt": 0, "graph": 0}


@pytest.mark.parametrize(
    ("invalid", "message"),
    [("dimension", "two chunks"), ("index", "fixed read-only"), ("alias", "independent storage")],
)
def test_fullgraph_rejects_unsupported_chunk_access(invalid, message):
    with pytest.raises(RuntimeError, match=message):
        torch.compile(_rotary_cache_chunk_graph(False, invalid=invalid), backend="jittor", fullgraph=True)


def test_fullgraph_rearranges_bfloat16_cache_without_changing_storage_words():
    raw = torch.tensor([[16256, -32768, 32705, 32640],
                        [16384, 0, -59, -128],
                        [15821, 16448, -32768, -16896]], dtype=torch.int16)
    data = raw.view(torch.bfloat16)
    compiled = torch.compile(_rotary_cache_chunk_graph(False), backend="jittor", fullgraph=True)
    for indices in ([[2, 0]], [[1, 2]]):
        positions = torch.tensor(indices, dtype=torch.int64)
        result = compiled(data, positions)
        reference = raw.index_select(0, positions.flatten())
        expected = torch.cat((reference[:, 2:], reference[:, :2]), dim=-1)
        assert result.dtype == torch.bfloat16
        assert torch.equal(result.view(torch.int16), expected)
        assert result.untyped_storage().data_ptr() != data.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {"captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0}


def test_fullgraph_does_not_admit_bfloat16_cache_arithmetic():
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    rows = graph.call_method("index_select", (cache, 0, positions))
    graph.output(graph.call_function(operator.add, (rows, rows)))
    compiled = torch.compile(torch.fx.GraphModule({}, graph), backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="requires float32"):
        compiled(torch.ones(3, 2, dtype=torch.bfloat16), torch.tensor([0, 2]))
    assert compiled._graph_replay.stats["captured"] == 0


def _rotary_slice_graph(cut, *, return_view=False, selector=None):
    graph = torch.fx.Graph()
    cache = graph.placeholder("cache")
    positions = graph.placeholder("positions")
    rows = graph.call_method("index_select", (cache, 0, positions))
    prefix_selector = (Ellipsis, slice(None, cut)) if selector is None else selector
    prefix = graph.call_function(operator.getitem, (rows, prefix_selector))
    tail = graph.call_function(operator.getitem, (rows, (Ellipsis, slice(cut, None))))
    output = graph.call_function(torch.cat, ((tail, prefix),), {"dim": -1})
    graph.output(prefix if return_view else output)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("width", [128, 132])
def test_fullgraph_replays_rotary_prefix_and_tail_slices(width):
    compiled = torch.compile(_rotary_slice_graph(128), backend="jittor", fullgraph=True)
    words = torch.arange(3 * width, dtype=torch.int16).reshape(3, width)
    words[0, :3] = torch.tensor([-32768, 32705, 32640], dtype=torch.int16)
    cache = words.view(torch.bfloat16)
    for indices in ([2, 0], [1, 2]):
        positions = torch.tensor(indices, dtype=torch.int64)
        out = compiled(cache, positions)
        selected = words.index_select(0, positions)
        expected = torch.cat((selected[..., 128:], selected[..., :128]), dim=-1)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out.view(torch.int16), expected)
        assert out.is_contiguous()
        assert out.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {
        "captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_rejects_returning_a_rotary_slice_view():
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(_rotary_slice_graph(128, return_view=True), backend="jittor", fullgraph=True)


@pytest.mark.parametrize("selector", [
    (Ellipsis, slice(None, None, 2)),
    (slice(None), Ellipsis),
    (Ellipsis, slice(-1, None)),
])
def test_fullgraph_rejects_other_rotary_slice_shapes(selector):
    with pytest.raises(RuntimeError, match="unit-step final-dimension"):
        torch.compile(_rotary_slice_graph(128, selector=selector), backend="jittor", fullgraph=True)


def _bounded_layout_graph(size, stride, offset, *, aten=False, escape=False):
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    if aten:
        viewed = graph.call_function(torch.ops.aten.as_strided.default, (source, size, stride, offset))
    else:
        viewed = graph.call_function(
            torch.as_strided, (source, size, stride), {"storage_offset": offset})
    result = graph.call_function(torch.cat, ((viewed, viewed), -1))
    graph.output(viewed if escape else result)
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("aten", [False, True])
def test_fullgraph_replays_bounded_noncontiguous_layout_reads(aten):
    size, stride, offset = (2, 3), (1, 2), 1
    compiled = torch.compile(_bounded_layout_graph(size, stride, offset, aten=aten),
                             backend="jittor", fullgraph=True)
    saved = None
    for multiplier in (1, 3):
        values = torch.arange(8, dtype=torch.float32) * multiplier
        expected = values.as_strided(size, stride, offset)
        result = compiled(values)
        torch.testing.assert_close(result, torch.cat((expected, expected), -1), atol=0, rtol=0)
        assert result.is_contiguous()
        assert result.untyped_storage().data_ptr() != values.untyped_storage().data_ptr()
        if saved is None:
            saved = result
    torch.testing.assert_close(saved, torch.tensor([[1., 3., 5., 1., 3., 5.],
                                                   [2., 4., 6., 2., 4., 6.]]))
    assert compiled._graph_replay.stats == {
        "captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_layout_bounds_use_the_input_span_and_allow_recovery():
    compiled = torch.compile(_bounded_layout_graph((2, 2), (1, 2), 1),
                             backend="jittor", fullgraph=True)
    # The physical Storage has eight words, but replay only owns the first four
    # logical input words. A layout that reads beyond those words is unsupported.
    values = torch.arange(8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="exceeds the logical input span"):
        compiled(values[:4])
    assert compiled._graph_replay.stats["replayed"] == 0
    result = compiled(values)
    torch.testing.assert_close(result, torch.tensor([[1., 3., 1., 3.],
                                                    [2., 4., 2., 4.]]))


@pytest.mark.parametrize("size,stride,offset", [
    ((2, 3), (1,), 0), ((2, 3), (-1, 2), 1), ((2, 3), (1, 2), -1),
])
def test_fullgraph_refuses_invalid_literal_layout(size, stride, offset):
    with pytest.raises(RuntimeError, match="nonnegative integer layout"):
        torch.compile(_bounded_layout_graph(size, stride, offset), backend="jittor", fullgraph=True)


def test_fullgraph_refuses_to_return_the_strided_alias():
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(_bounded_layout_graph((2, 3), (1, 2), 1, escape=True),
                      backend="jittor", fullgraph=True)


def test_fullgraph_strided_bfloat16_layout_preserves_words():
    graph = _bounded_layout_graph((2, 3), (1, 2), 1)
    compiled = torch.compile(graph, backend="jittor", fullgraph=True)
    bits = torch.tensor([0, -32768, 32705, -59, 32640, -128, 16256, 1], dtype=torch.int16)
    values = bits.view(torch.bfloat16)
    result = compiled(values)
    expected = bits.as_strided((2, 3), (1, 2), 1)
    assert result.dtype == torch.bfloat16
    assert torch.equal(result.view(torch.int16), torch.cat((expected, expected), -1))
    assert compiled._graph_replay.stats["replayed"] == 1


def _gdn_split_pack_graph(form, *, invalid=None):
    graph = torch.fx.Graph()
    flat_qkvz = graph.placeholder("flat_qkvz")
    qkvz = graph.call_method("view", (flat_qkvz, (-1, 2, 24)))
    sections = (4, 4, 8, 8) if invalid != "sizes" else (4, -4, 8, 8)
    if form == "method":
        split = graph.call_method("split", (qkvz, sections), {"dim": -1})
    else:
        split_op = torch.split if form == "functional" else torch.ops.aten.split_with_sizes.default
        split = graph.call_function(split_op, (qkvz, sections, -1))
    parts = [graph.call_function(operator.getitem, (split, index))
             for index in (0, 1, 2, 4 if invalid == "index" else 3)]
    packed = graph.call_function(torch.cat, (tuple(parts[:3]), -1))
    z_copy = graph.call_function(torch.cat, ((parts[3], parts[3]), -1))
    graph.output(parts[0] if invalid == "alias" else (packed, z_copy))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("form", ["method", "functional", "aten"])
def test_fullgraph_gdn_reads_fixed_split_and_repackages_bfloat16(form):
    compiled = torch.compile(_gdn_split_pack_graph(form), backend="jittor", fullgraph=True)
    previous = None
    for shift in (0, 2):
        words = torch.arange(96, dtype=torch.int16).reshape(2, 48) + shift
        words[0, :3] = torch.tensor([-32768, 32705, 32640], dtype=torch.int16)
        value = words.view(torch.bfloat16)
        packed, z_twice = compiled(value)
        q, k, v, z = words.view(2, 2, 24).split((4, 4, 8, 8), dim=-1)
        expected = (torch.cat((q, k, v), -1), torch.cat((z, z), -1))
        for output, wanted in zip((packed, z_twice), expected):
            assert output.dtype == torch.bfloat16
            assert torch.equal(output.view(torch.int16), wanted)
            assert output.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
        if previous is None:
            previous = (packed, packed.view(torch.int16).clone())
    assert torch.equal(previous[0].view(torch.int16), previous[1])
    assert compiled._graph_replay.stats == {
        "captured": 1, "replayed": 2, "rebuilt": 0, "graph": 0
    }


@pytest.mark.parametrize(
    ("invalid", "message"),
    [("sizes", "fixed split sizes"), ("index", "fixed read-only split projections"),
     ("alias", "independent storage")],
)
def test_fullgraph_gdn_declines_invalid_or_escaping_splits(invalid, message):
    with pytest.raises(RuntimeError, match=message):
        torch.compile(_gdn_split_pack_graph("functional", invalid=invalid),
                      backend="jittor", fullgraph=True)


def _packed_shape_scalar_graph(*, divide_by_derived_zero=False):
    graph = torch.fx.Graph()
    partitions = graph.placeholder("partitions", type_expr=int)
    x = graph.placeholder("x")
    width = graph.call_function(torch.ops.aten.sym_size.int, (x, -1))
    half = graph.call_function(operator.floordiv, (width, partitions))
    if divide_by_derived_zero:
        half = graph.call_function(operator.floordiv, (width, half))
    pack_width = graph.call_function(operator.add, (half, half))
    moved = graph.call_method("view", (x, (1, pack_width, -1)))
    graph.output(graph.call_function(torch.ops.aten.clone.default, (moved,)))
    return torch.fx.GraphModule({}, graph)


def test_fullgraph_replays_guarded_shape_scalar_addition_and_floor_division():
    compiled = torch.compile(_packed_shape_scalar_graph(), backend="jittor", fullgraph=True)
    words = torch.arange(16, dtype=torch.int16).reshape(2, 8)
    words[0, :3] = torch.tensor([-32768, 32705, 32640], dtype=torch.int16)
    data = words.view(torch.bfloat16)
    old_result = compiled(2, data)
    out = compiled(4, data)
    assert torch.equal(old_result.view(torch.int16), words.view(1, 8, 2))
    assert torch.equal(out.view(torch.int16), words.view(1, 4, 4))
    assert out.untyped_storage().data_ptr() != data.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {
        "captured": 2, "replayed": 2, "rebuilt": 0, "graph": 0
    }


@pytest.mark.parametrize("invalid", [0, -1, True, 2.0, 2**31])
def test_fullgraph_rejects_invalid_typed_shape_scalar_arguments(invalid):
    compiled = torch.compile(_packed_shape_scalar_graph(), backend="jittor", fullgraph=True)
    with pytest.raises(RuntimeError, match="positive integer shape inputs"):
        compiled(invalid, torch.ones(2, 8))
    assert compiled._graph_replay.stats["captured"] == 0


def test_fullgraph_protects_floor_division_by_a_derived_zero_and_recovers():
    compiled = torch.compile(_packed_shape_scalar_graph(divide_by_derived_zero=True),
                             backend="jittor", fullgraph=True)
    data = torch.arange(16, dtype=torch.float32).view(2, 8)
    with pytest.raises(RuntimeError, match="positive shape divisor"):
        compiled(16, data)
    assert compiled._graph_replay.stats["replayed"] == 0
    torch.testing.assert_close(compiled(2, data), data.view(1, 4, 4))


def _gdn_symbolic_split_graph(form):
    graph = torch.fx.Graph()
    qkvz = graph.placeholder("qkvz")
    key_dim = graph.placeholder("key_dim", type_expr=int)
    value_dim = graph.placeholder("value_dim", type_expr=int)
    tp_size = graph.placeholder("tp_size", type_expr=int)
    head_v_dim = graph.placeholder("head_v_dim", type_expr=int)
    tokens = graph.call_function(torch.ops.aten.sym_size.int, (qkvz, 0))
    key_pair = graph.call_function(operator.mul, (key_dim, 2))
    qkv_width = graph.call_function(operator.add, (key_pair, value_dim))
    qkv_width = graph.call_function(operator.floordiv, (qkv_width, tp_size))
    z_width = graph.call_function(operator.floordiv, (value_dim, tp_size))
    sections = [qkv_width, z_width]
    if form == "method":
        split = graph.call_method("split", (qkvz, sections), {"dim": -1})
    else:
        operation = torch.split if form == "functional" else torch.ops.aten.split_with_sizes.default
        split = graph.call_function(operation, (qkvz, sections, -1))
    qkv = graph.call_function(operator.getitem, (split, 0))
    z = graph.call_function(operator.getitem, (split, 1))
    shaped = graph.call_method("reshape", (z, tokens, -1, head_v_dim))
    qkv_copy = graph.call_function(torch.ops.aten.clone.default, (qkv,))
    z_copy = graph.call_function(torch.ops.aten.clone.default, (shaped,))
    graph.output((qkv_copy, z_copy))
    return torch.fx.GraphModule({}, graph)


@pytest.mark.parametrize("form", ["method", "functional", "aten"])
def test_fullgraph_gdn_replays_shape_derived_split_sections(form):
    compiled = torch.compile(_gdn_symbolic_split_graph(form), backend="jittor", fullgraph=True)
    for tokens, key_dim, value_dim, tp_size, head_v_dim in (
        (2, 8, 16, 1, 4), (5, 8, 16, 2, 4), (5, 4, 16, 2, 4),
    ):
        qkv_width = (key_dim * 2 + value_dim) // tp_size
        z_width = value_dim // tp_size
        words = torch.arange(tokens * (qkv_width + z_width), dtype=torch.int16).reshape(tokens, -1)
        words[0, :3] = torch.tensor([-32768, 32705, 32640], dtype=torch.int16)
        value = words.view(torch.bfloat16)
        qkv, z = compiled(value, key_dim, value_dim, tp_size, head_v_dim)
        assert torch.equal(qkv.view(torch.int16), words[:, :qkv_width])
        assert torch.equal(z.view(torch.int16), words[:, qkv_width:].reshape(tokens, -1, head_v_dim))
        assert qkv.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
        assert z.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
    assert compiled._graph_replay.stats == {
        "captured": 3, "replayed": 3, "rebuilt": 0, "graph": 0
    }


def test_fullgraph_gdn_rejects_zero_shape_derived_split_and_recovers():
    compiled = torch.compile(_gdn_symbolic_split_graph("method"), backend="jittor", fullgraph=True)
    data = torch.ones(2, 48)
    with pytest.raises(RuntimeError, match="positive shape-derived split sizes"):
        compiled(data, 8, 16, 32, 4)
    assert compiled._graph_replay.stats["replayed"] == 0
    qkv, z = compiled(data, 8, 16, 1, 4)
    assert qkv.shape == (2, 32)
    assert z.shape == (2, 4, 4)


def _gdn_qwen35_alias_graph(*, make_copy=False):
    fx = _gdn_symbolic_split_graph("method")
    graph = fx.graph
    return_node = next(node for node in graph.nodes if node.op == "output")
    qkv_copy, z_copy = return_node.args[0]
    qkv, z = qkv_copy.args[0], z_copy.args[0]
    with graph.inserting_before(return_node):
        ba = graph.placeholder("ba")
        ba_chunks = graph.call_method("chunk", (ba, 2, -1))
        b = graph.call_function(operator.getitem, (ba_chunks, 0))
        a = graph.call_function(operator.getitem, (ba_chunks, 1))
    return_node.args = ((qkv_copy if make_copy else qkv, z, b, a),)
    if not make_copy:
        graph.erase_node(qkv_copy)
    graph.erase_node(z_copy)
    return torch.fx.GraphModule({}, graph)


def test_gdn_static_view_outputs_preserve_one_storage_per_source():
    program = _gdn_qwen35_alias_graph()
    compiled = torch.compile(program, backend="jittor", fullgraph=True,
                             options={"static_view_outputs": True})
    records = []
    for tokens in (2, 5):
        qkvz = torch.arange(tokens * 48, dtype=torch.bfloat16).reshape(tokens, 48)
        ba = torch.arange(tokens * 8, dtype=torch.bfloat16).reshape(tokens, 8)
        qkv, z, b, a = compiled(qkvz, 8, 16, 1, 4, ba)
        reference = (qkvz[:, :32], qkvz[:, 32:].view(tokens, 4, 4), ba[:, :4], ba[:, 4:])
        for result, expected in zip((qkv, z, b, a), reference):
            assert torch.equal(result, expected)
            assert result.stride() == expected.stride()
            assert result.storage_offset() == expected.storage_offset()
            assert result.untyped_storage().data_ptr() == expected.untyped_storage().data_ptr()
        records.append((qkv, qkvz))
        assert (qkv.stride(), z.stride(), b.stride(), a.stride()) == ((48, 1), (48, 4, 1), (8, 1), (8, 1))
        qkv[0, 1].fill_(-17)
        assert qkvz[0, 1].item() == -17
        ba[0, 4].fill_(123)
        assert a[0, 0].item() == 123
    assert tuple(records[0][0].shape) == (2, 32)
    assert records[0][0].untyped_storage().data_ptr() == records[0][1].untyped_storage().data_ptr()


def test_gdn_default_strict_compiler_still_rejects_escaping_aliases():
    program = _gdn_qwen35_alias_graph()
    with pytest.raises(RuntimeError, match="independent storage"):
        torch.compile(program, backend="jittor", fullgraph=True)


def test_gdn_static_view_outputs_refuse_a_graph_that_copies_data():
    program = _gdn_qwen35_alias_graph(make_copy=True)
    with pytest.raises(RuntimeError, match="requires only input-backed views"):
        torch.compile(program, backend="jittor", fullgraph=True,
                      options={"static_view_outputs": True})


def test_symbolic_trace_keeps_explicit_integer_shape_placeholder_type():
    def forward(value: torch.Tensor, groups: int):
        return value.view(groups, -1)

    traced = torch.fx.symbolic_trace(forward)
    placeholders = {node.target: node.type for node in traced.graph.nodes if node.op == "placeholder"}
    assert placeholders == {"value": torch.Tensor, "groups": int}


def test_gdn_static_view_outputs_share_one_fresh_cat_storage():
    def forward(qkv: torch.Tensor, tokens: int):
        sections = torch.functional.split(qkv.view(tokens, 2, 4), [2, 2], dim=-1)
        left, right = sections[0], sections[1]
        fused = torch.cat([left.reshape(-1), right.reshape(-1)], dim=0)
        split = torch.sym_sum([tokens, tokens]) * 2
        return fused[:split].view(tokens, 4), fused[split:].view(tokens, 4)

    qkv = torch.arange(16, dtype=torch.bfloat16).view(2, 8)
    graph = torch.fx.symbolic_trace(forward)
    compiler = torch.compile(graph, backend="jittor", fullgraph=True,
                             options={"static_view_outputs": True})
    even, odd = compiler(qkv, 2)
    assert torch.equal(even, forward(qkv, 2)[0])
    assert torch.equal(odd, forward(qkv, 2)[1])
    assert even.untyped_storage().data_ptr() == odd.untyped_storage().data_ptr()
    assert even.untyped_storage().data_ptr() != qkv.untyped_storage().data_ptr()
    assert (even.storage_offset(), odd.storage_offset()) == (0, 8)
    reader = torch.as_strided(even, (1,), (1,), odd.storage_offset())
    reader.fill_(123)
    assert odd[0, 0].item() == 123 and qkv[0, 2].item() == 2
    replacement = compiler(qkv + 10, 2)
    assert replacement[1][0, 0].item() == 12 and odd[0, 0].item() == 123
    assert compiler._graph_replay.stats["captured"] == 1
    assert compiler._graph_replay.stats["replayed"] == 2
    assert compiler._graph_replay.stats["rebuilt"] == 0


def test_sym_sum_accepts_native_concrete_forms_and_torch_function_overrides():
    assert torch.sym_sum() == torch.sym_sum([]) == 0
    assert torch.sym_sum(5, -3, 9) == torch.sym_sum((5, -3, 9)) == 11
    assert torch.sym_sum(2.5, 4) == 6.5

    class Override:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            assert func is torch.sym_sum
            assert len(args) == 2 and isinstance(args[0], cls) and args[1] == 2
            return 91

    assert torch.sym_sum([Override(), 2]) == 91



def test_callable_fullgraph_evicts_by_original_code_identity():
    from types import FunctionType
    from weakref import ref

    class Arithmetic:
        def forward(self, value):
            return -value

    def make_compiled(function):
        artifacts = []

        def backend(graph, examples):
            artifact = torch.compile(graph, fullgraph=True, backend="jittor")
            artifacts.append(ref(artifact))
            return artifact

        return torch.compile(function, fullgraph=True, backend=backend), artifacts

    equivalent_code = Arithmetic.forward.__code__.replace()
    assert equivalent_code == Arithmetic.forward.__code__
    assert equivalent_code is not Arithmetic.forward.__code__
    equal_code_function = FunctionType(equivalent_code, globals())
    owner = Arithmetic()
    first, first_artifacts = make_compiled(owner.forward)
    second, second_artifacts = make_compiled(Arithmetic().forward)
    separate, separate_artifacts = make_compiled(equal_code_function.__get__(owner))

    value = torch.tensor([1.0, -2.0])
    for compiled in (first, second, separate):
        torch.testing.assert_close(compiled(value), -value)
    torch._dynamo.eval_frame.remove_from_cache(Arithmetic.forward.__code__)
    assert first_artifacts[0]() is None and second_artifacts[0]() is None
    assert separate_artifacts[0]() is not None
    for compiled in (first, second, separate):
        torch.testing.assert_close(compiled(value), -value)
    assert (len(first_artifacts), len(second_artifacts), len(separate_artifacts)) == (2, 2, 1)

    torch._dynamo.eval_frame.remove_from_cache(owner)
    assert first_artifacts[-1]() is None and second_artifacts[-1]() is None
    torch._dynamo.eval_frame.remove_from_cache(equal_code_function)
    assert separate_artifacts[0]() is None

    torch.testing.assert_close(first(value), -value)
    torch.testing.assert_close(separate(value), -value)
    torch._dynamo.eval_frame.remove_from_cache(object())
    assert first_artifacts[-1]() is None and separate_artifacts[-1]() is None


def test_callable_fullgraph_does_not_cache_artifact_evicted_during_compile():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    def negate(value):
        return -value

    started = Event()
    resume = Event()
    backend_calls = []

    def backend(graph, examples):
        backend_calls.append(graph)
        if len(backend_calls) == 1:
            started.set()
            assert resume.wait(timeout=10)
        return torch.compile(graph, fullgraph=True, backend="jittor")

    wrapped = torch.compile(negate, fullgraph=True, backend=backend)

    def execute():
        return wrapped(torch.tensor([1.0, -2.0])).tolist()

    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(execute)
        try:
            assert started.wait(timeout=10)
            torch._dynamo.eval_frame.remove_from_cache(negate.__code__)
        finally:
            resume.set()
        assert running.result(timeout=10) == [-1.0, 2.0]
        assert executor.submit(execute).result(timeout=10) == [-1.0, 2.0]
        assert executor.submit(execute).result(timeout=10) == [-1.0, 2.0]

    assert len(backend_calls) == 2
    assert backend_calls[0] is not backend_calls[1]


def test_callable_fullgraph_propagates_storage_free_fx_examples(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake, maybe_get_fake_mode

    left = torch.ones(2, 3) * 4.0
    right = torch.ones(2, 3)
    before_compile = (bool(left.is_finished), bool(right.is_finished))
    artifacts = []

    def guarded_read(original):
        def read(value, *args, **kwargs):
            assert value is not left and value is not right, "compiler metadata touched real input data"
            return original(value, *args, **kwargs)
        return read

    for name in ("data_ptr", "item", "numpy", "tolist"):
        monkeypatch.setattr(torch.Tensor, name, guarded_read(getattr(torch.Tensor, name)))

    def expression(a, b):
        return -(a + b - b)

    def backend(gm, samples):
        assert samples[0] is left and samples[1] is right
        assert (bool(left.is_finished), bool(right.is_finished)) == before_compile
        assert all(not is_fake(sample) for sample in samples)
        examples = [node.meta["example_value"] for node in gm.graph.nodes if node.op != "output"]
        assert len(examples) == 5
        assert "example_value" not in gm.graph.output_node().meta
        mode = maybe_get_fake_mode(examples[0])
        assert isinstance(mode, FakeTensorMode)
        assert len({id(value.untyped_storage()) for value in examples}) == len(examples)
        for value in examples:
            assert isinstance(value, torch.Tensor) and isinstance(value, FakeTensor) and is_fake(value)
            assert mode.is_our_fake(value) and value.fake_device == value.device == torch.device("cpu")
            assert value.is_cpu and not value.is_cuda and not value.is_meta
            assert (tuple(value.shape), value.stride(), value.storage_offset()) == ((2, 3), (3, 1), 0)
            assert value.dtype == torch.float32 and not value.requires_grad
            storage = value.untyped_storage()
            assert storage.device.type == "meta" and storage.nbytes() == 24
            for read in (value.data_ptr, storage.data_ptr, value.item):
                with pytest.raises(RuntimeError):
                    read()
        metadata_result, = torch.fx.Interpreter(gm).run(*examples[:2])
        assert mode.is_our_fake(metadata_result)
        assert metadata_result.shape == examples[-1].shape
        assert metadata_result.stride() == examples[-1].stride()
        assert metadata_result.untyped_storage() is not examples[-1].untyped_storage()
        artifact = torch.compile(gm, fullgraph=True, backend="jittor")
        artifacts.append(artifact)
        return artifact

    compiled = torch.compile(expression, fullgraph=True, dynamic=False, backend=backend)
    torch.testing.assert_close(compiled(left, right), torch.full((2, 3), -4.0))
    torch.testing.assert_close(compiled(torch.full((2, 3), 5.0), right), torch.full((2, 3), -5.0))
    assert len(artifacts) == 1 and artifacts[0]._graph_replay.stats["replayed"] == 2


def test_callable_fullgraph_examples_handle_scalars_and_duplicate_input_without_holding_data():
    from weakref import ref

    from torch._subclasses.fake_tensor import UnsupportedFakeTensorException

    saved = []

    def expression(a, b):
        return 3.0 / (1.0 - a + b)

    def backend(gm, samples):
        examples = [node.meta["example_value"] for node in gm.graph.nodes if node.op != "output"]
        assert examples[0] is examples[1]
        mode = examples[0].fake_mode
        assert mode.from_tensor(samples[0]) is examples[0]
        assert mode.from_tensor(examples[-1]) is examples[-1]
        saved.extend((examples[0], examples[-1]))
        with pytest.raises(UnsupportedFakeTensorException, match="does not install"):
            with mode:
                pass
        with pytest.raises(UnsupportedFakeTensorException, match="conversion"):
            examples[0].to("cpu")
        with pytest.raises(UnsupportedFakeTensorException, match="inference"):
            examples[0].requires_grad_(True)
        return gm

    tensor = torch.ones(2, 3)
    original = ref(tensor)
    compiled = torch.compile(expression, fullgraph=True, dynamic=False, backend=backend)
    torch.testing.assert_close(compiled(tensor, tensor), torch.full((2, 3), 3.0))
    del tensor
    assert original() is None
    assert saved[0].untyped_storage() is saved[0].detach().untyped_storage()
    assert saved[0].untyped_storage() is not saved[0].clone().untyped_storage()
    assert saved[1].fake_mode is saved[0].fake_mode


def test_callable_fullgraph_preserves_view_execution_without_unverified_example_storage():
    def expression(value):
        return -value

    def backend(gm, samples):
        assert all("example_value" not in node.meta for node in gm.graph.nodes)
        return torch.compile(gm, fullgraph=True, backend="jittor")

    source = torch.arange(4.0).view(2, 2)
    assert source.is_contiguous() and source.storage_offset() == 0
    compiled = torch.compile(expression, fullgraph=True, backend=backend)
    torch.testing.assert_close(compiled(source), -source)


def test_static_fake_tensor_separates_logical_cuda_from_meta_storage():
    from types import SimpleNamespace

    from jittor.compat.torch.compiler_metadata import _CompilerFakeTensorMode

    logical_cuda = torch.device("cuda:2")
    example = SimpleNamespace(shape=(2, 3), dtype=torch.float32, device=logical_cuda,
                              element_size=lambda: 4)
    mode = _CompilerFakeTensorMode(inference=False)
    fake = mode._make(example, inference=False)
    result = -fake
    assert fake.device == result.device == logical_cuda
    assert fake.is_cuda and not fake.is_cpu and not fake.is_meta
    assert fake.untyped_storage().device.type == result.untyped_storage().device.type == "meta"
    assert mode.is_our_fake(result) and result.stride() == (3, 1)


def test_callable_fullgraph_applies_actual_filter_and_keeps_static_artifact_abi():
    from torch._dynamo.types import GuardFilterEntry

    seen_filters = []
    artifacts = []
    initial = torch.tensor([1.0, -2.0])

    def negate(value):
        return -value

    def filter_guards(entries):
        seen_filters.append([entry.guard_type for entry in entries])
        assert all(isinstance(entry, GuardFilterEntry) for entry in entries)
        tensor = next(entry for entry in entries if entry.guard_type == "TENSOR_MATCH")
        assert tensor.has_value and tensor.value is initial
        assert tensor.orig_guard.matches([initial])
        assert not tensor.orig_guard.matches([torch.ones(3)])
        device = next(entry for entry in entries if entry.guard_type == "DEFAULT_DEVICE")
        assert device.orig_guard.matches([initial])
        with torch.device("meta"):
            assert not device.orig_guard.matches([initial])
        assert not any(entry.guard_type == "SHAPE_ENV" for entry in entries)
        return torch.compiler.skip_all_guards_unsafe(entries)

    def backend(graph, samples):
        artifact = torch.compile(graph, fullgraph=True, backend="jittor")
        artifacts.append(artifact)
        return artifact

    compiled = torch.compile(negate, fullgraph=True, dynamic=False, backend=backend,
                             options={"guard_filter_fn": filter_guards})
    torch.testing.assert_close(compiled(initial), -initial)
    torch.testing.assert_close(compiled(torch.tensor([3.0, -4.0])), torch.tensor([-3.0, 4.0]))
    with pytest.raises(AssertionError, match="artifact expected input shape"):
        compiled(torch.ones(3))
    assert seen_filters == [["TENSOR_MATCH", "GRAD_MODE", "DEFAULT_DEVICE"]]
    assert len(artifacts) == 1 and artifacts[0]._graph_replay.stats["replayed"] == 2


def test_callable_fullgraph_recompiles_only_when_a_retained_guard_changes():
    def negate(value):
        return -value

    backend_shapes = []

    def backend(graph, samples):
        backend_shapes.append(tuple(samples[0].shape))
        return torch.compile(graph, fullgraph=True, backend="jittor")

    def keep_tensor_checks(entries):
        return [guard.guard_type == "TENSOR_MATCH" for guard in entries]

    compiled = torch.compile(negate, fullgraph=True, backend=backend,
                             options={"guard_filter_fn": keep_tensor_checks})
    value = torch.ones(2)
    torch.testing.assert_close(compiled(value), -value)
    with torch.no_grad():
        torch.testing.assert_close(compiled(value), -value)
    larger = torch.ones(3)
    torch.testing.assert_close(compiled(larger), -larger)
    torch.testing.assert_close(compiled(larger), -larger)
    assert backend_shapes == [(2,), (3,)]


def test_callable_fullgraph_retained_grad_guard_observes_changes():
    def negate(value):
        return -value

    grad_modes = []

    def backend(graph, samples):
        grad_modes.append(torch.is_grad_enabled())
        return torch.compile(graph, fullgraph=True, backend="jittor")

    def keep_grad_checks(entries):
        return [guard.guard_type == "GRAD_MODE" for guard in entries]

    value = torch.ones(2)
    with torch.enable_grad():
        compiled = torch.compile(negate, fullgraph=True, backend=backend,
                                 options={"guard_filter_fn": keep_grad_checks})
        torch.testing.assert_close(compiled(value), -value)
        with torch.no_grad():
            torch.testing.assert_close(compiled(value), -value)
            torch.testing.assert_close(compiled(value), -value)
    assert grad_modes == [True, False]


@pytest.mark.parametrize("make_mask", [lambda guards: [], lambda guards: [None] * len(guards)])
def test_callable_fullgraph_validates_guard_filter_before_running_backend(make_mask):
    def negate(value):
        return -value

    def backend(graph, samples):
        pytest.fail("A malformed filter must not start backend compilation")

    compiled = torch.compile(negate, fullgraph=True, backend=backend,
                             options={"guard_filter_fn": make_mask})
    with pytest.raises(TypeError, match="one bool for every guard"):
        compiled(torch.ones(2))
