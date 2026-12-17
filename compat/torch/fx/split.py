"""Split ordered FX graphs into executable submodules."""

import operator
from dataclasses import dataclass, field

import jittor as jt

from . import Graph, _make_graph_module
from .node import Node, map_arg


@dataclass
class _Partition:
    name: str
    nodes: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)


def _is_tuple_projection(node, partition, owners):
    if node.op != "call_function" or node.target is not operator.getitem or len(node.args) != 2:
        return False
    value, index = node.args
    return (isinstance(value, Node) and owners.get(value) is partition
            and type(index) is int and type(value.meta.get("example_value")) is tuple)


def _partition_graph(module, split_callback, prefix):
    partitions = {}
    owners = {}
    current = None
    for node in module.graph.nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        index = operator.index(split_callback(node))
        if index < 0:
            raise ValueError("FX split partition identifiers must be nonnegative")
        partition = partitions.get(index)
        if partition is None:
            partition = _Partition(prefix + str(index))
            partitions[index] = partition
            current = partition
        elif partition is not current and not _is_tuple_projection(node, partition, owners):
            raise NotImplementedError("FX split requires ordered partitions with only tuple projections interleaved")
        partition.nodes.append(node)
        owners[node] = partition

    order = {partition.name: n for n, partition in enumerate(partitions.values())}
    for node in module.graph.nodes:
        consumer = owners.get(node)
        for operand in node.all_input_nodes:
            producer = owners.get(operand)
            if producer is consumer:
                continue
            if consumer is not None:
                consumer.inputs[operand] = None
                if producer is not None and order[producer.name] >= order[consumer.name]:
                    raise RuntimeError("FX split partition depends on a later partition")
            if producer is not None:
                producer.outputs[operand] = None
    return partitions.values()


def _build_partition(module, partition, keep_node_name, keep_input_name, tuple_return, qualnames):
    graph = Graph()
    bindings = {}
    local = {}
    call_inputs = []
    for operand in partition.inputs:
        if operand.op == "get_attr" and isinstance(module.get_submodule(operand.target), jt.nn.Module):
            local[operand] = graph.node_copy(operand)
            top = operand.target.split(".", 1)[0]
            bindings[top] = getattr(module, top)
        else:
            name = operand.name if keep_input_name else f"arg_{len(call_inputs)}"
            local[operand] = graph.placeholder(name, type_expr=operand.type)
            local[operand].meta.update(operand.meta)
            call_inputs.append(operand)

    for node in partition.nodes:
        target = node.target
        if node.op == "call_module":
            target = target.replace(".", "_")
            qualified = f"{partition.name}.{target}"
            if qualified in qualnames and qualnames[qualified] != node.target:
                raise RuntimeError(f"FX split has conflicting targets for {qualified}")
            value = module.get_submodule(node.target)
            if target in bindings and bindings[target] is not value:
                raise RuntimeError(f"FX split has conflicting targets for {qualified}")
            bindings[target] = value
            qualnames[qualified] = node.target
        translated = graph.create_node(
            node.op, target, map_arg(node.args, local.__getitem__),
            map_arg(node.kwargs, local.__getitem__),
            node.name if keep_node_name else None, node.type,
        )
        translated.meta = dict(node.meta)
        local[node] = translated

    outputs = tuple(local[node] for node in partition.outputs)
    graph.output(outputs[0] if len(outputs) == 1 and not tuple_return else outputs)
    graph.lint()
    return _make_graph_module(bindings, graph), call_inputs


def split_module(m, root_m, split_callback, qualname_map=None,
                 keep_original_order=False, keep_original_node_name=False,
                 keep_original_input_name=True, *, partition_affix=None,
                 tuple_return=False):
    """Construct callable partition submodules and wire their real inputs and outputs.

    The original topological order also satisfies keep_original_order=True.
    The original root_m argument is accepted by the FX API.
    Partitions are emitted in their original topological order. The only
    allowed interleaving is projection from a known tuple produced in the
    same partition. This also preserves the order of effectful calls.
    """
    module = m
    module.graph.lint()
    if partition_affix is not None and not partition_affix.isidentifier():
        raise ValueError("FX split partition_affix must be an identifier")
    prefix = "submod_" if partition_affix is None else f"submod_{partition_affix}_"
    partitions = _partition_graph(module, split_callback, prefix)

    graph = Graph()
    outputs = {}
    bindings = {}
    renamed = {}
    for node in module.graph.placeholder_nodes():
        outputs[node] = graph.node_copy(node)
        if keep_original_node_name:
            outputs[node].target = node.name

    def get_value(node):
        if node not in outputs and node.op == "get_attr":
            top = node.target.split(".", 1)[0]
            if top in bindings and bindings[top] is not getattr(module, top):
                raise RuntimeError(f"FX split has conflicting root attribute {top}")
            bindings[top] = getattr(module, top)
            outputs[node] = graph.node_copy(node)
        return outputs[node]

    for partition in partitions:
        if partition.name in bindings:
            raise RuntimeError(f"FX split has conflicting root attribute {partition.name}")
        child, inputs = _build_partition(module, partition, keep_original_node_name,
                                         keep_original_input_name, tuple_return, renamed)
        call = graph.call_module(partition.name, tuple(get_value(node) for node in inputs))
        if partition.name in bindings:
            raise RuntimeError(f"FX split has conflicting root attribute {partition.name}")
        bindings[partition.name] = child
        partition_outputs = tuple(partition.outputs)
        if len(partition_outputs) == 1 and not tuple_return:
            outputs[partition_outputs[0]] = call
            call.meta = dict(partition_outputs[0].meta)
        else:
            for index, node in enumerate(partition_outputs):
                outputs[node] = graph.call_function(operator.getitem, (call, index), type_expr=node.type)
                outputs[node].meta = dict(node.meta)

    original_output = module.graph.output_node()
    graph.output(map_arg(original_output.args[0], get_value), type_expr=original_output.type)
    graph.lint()
    result = _make_graph_module(bindings, graph)
    result.meta = dict(getattr(module, "meta", {}))
    result.meta["partition_names"] = {partition.name for partition in partitions}
    if qualname_map is not None:
        qualname_map.update(renamed)
    return result
