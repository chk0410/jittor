"""Real guard filters for the checked static callable frontend."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardFilterEntry:
    name: str
    has_value: bool
    value: object
    guard_type: str
    derived_guard_types: tuple
    is_global: bool
    orig_guard: object


def _default_device_signature():
    from .frontend import default_device
    from .types import active_device_context, in_meta_device_context

    if in_meta_device_context():
        return "meta"
    return str(active_device_context() or default_device())


def _tensor_signature(value):
    return (type(value), value.device, value.dtype, value.layout, bool(value.requires_grad),
            tuple(value.shape), value.stride(), value.storage_offset())


@dataclass(frozen=True)
class _Guard:
    guard_type: str
    name: str
    expected: object
    sample_index: int = -1

    def matches(self, values):
        import torch

        if self.sample_index >= 0:
            current = _tensor_signature(values[self.sample_index])
        elif self.guard_type == "GRAD_MODE":
            current = torch.is_grad_enabled()
        else:
            current = _default_device_signature()
        return current == self.expected

    def entry(self, values):
        is_tensor = self.sample_index >= 0
        types = (self.guard_type,) if is_tensor or self.guard_type == "DEFAULT_DEVICE" else ()
        return GuardFilterEntry(
            name=self.name, has_value=is_tensor,
            value=values[self.sample_index] if is_tensor else None,
            guard_type=self.guard_type, derived_guard_types=types,
            is_global=False, orig_guard=self,
        )


def select_guard_checks(callback, signature, values):
    import torch

    candidates = [
        _Guard("TENSOR_MATCH", name, _tensor_signature(value), index)
        for index, (name, value) in enumerate(zip(signature.parameters, values))
    ]
    candidates += [
        _Guard("GRAD_MODE", "", torch.is_grad_enabled()),
        _Guard("DEFAULT_DEVICE", "", _default_device_signature()),
    ]
    entries = [guard.entry(values) for guard in candidates]
    selected = callback(entries)
    if (not isinstance(selected, Sequence) or len(selected) != len(candidates)
            or any(type(decision) is not bool for decision in selected)):
        raise TypeError("guard_filter_fn must return one bool for every guard")
    return tuple(guard for guard, keep in zip(candidates, selected) if keep)


def skip_all_guards_unsafe(guard_entries):
    """Exclude the frontend guard checks supplied to a compile guard filter."""
    return [False for _ in guard_entries]
