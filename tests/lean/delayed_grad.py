# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Executable contract for _accumulate_delayed_grad on the extractor's tensors."""

from functools import wraps
from itertools import accumulate


def requires(params, grad):
    assert params and sum(p.shape[0] for p in params) == grad.shape[0]
    assert all(p.shape[1:] == grad.shape[1:] for p in params)
    assert all(p.grad is None or (p.grad.shape, p.grad.dtype) == (p.shape, p.dtype) for p in params)


def preserved(params, grad):
    return (
        (grad.shape, grad.dtype, grad.add_count),
        [(id(p), p.shape, p.dtype, p.requires_grad, p.add_count) for p in params],
    )


def ensures(params, previous, grad):
    starts = accumulate((p.shape[0] for p in params), initial=0)
    for p, (old, count), start in zip(params, previous, starts):
        if not p.requires_grad:
            assert p.grad is old and (old is None or old.add_count == count), "frozen grad changed"
            continue
        if old is None:
            part = p.grad
            assert part is not None and part.add_count == 0, "expected a single assignment"
        else:
            assert p.grad is old, "existing grad must accumulate in place"
            assert old.add_count == count + 1, "expected a single addition"
            part = old.added
        assert part.shape == p.shape, f"wrong gradient shape at row {start}"
        assert part.dtype == p.dtype, f"expected {p.dtype} at row {start}, got {part.dtype}"
        source = getattr(part, "source", part)
        assert source is grad and part.start == start, f"wrong gradient slice at row {start}"


def checked_accumulate(fn):
    @wraps(fn)
    def checked(params, grad):
        requires(params, grad)
        before = preserved(params, grad)
        previous = [(p.grad, p.grad.add_count if p.grad is not None else 0) for p in params]
        result = fn(params, grad)
        assert result is None
        assert preserved(params, grad) == before, "parameter metadata or incoming gradient changed"
        ensures(params, previous, grad)
        return result

    return checked
