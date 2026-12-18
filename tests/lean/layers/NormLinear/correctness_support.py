# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower concrete dispatch and TensorSpec observations to the same Lean slot type."""

import dataclasses
import json
import math

from types import SimpleNamespace

from abstract import Tensor, discard, load
from metadata import collect


def install_parallel(env):
    env.update(
        gather_along_first_dim=collect,
        reduce_scatter_along_first_dim=lambda x, group, **kw: collect(x, group, scatter=True, **kw),
        allreduce=lambda x, group, async_op=False: (
            x,
            SimpleNamespace(wait=discard) if async_op else None,
        ),
    )


def install_fake(env):
    env["dataclasses"] = dataclasses
    env["math"] = math
    env["torch"].empty = lambda shape, **kw: Tensor(tuple(shape), **kw)
    load(env, "dynamo/fake.py", ["fake_norm", "fake_activation"])
    load(
        env,
        "module/_common.py",
        ["get_output_first_dim_size", "fake_workspace_valid", "fake_quantized_weight"],
    )
    env["Float8CurrentScalingQuantizer"].alloc_tensors = load(
        env, "quantized_tensor.py", ["alloc_tensors"], "Quantizer"
    )["alloc_tensors"]


def snapshot(items, aliases, dims, saved_aliases=None):
    """Preserve the dedup table as well as payload shapes and dtypes."""

    def sizes(values):
        return "[" + ", ".join(str(dims.get(d, d)) for d in values) + "]"

    def array(t):
        shape = sizes(t.shape)
        strides = getattr(t, "stride", None)
        layout = f"(strided {shape} {sizes(strides())})" if strides else f"(dense {shape})"
        return f"{layout} {json.dumps(t.dtype)} {json.dumps(t.device)}"

    def value(t):
        if hasattr(t, "create_inner_tensors"):
            parts = dict(zip(t.inner_names(), t.create_inner_tensors(), strict=True))
            if not t.is_quantized:
                assert array(parts["data"]) == array(t)
                return f"(plain {array(t)})"
            q = t.quantizer
        elif hasattr(t, "_INNER_TENSORS"):
            parts = {k: v for k, _ in t._INNER_TENSORS if (v := getattr(t, k)) is not None}
            q = t._quantizer
        else:
            return f"(plain {array(t)})"
        leaves = ", ".join(f"(leaf {json.dumps(k)} {array(v)})" for k, v in parts.items())
        return f"(quantized {array(t)} {json.dumps(q.role)} [{leaves}])"

    slots = []
    known = {id(v): k for k, v in aliases.items() if v is not None}
    if saved_aliases is None:
        saved_aliases = [None] * len(items)
    for i, (t, name) in enumerate(zip(items, saved_aliases, strict=True)):
        if name is not None:
            assert t is None
            slots.append(f"(ref {json.dumps(name)})")
        elif t is None:
            slots.append("none")
        elif id(t) in known:
            slots.append(f"(ref {json.dumps(known[id(t)])})")
        else:
            slots.append(value(t))
            known[id(t)] = f"slot{i}"
    return tuple(slots)
