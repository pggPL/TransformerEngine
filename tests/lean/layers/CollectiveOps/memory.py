# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Count fresh buffers and identify aliases using actual dense collective paths."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Tensor, Unsupported, load

CLASSES = {"AllGather": "all_gather", "AllReduce": "all_reduce", "ReduceScatter": "reduce_scatter"}


def trace(name, backward, single, dense):
    ranks = 1 if single else 3
    group = object()
    shard = (8, 16)
    full = (8 * ranks, 16)
    made = []
    calls = []

    class Buffer(Tensor):
        def __init__(self, shape, dtype, device="gpu", memory_format=None):
            super().__init__(tuple(shape), dtype, device)
            assert self.shape in (shard, full)
            self.dense = True
            made.append(self)

        def detach(self):
            return self

        def is_contiguous(self):
            return self.dense

        def contiguous(self):
            return self if self.dense else Buffer(self.shape, self.dtype)

    def comm(*args, **kw):
        assert kw["group"] is group and all(x.dense for x in args)
        calls.append(args)

    env = {
        k: Unsupported
        for k in (
            "DebugQuantizedTensor Float8TensorStorage Float8Quantizer Float8CurrentScalingQuantizer"
            " Float8BlockwiseQTensorStorage Float8BlockQuantizer MXFP8TensorStorage MXFP8Quantizer"
            " NVFP4TensorStorage NVFP4Quantizer QuantizedTensorStorage"
        ).split()
    }
    dist = NS(
        get_world_size=lambda _: ranks,
        all_gather_into_tensor=comm,
        reduce_scatter_tensor=comm,
        all_reduce=comm,
    )
    env.update(
        torch=NS(empty=Buffer, distributed=dist, contiguous_format="contiguous"),
        BasicOperation=object,
        get_distributed_world_size=dist.get_world_size,
        is_quantized_tensor=lambda _: False,
    )
    load(env, "distributed.py", ["gather_along_first_dim"])
    load(env, "ops/_common.py", ["maybe_dequantize"])
    load(env, f"ops/basic/{CLASSES[name]}.py", [name])
    op = env[name](group)
    source = full if name == ("AllGather" if backward else "ReduceScatter") else shard
    x = Buffer(source, "bf16")
    x.dense = dense
    made.clear()
    if backward:
        out, params = op.op_backward(None, x)
        assert not params
    else:
        out = op.op_forward(None, x, None, None)
    assert len(calls) <= 1
    assert out is x or any(y is out for y in made)

    def total(xs):
        return " + ".join("chunk" if y.shape == shard else "whole" for y in xs) or "0"

    workspace = "scratch" if calls else "0"
    return f"⟨{total(made)}, {workspace}, {total(y for y in made if y is not out)}⟩"


def generate(backward):
    clauses = []
    for name in CLASSES:
        for single in (True, False):
            a, b = [trace(name, backward, single, dense) for dense in (True, False)]
            body = a if a == b else f"if dense then {a} else {b}"
            clauses.append(f"  | .{name}, {str(single).lower()} => {body}")
    phase = "backward" if backward else "forward"
    return (
        f"""
def {phase} (op : Op) (one dense : Bool) (chunk whole scratch : Nat) : Step :=
  match op, one with
"""
        + "\n".join(clauses)
        + "\n"
    )


Path("ExtractedCollectiveOpsMemory.lean").write_text(
    """import LayerMemory
open LayerMemory
namespace CollectiveStorage

inductive Op | AllGather | AllReduce | ReduceScatter
"""
    + generate(False)
    + generate(True)
    + "\nend CollectiveStorage\n"
)
