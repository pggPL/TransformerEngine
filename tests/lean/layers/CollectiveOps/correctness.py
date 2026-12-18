# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the single-op fuser and dense collective Python implementations."""

import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, discard, load
from layers.Norms.fuser import Value, context, setup

CLASSES = {"AllGather": "all_gather", "AllReduce": "all_reduce", "ReduceScatter": "reduce_scatter"}
GROUP = object()


class Rows(str):
    def __mul__(self, p):
        assert p == 3
        return f"({self} * ranks)"

    def __mod__(self, p):
        assert p == 3
        return 0

    def __floordiv__(self, p):
        assert p == 3
        return f"({self} / ranks)"


class Buffer(Value):
    def __init__(self, shape, dtype, device, memory_format=None):
        assert memory_format in (None, "contiguous")
        super().__init__(tuple(shape), dtype, "dense")
        self.device = device
        self.alias = False
        self.dense = True

    def detach(self):
        return self

    def is_contiguous(self):
        return self.dense

    def contiguous(self):
        return self if self.dense else Buffer(self.shape, self.dtype, self.device)

    def meta(self, events):
        rows, tail = self.shape
        assert tail == "x.tail" and self.dtype == "x.dtype" and self.device == "x.device"
        shape = f"({rows} :: {tail})"
        layout = f"dense {shape}" if self.dense else f"⟨{shape}, x.strides⟩"
        (event,) = events or ["none"]
        events.clear()
        return (
            f"⟨.plain ({layout}) {self.dtype} {self.device}, {str(self.alias).lower()}, .{event}⟩"
        )


def operand(dense):
    x = Buffer((Rows("x.rows"), "x.tail"), "x.dtype", "x.device")
    x.alias, x.dense = True, dense
    return x


env = setup()
env.update(
    {
        k: Unsupported
        for k in (
            "DebugQuantizedTensor Float8TensorStorage Float8Quantizer Float8CurrentScalingQuantizer"
            " Float8BlockwiseQTensorStorage Float8BlockQuantizer MXFP8TensorStorage MXFP8Quantizer"
            " NVFP4TensorStorage NVFP4Quantizer"
        ).split()
    }
)
env.update(warn_compile_eager_fallback=discard)
env["torch"].empty = Buffer
env["torch"].contiguous_format = "contiguous"
load(env, "distributed.py", ["gather_along_first_dim"])
for cls, file in CLASSES.items():
    load(env, f"ops/basic/{file}.py", [cls])


def trace(name, compiling, single, x_dense, dy_dense, reduce=True):
    events = []

    def collective(kind):
        def call(*args, group, **kw):
            assert group is GROUP and all(x.dense for x in args)
            assert len(args) == (1 if kind == "reduce" else 2)
            events.append(kind)

        return call

    def size(group):
        assert group is GROUP
        return 1 if single else 3

    env["get_distributed_world_size"] = size
    env["torch"].distributed = NS(
        get_world_size=size,
        all_gather_into_tensor=collective("gather"),
        reduce_scatter_tensor=collective("scatter"),
        all_reduce=collective("reduce"),
    )
    function, ctx = context(env, True, compiling)
    op = env[name](GROUP, **({"reduce_in_backward": reduce} if name == "AllReduce" else {}))
    y = op.forward(operand(x_dense))
    assert ctx.saved_tensors == () and not ctx.use_custom_ops
    forward = y.meta(events)
    dx, *tail = function.backward(ctx, operand(dy_dense))
    assert tail == [None] * 4
    return forward, dx.meta(events)


def generate(compiling):
    clauses = []
    regs = []
    for name in CLASSES:
        registration = env[name].compile_ops
        regs.append((name, tuple(op is not None for op in registration)))
        for single, dense, backward in itertools.product((False, True), repeat=3):
            values = set()
            for other, reduce in itertools.product((False, True), repeat=2):
                inputs = (other, dense) if backward else (dense, other)
                values.add(trace(name, compiling, single, *inputs, reduce)[backward])
            (result,) = values
            clauses.append(
                f"  | .{name}, {str(backward).lower()}, {str(single).lower()},"
                f" {str(dense).lower()} => {result}"
            )
    label = "compiled" if compiling else "eager"
    code = (
        f"""
def {label} (op : Kind) (back : Bool) (x : Operand) (ranks : Nat) : Observation :=
  match op, back, ranks == 1, x.contiguous with
"""
        + "\n".join(clauses)
        + "\n"
    )
    if not compiling:
        code += "\ndef registered (op : Kind) (back : Bool) : Bool :=\n  match op, back with\n"
        for name, pair in regs:
            for back in (False, True):
                code += f"  | .{name}, {str(back).lower()} => {str(pair[back]).lower()}\n"
    return code


if __name__ == "__main__":
    Path("ExtractedCollectiveOpsCorrectness.lean").write_text(
        """import Metadata
import CollectiveOps

namespace CollectiveOps
open LinearMeta

inductive Kind | AllGather | AllReduce | ReduceScatter
inductive Comm | none | reduce | gather | scatter

structure Operand where
  rows : Nat
  tail : List Nat
  dtype : DType
  device : Nat
  strides : List Nat
  contiguous : Bool

structure Observation where
  slot : Slot
  shares : Bool
  communication : Comm
"""
        + generate(False)
        + generate(True)
        + "\nend CollectiveOps\n"
    )
