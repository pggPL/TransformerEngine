# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the fuser with per-tensor FP8 and track the scale of gathered codes."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, load
from correctness import Buffer, CLASSES, GROUP, Rows, context, env


class FP8(Buffer):
    def __init__(self, shape):
        super().__init__(shape, B, "gpu")
        self._data = Buffer(shape, "u8", "gpu")
        self._data.term = "x"
        self._scale_inv = "scale"
        self._transpose = object()
        self._transpose_invalid = False

    def make_like(self, other, *, shape):
        assert self is other
        out = FP8(shape)
        out._scale_inv = None
        return out

    def dequantize(self, dtype):
        assert dtype is None and self._scale_inv == "scale"
        x = Buffer(self.shape, B, "gpu")
        x.term = f"(decode {self._scale_inv} {self._data.term})"
        return x


env.update(Float8TensorStorage=FP8, Float8Tensor=FP8, QuantizedTensorStorage=FP8)
env["torch"].uint8 = "u8"
load(env, "distributed.py", ["_all_gather_fp8"])


def trace(name, compiling, single):
    events = []

    def collective(kind):
        def call(out, src=None, *, group, async_op=False):
            assert group is GROUP and not async_op
            x = out if src is None else src
            assert x.dtype == out.dtype == ("u8" if kind == "gather" else B)
            assert x.dense and out.dense
            events.append(kind)
            out.term = f"(net.{kind} {x.term})"

        return call

    def size(group):
        assert group is GROUP
        return 1 if single else 3

    def observe(x, y):
        assert x.dtype == y.dtype == B and x.device == y.device == "gpu"
        assert y.dense and y.shape[1:] == ("tail",)
        (event,) = events or ["none"]
        events.clear()
        if isinstance(y, FP8):
            assert y._data.shape == y.shape and y._scale_inv == "scale"
            if y is not x:
                assert y._transpose is None and y._transpose_invalid
            expr = f"(decode {y._scale_inv} {y._data.term})"
        else:
            expr = y.term
        state = (y.shape[0], event, x is y, isinstance(y, FP8))
        return expr, state

    env["get_distributed_world_size"] = size
    env["torch"].distributed = NS(
        get_world_size=size,
        all_gather_into_tensor=collective("gather"),
        reduce_scatter_tensor=collective("scatter"),
        all_reduce=collective("reduce"),
    )
    function, ctx = context(env, True, compiling)
    op = env[name](GROUP)
    x = FP8((Rows("rows"), "tail"))
    y = op.forward(x)
    assert ctx.saved_tensors == () and not ctx.use_custom_ops
    before = observe(x, y)
    g = FP8((Rows("rows"), "tail"))
    dx, *tail = function.backward(ctx, g)
    assert tail == [None] * 4
    return before, observe(g, dx)


def emit(compiling):
    clauses, values = [], []
    for name in CLASSES:
        one = trace(name, compiling, True)
        many = trace(name, compiling, False)
        for back in (False, True):
            mode = "backward" if back else "forward"
            for single, (term, (rows, event, alias, encoded)) in (
                (True, one[back]),
                (False, many[back]),
            ):
                record = f"⟨{rows}, .{event}, {str(alias).lower()}, {str(encoded).lower()}⟩"
                clauses.append(
                    f"  | .{name}, {str(back).lower()}, {str(single).lower()} => {record}"
                )
            gather = (name, back) in (("AllGather", False), ("ReduceScatter", True))
            scatter = (name, back) in (("AllGather", True), ("ReduceScatter", False))
            src, dst = "Full" if scatter else "Local", "Full" if gather else "Local"
            trivial, distributed = one[back][0], many[back][0]
            assert trivial == "(decode scale x)"
            if gather:
                assert distributed == "(decode scale (net.gather x))"
                distributed = distributed.replace("decode ", "decodeFull ")
                trivial = "fun r _ => decode scale x r"
            if scatter:
                distributed = distributed.replace("decode ", "decodeFull ")
                trivial = "fun r => decodeFull scale x r r"
            network = "net" if "net." in distributed else "_net"
            values.append(
                f"""
def {mode}{name} ({network} : Network R p n) (scale : Fin p → R)
    (x : {src} R p n) : {dst} R p n :=
  if p = 1 then {trivial} else {distributed}
"""
            )
    label = "compiled" if compiling else "eager"
    return (
        f"""
namespace {label}
def observe (op : Kind) (back : Bool) (rows ranks : Nat) : Meta :=
  match op, back, ranks == 1 with
"""
        + "\n".join(clauses)
        + "\n"
        + "".join(values)
        + f"end {label}\n"
    )


Path("ExtractedCollectiveOpsFp8.lean").write_text(
    """import CollectiveOpsCorrectness

namespace CollectiveOps.FP8
structure Meta where
  rows : Nat
  comm : Comm
  shares : Bool
  encoded : Bool

variable {R : Type} [Semiring R] {p n : Nat}

def decode (scale : Fin p → R) (x : Local R p n) : Local R p n :=
  fun r i => scale r * x r i

def decodeFull (scale : Fin p → R) (x : Full R p n) : Full R p n :=
  fun r s i => scale r * x r s i
"""
    + emit(False)
    + emit(True)
    + "\nend CollectiveOps.FP8\n"
)
