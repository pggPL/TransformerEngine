# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace rank communication through the basic collective ops on dense tensors."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Tensor, load


class World:
    def __init__(self, single):
        self.single = single

    def __eq__(self, count):
        assert type(count) is int and count == 1
        return self.single


class Rows:
    def __init__(self, divisible):
        self.divisible = divisible

    def __mod__(self, world):
        assert isinstance(world, World)
        return 0 if self.divisible else 1

    def __floordiv__(self, world):
        assert isinstance(world, World) and self.divisible
        return "local"


class Buffer(Tensor):
    term = None

    def detach(self):
        return self

    def is_contiguous(self):
        return True


def gather(x, group):
    assert group is GROUP
    out = Buffer(("global", *x.shape[1:]), x.dtype)
    out.term = f"(net.gather {x.term})"
    return out, None


def scatter(y, x, group):
    assert group is GROUP
    assert tuple(y.shape) == ("local", *x.shape[1:])
    assert x.dtype == y.dtype and x.device == y.device
    y.term = f"(net.scatter {x.term})"


def reduce(x, group):
    assert group is GROUP
    x.term = f"(net.reduce {x.term})"


GROUP = object()
dist = NS(all_reduce=reduce, reduce_scatter_tensor=scatter)
env = dict(
    torch=NS(distributed=dist, empty=Buffer),
    BasicOperation=object,
    gather_along_first_dim=gather,
    is_quantized_tensor=lambda _: False,
)
load(env, "ops/_common.py", ["maybe_dequantize"])
load(env, "ops/basic/all_gather.py", ["AllGather"])
load(env, "ops/basic/reduce_scatter.py", ["ReduceScatter"])
load(env, "ops/basic/all_reduce.py", ["AllReduce"])


def trace(cls, backward, single, shape, **options):
    def size(group):
        assert group is GROUP
        return World(single)

    dist.get_world_size = size
    op = cls(GROUP, **options)
    x = Buffer(shape, "bf16")
    x.term = "x"
    if backward:
        out, params = op.op_backward(None, x)
        assert params == ()
    else:
        out = op.op_forward(None, x, None, None)
    assert out.term is not None
    return out.term


def extract(name, cls, backward, src, dst):
    def route(single):
        shape = (Rows(True), "width")
        term = trace(cls, backward, single, shape)
        if cls is env["AllReduce"]:
            assert term == trace(cls, backward, single, shape, reduce_in_backward=False)
        if not single and src == "Full":
            for invalid in [(), (Rows(False), "width")]:
                try:
                    trace(cls, backward, single, invalid)
                except RuntimeError as err:
                    assert "reduce-scatter" in str(err)
                else:
                    raise AssertionError(f"{name} accepted invalid dimensions")
        if term == "x" and src != dst:
            return "(fun r _ => x r)" if src == "Local" else "(fun r => x r r)"
        return term

    yes, no = route(True), route(False)
    network = "net" if "net." in yes + no else "_net"
    return f"""
def {name} ({network} : Network R p n) (x : {src} R p n) : {dst} R p n :=
  if p = 1 then {yes} else {no}
"""


def main():
    definitions = []
    for op, src, dst in [
        ("AllGather", "Local", "Full"),
        ("ReduceScatter", "Full", "Local"),
        ("AllReduce", "Local", "Local"),
    ]:
        definitions.append(extract("forward" + op, env[op], False, src, dst))
        definitions.append(extract("backward" + op, env[op], True, dst, src))
    Path("ExtractedCollectiveOps.lean").write_text(
        "import CollectiveOpsSpec\n\nnamespace CollectiveOps\n\nvariable {R : Type} {p n : ℕ}\n"
        + "".join(definitions)
        + "\nend CollectiveOps\n"
    )


if __name__ == "__main__":
    main()
