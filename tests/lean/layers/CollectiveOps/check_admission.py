# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace scalar and divisibility guards on both sides of each public collective."""

import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import discard
from correctness import Buffer, CLASSES, GROUP, env
from extract import World
from symbolic import explore, render


class Rows:
    def __init__(self, aligned):
        self.aligned = aligned

    def __mod__(self, world):
        assert isinstance(world, World)
        return 0 if self.aligned else 1

    def __floordiv__(self, world):
        assert isinstance(world, World)
        return "local"

    def __mul__(self, world):
        assert isinstance(world, World)
        return "global"


def trace(name, backward, single, scalar, aligned, default, reduce):
    pg = None if default else GROUP

    def size(group):
        assert group is pg
        return World(single)

    env["get_distributed_world_size"] = size
    env["torch"].distributed = NS(
        get_world_size=size,
        all_gather_into_tensor=discard,
        reduce_scatter_tensor=discard,
        all_reduce=discard,
    )
    kwargs = {"reduce_in_backward": reduce} if name == "AllReduce" else {}
    op = env[name](**kwargs) if default else env[name](GROUP, **kwargs)
    x = Buffer(() if scalar else (Rows(aligned), "tail"), "bf16", "gpu")
    try:
        if backward:
            _, params = op.op_backward(None, x)
            assert not params
        else:
            op.op_forward(None, x, None, None)
    except IndexError as err:
        assert scalar and "list index out of range" in str(err)
        return "index"
    except RuntimeError as err:
        assert "reduce-scatter" in str(err)
        return "scatter"
    return "ok"


def results():
    for name in CLASSES:

        def run(flags):
            return tuple(
                trace(name, *flags.values(), *other)
                for other in itertools.product((False, True), repeat=2)
            )

        observed, _ = explore(("back", "single", "scalar", "aligned"), run)
        (value,) = set(observed)
        branch = render(value, lambda result: "." + result).replace("c.", "")
        yield f"  | .{name} => {branch}\n"


Path("ExtractedCollectiveOpsAdmission.lean").write_text(
    """import CollectiveOpsCorrectness

namespace CollectiveOps
inductive Status | ok | index | scatter

def status (op : Kind) (back : Bool) (p : Nat) (shape : List Nat) : Status :=
  let single := decide (p = 1)
  let scalar := shape.isEmpty
  let aligned := decide (shape.headD 0 % p = 0)
  match op with
"""
    + "".join(results())
    + "end CollectiveOps\n"
)
