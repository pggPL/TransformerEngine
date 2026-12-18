# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe layout copies and checkpoint boundaries in the four attention adapters."""

from itertools import product
from pathlib import Path
from unittest.mock import patch

from layers.Delta import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
namespace DeltaMemory

inductive Variant where | gdn | gdn2 | gdp | kda
inductive Layout where | thd | bshd | sbhd
inductive Arg where | query_layer | key_layer | value_layer | g | beta | w

structure Plan where
  copied : List Arg
  restoreCopy : Bool
  checkpoint : Bool
  final : Bool

def extracted : Variant → Layout → Bool → Bool → Plan
"""


def main():
    tensor = src.Tensor
    transpose, reshape = tensor.transpose, tensor.reshape
    swapped = {}
    copies = []
    events = []

    def observe_swap(x, i, j):
        view = transpose(x, i, j)
        swapped[view] = x.key
        return view

    def observe_reshape(x, *shape):
        if x in swapped:
            assert x.shape[:2] == ("B", "S") and shape[0] == -1
            copies.append("." + swapped[x])
        return reshape(x, *shape)

    def contiguous(x):
        if x in swapped:
            assert x.shape == ("S", "B", "HV")
            events.append("copy")
        return x

    class Trace(src.Trace):
        def checkpoint(self, fn, *args, **kw):
            events.append("checkpoint")
            return super().checkpoint(fn, *args, **kw)

        def op(self, *args, **kw):
            events.append("kernel")
            self.final = kw["output_final_state"]
            return super().op(*args, **kw)

        def render(self, out):
            assert self.final == isinstance(out, tuple)
            assert events.count("copy") <= 1
            events.remove("kernel")
            return tuple(copies), "copy" in events, "checkpoint" in events, self.final

    lines = [HEADER.rstrip()]
    count = 0
    with (
        patch.object(tensor, "transpose", observe_swap),
        patch.object(tensor, "reshape", observe_reshape),
        patch.object(tensor, "contiguous", contiguous),
        patch.object(src, "Trace", Trace),
    ):
        for variant in src.PUBLIC:
            run = src.program(variant)
            for layout, checkpoint, final in product(src.LAYOUTS, src.BOOL, src.BOOL):
                plans = set()
                for override, options in product(src.BOOL, src.settings(variant)):
                    swapped.clear()
                    copies.clear()
                    events.clear()
                    plans.add(run(layout, checkpoint, final, override, options))
                    count += 1
                ((args, restore, replay, state),) = plans
                lines.append(
                    f"  | .{variant}, .{layout}, {checkpoint}, {final} => "
                    f"⟨{src.array(args)}, {restore}, {replay}, {state}⟩".lower()
                )
    Path("ExtractedDeltaMemory.lean").write_text("\n".join([*lines, "end DeltaMemory", ""]))
    print(f"Delta memory: {count} local adapter traces")


if __name__ == "__main__":
    main()
