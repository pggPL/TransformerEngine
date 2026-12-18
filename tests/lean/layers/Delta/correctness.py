# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract views up to and after the native delta recurrence."""

from itertools import product
from pathlib import Path
from unittest.mock import patch

from layers.Delta import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Delta
import Metadata

namespace Delta.Correctness

inductive Lane where
  | query_layer | key_layer | value_layer | g | beta | w | initial_state | a_log | dt_bias
  deriving BEq
inductive View where | swap | merge | pack | flat | dense | contiguous

structure Tape where
  args : List (Lane × List View)
  extra : List Lane
  post : List View
  saved : Option (List Lane)
  final : Bool

def extractedTape : Variant → Layout → Bool → Bool → Tape
"""


def main():
    tensor = src.Tensor
    reshape, transpose = tensor.reshape, tensor.transpose
    history = {}

    def record(x, y, operation):
        key, views = history.get(x, (x.key, []))
        history[y] = key, [*views, "." + operation]
        return y

    def change_shape(x, *shape):
        op = "merge" if shape[0] == -1 else "flat" if len(shape) == 2 else "dense"
        if op == "merge" and x.shape[:2] not in (("B", "S"), ("T", "N")):
            raise ValueError(
                f"{variant=} {layout=} {override=} {checkpoint=} {final=} "
                f"{x=} {shape=} history={history.get(x)}"
            )
        if op == "merge" and x.shape[:2] == ("T", "N"):
            op = "pack"
        return record(x, reshape(x, *shape), op)

    def name(t):
        return "absent" if t is None else "." + t.key

    class Trace(src.Trace):
        names = "none"

        def checkpoint(self, fn, *args, **kw):
            self.names = "some " + src.array(map(name, args))
            return super().checkpoint(fn, *args, **kw)

        def op(self, *args, **kw):
            self.inputs = []
            for t in args:
                if isinstance(t, tensor):
                    key, views = history.get(t, (t.key, []))
                    self.inputs.append(f"(.{key}, {src.array(views)})")
            self.extra = src.array(
                name(v) for k, v in kw.items() if k in ("initial_state", "a_log", "dt_bias")
            )
            out, state = super().op(*args, **kw)
            history[out] = "out", []
            self.state = state
            return out, state

        def render(self, out):
            final = isinstance(out, tuple)
            if final:
                out, state = out
                assert state is self.state
            key, views = history[out]
            assert key == "out"
            return (
                f"⟨{src.array(self.inputs)}, {self.extra}, {src.array(views)}, {self.names},"
                f" {final}⟩"
            )

    lines = [HEADER.rstrip()]
    count = 0
    with (
        patch.object(src, "Trace", Trace),
        patch.object(tensor, "reshape", change_shape),
        patch.object(tensor, "transpose", lambda x, i, j: record(x, transpose(x, i, j), "swap")),
        patch.object(tensor, "contiguous", lambda x: record(x, x, "contiguous")),
    ):
        for variant in src.PUBLIC:
            run = src.program(variant)
            for layout, checkpoint, final in product(src.LAYOUTS, src.BOOL, src.BOOL):
                result = None
                for override, options in product(src.BOOL, src.settings(variant)):
                    history.clear()
                    actual = run(layout, checkpoint, final, override, options)
                    if result is None:
                        assert all(v is not None for v in options.values())
                        result = actual
                    expected = result
                    for key, value in options.items():
                        if value is None:
                            expected = expected.replace("." + key, "absent")
                    assert expected == actual, (expected, actual)
                    count += 1
                lines.append(
                    f"  | .{variant}, .{layout}, {checkpoint}, {final} => {result}".lower()
                )
    Path("ExtractedDeltaCorrectness.lean").write_text(
        "\n".join([*lines, "end Delta.Correctness", ""])
    )
    print(f"Delta view tapes: {count} local paths")


if __name__ == "__main__":
    main()
