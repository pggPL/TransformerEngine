# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace DropPath allocation shapes, aliases, and differentiable operands."""

from itertools import product
from pathlib import Path
from unittest.mock import patch

import extract as layer


def trace(env, enabled, train):
    events = []

    class Value:
        ndim, dtype, device = 3, "fp32", "cuda"

        def __init__(self, shape):
            self.shape = shape

        def __radd__(self, scalar):
            assert scalar == 1 - layer.RATE
            events.append(".shift")
            return Value(self.shape)

        def floor_(self):
            events.append(".floorInPlace")
            return self

        def div(self, scalar):
            assert scalar == 1 - layer.RATE
            events.append(".scale")
            return Value(self.shape)

        def __mul__(self, other):
            assert self.shape == x.shape and other.shape == ("d.s", 1, 1)
            events.append(".mul")
            return Value(self.shape)

    def rand(shape, dtype, device):
        assert dtype == x.dtype and device == x.device
        dims = ", ".join(map(str, shape))
        events.append(f"(.rand [{dims}])")
        return Value(shape)

    mod = env["DropPath"](layer.RATE if enabled else 0)
    mod.training = train
    x = Value(("d.s", "d.b", "d.h"))
    with patch.object(env["torch"], "rand", rand):
        y = mod.forward(x)
    return f"([{', '.join(events)}], {layer.boolean(x is y)})"


def main():
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = layer.setup()
    text = """import Transformer
namespace TETransformer
structure Dims where
  s : Nat
  b : Nat
  h : Nat

inductive Op where
  | rand (shape : List Nat) | shift | floorInPlace | scale | mul

def pyOps (d : Dims) (enabled train : Bool) : List Op × Bool :=
  match enabled, train with
"""
    for enabled, train in product((False, True), repeat=2):
        text += (
            f"  | {layer.boolean(enabled)}, {layer.boolean(train)} =>"
            f" {trace(env, enabled, train)}\n"
        )
    Path("ExtractedTransformerCorrectness.lean").write_text(text + "\nend TETransformer\n")


if __name__ == "__main__":
    main()
