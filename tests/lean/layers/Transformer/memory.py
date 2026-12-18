# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract child order and DropPath storage operations from eager Python."""

import re
from itertools import product
from pathlib import Path
from unittest.mock import patch

import extract as layer

BITS = (False, True)


def path_steps(env, enabled, training):
    operations = []

    class Tensor:
        shape = layer.Value.shape
        ndim = len(shape)
        dtype = "fp32"
        device = "cuda"

        def __radd__(self, scalar):
            assert scalar == 1 - layer.RATE
            operations.append(("mask", "mask"))
            return Tensor()

        def floor_(self):
            operations.append(("0", "0"))
            return self

        def div(self, scalar):
            assert scalar == 1 - layer.RATE
            operations.append(("x", "0"))
            return Tensor()

        def __mul__(self, other):
            operations.append(("x", "x"))
            return Tensor()

    def rand(shape, dtype, device):
        assert shape == (Tensor.shape[0], 1, 1)
        assert dtype == Tensor.dtype and device == Tensor.device
        operations.append(("mask", "0"))
        return Tensor()

    module = env["DropPath"](layer.RATE if enabled else 0)
    module.training = training
    x = Tensor()
    with patch.object(env["torch"], "rand", rand):
        y = module.forward(x)
    assert (y is x) == (not operations)
    return "[" + ", ".join(f"⟨{a}, 0, {d}⟩" for a, d in operations) + "]"


def stages(env, dec, final, parallel, path, bias, post):
    trace = layer.trace(env, dec, post, final, parallel, bias, path, True, False, False)
    if trace == "none":
        return None
    steps = []
    for line in trace.splitlines():
        if line.strip().startswith("some (p.finish "):
            steps.append(".finish")
        if not line.strip().startswith("let "):
            continue
        expr = line.split(" := ")[1]
        if expr.startswith("merge "):
            args = expr.split()
            steps.append(f"(.merge {args[2]} {layer.boolean(args[4] != 'none')})")
        else:
            name = re.fullmatch(r"p\.(attention|cross|mlp|finish) .*", expr)
            assert name, expr
            steps.append("." + name[1])
    return "[" + ", ".join(steps) + "]"


def main():
    if not __debug__:
        raise RuntimeError("The memory extractor requires assertions")
    env = layer.setup()
    lean = """import LayerMemory
namespace TransformerMemory
open LayerMemory

inductive Op where
  | attention | cross | mlp | finish | merge (path add : Bool)

def pyPath (x mask : Nat) (enabled train : Bool) : List Step :=
  match enabled, train with
"""
    for enabled, train in product(BITS, repeat=2):
        steps = path_steps(env, enabled, train)
        lean += f"  | {layer.boolean(enabled)}, {layer.boolean(train)} => {steps}\n"

    lean += """
def pyBlocks (dec final parallel path bias : Bool) : List Op :=
  match dec, final, parallel, path, bias with
"""
    count = 0
    for flags in product(BITS, repeat=5):
        traces = {stages(env, *flags, post) for post in BITS} - {None}
        assert len(traces) <= 1
        names = ", ".join(map(layer.boolean, flags))
        lean += f"  | {names} => {traces.pop() if traces else '[]'}\n"
        count += 2
    for path, bias in product(BITS, repeat=2):
        delta = "(n.add x b)" if bias else "x"
        delta = f"(n.dropout i true {delta})"
        if path:
            delta = f"(pyDropPath n i true true {delta})"
        b = layer.Value("b") if bias else None
        assert layer.residual(env, True, False, False, path, b) == f"(n.add skip {delta})"
    Path("ExtractedTransformerMemory.lean").write_text(lean + "\nend TransformerMemory\n")
    print(f"Transformer memory: {count} layouts, four DropPath and four residual traces")


if __name__ == "__main__":
    main()
