# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace fresh tensor storage and aliases through the eager fuser methods."""

from pathlib import Path
from types import SimpleNamespace as NS

from extract import OPS, SOURCE, TARGET, classes
from symbolic import explore, render


def trace(ops, op, flags):
    c = NS(**flags)
    events = []
    copy = c.copyForward

    class Buffer:
        def __init__(self, shape, storage=None):
            self.shape = shape
            self.storage = storage or object()

        def size(self):
            return self.shape

        def detach(self):
            return Buffer(self.shape, self.storage)

        def reshape(self, *shape):
            if copy:
                return fresh(shape, "copy")
            return Buffer(shape, self.storage)

        def __add__(self, other):
            assert self.shape == other.shape
            return fresh(self.shape, "add")

        def __iadd__(self, other):
            assert self.shape == other.shape
            events.append((None, "into"))
            return self

    def fresh(shape, scratch):
        out = Buffer(shape)
        events.append((out.storage, scratch))
        return out

    def schedule(outputs):
        visible = {x.storage for x in outputs}
        steps = []
        for storage, workspace in events:
            alloc = "m.bytes" if storage is not None else "0"
            release = "0" if storage in visible else alloc
            steps.append(f"⟨{alloc}, m.{workspace}, {release}⟩")
        events.clear()
        return "[" + ", ".join(steps) + "]"

    if op == "reshape":
        layer = ops[op](TARGET)
    elif op == "identity":
        layer = ops[op]()
    else:
        layer = ops[op](in_place=bool(c.inPlace))

    x = Buffer(SOURCE)
    extra = tuple(Buffer(SOURCE) for _ in range(layer.num_extra_inputs))
    ctx = NS(requires_grad=bool(c.grad))
    y, (outputs,) = layer.fuser_forward(
        [ctx],
        x,
        basic_op_extra_inputs=[extra],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
        basic_op_kwargs=[{}],
    )
    forward = schedule((y, *outputs))
    inputs = len({v.storage for v in (x, *extra)})
    incoming, backward = 0, "[]"
    if ctx.requires_grad:
        copy = c.copyBackward
        dy = Buffer(y.shape)
        grads = tuple(Buffer(out.shape) if c.consumed else None for out in outputs)
        incoming = len({v.storage for v in (dy, *grads) if v is not None})
        dx, (params,), (de,) = layer.fuser_backward([ctx], dy, basic_op_grad_extra_outputs=[grads])
        assert not params
        backward = schedule((dx, *de))
    return str(inputs), str(incoming), forward, backward


HEADER = """import ShapeOpsMemorySpec

namespace ShapeOpsMemory
open LayerMemory

def extracted (m : Memory) (c : Config) : Op → Trace"""


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    ops = classes()
    lines = [HEADER]
    keys = "grad consumed inPlace copyForward copyBackward".split()
    for op in OPS:
        terms, count = explore(keys, lambda flags: trace(ops, op, flags))
        print("ShapeOps memory", op, count, "paths")
        lines.append(f"| .{op} => ⟨" + ",\n    ".join(map(render, terms)) + "⟩")
    Path("ExtractedShapeOpsMemory.lean").write_text("\n".join(lines) + "\n\nend ShapeOpsMemory\n")


if __name__ == "__main__":
    emit()
