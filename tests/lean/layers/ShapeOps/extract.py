# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run the eager fuser methods with symbolic values and mutable storage."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from symbolic import explore, render

OPS = {
    "identity": ("Identity", "identity.py"),
    "reshape": ("Reshape", "reshape.py"),
    "add": ("AddExtraInput", "add_extra_input.py"),
    "fork": ("MakeExtraOutput", "make_extra_output.py"),
}
SOURCE = ("i", "j")
TARGET = ("p", "q", "r")
SHAPES = {SOURCE: "a.x.shape", TARGET: "a.target"}


class Value:
    def __init__(self, term, shape):
        self.storage = NS(term=term)
        self.shape = shape
        self.detached = False

    @property
    def term(self):
        return self.storage.term

    def size(self):
        return self.shape

    def reshape(self, *shape):
        return Value(f"(o.reshape {self.term} {SHAPES[shape]})", shape)

    def detach(self):
        view = Value(self.term, self.shape)
        view.detached = True
        view.storage = self.storage
        return view

    def __add__(self, other):
        assert self.shape == other.shape
        return Value(f"(o.add {self.term} {other.term})", self.shape)

    def __iadd__(self, other):
        assert self.shape == other.shape
        if self.term == "a.e":
            assert self.detached
        self.storage.term = f"(o.addInto {self.term} {other.term})"
        return self


def classes():
    env = {}
    methods = load(
        env,
        "ops/op.py",
        ["fuser_forward", "fuser_backward", "op_forward", "op_backward"],
        "BasicOperation",
    )
    env["BasicOperation"] = type(
        "BasicOperation", (), dict(num_extra_inputs=0, num_extra_outputs=0, **methods)
    )
    return {op: load(env, "ops/basic/" + file, [name])[name] for op, (name, file) in OPS.items()}


def option(x):
    return "none" if x is None else f"(some {x.term})"


def trace(ops, op, flags):
    c = NS(**flags)
    if op == "reshape":
        layer = ops[op](TARGET)
    elif op == "identity":
        layer = ops[op]()
    else:
        layer = ops[op](in_place=bool(c.inPlace))

    x, e = Value("a.x", SOURCE), Value("a.e", SOURCE)
    g, h = Value("a.g", TARGET if op == "reshape" else SOURCE), Value("a.h", SOURCE)
    ctx = NS(requires_grad=bool(c.grad))
    extra = (e,) if op == "add" else ()
    assert layer.num_extra_inputs == len(extra)
    y, (outputs,) = layer.fuser_forward(
        [ctx],
        x,
        basic_op_extra_inputs=[extra],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
        basic_op_kwargs=[{}],
    )
    assert layer.num_extra_outputs == len(outputs) == int(op == "fork")
    if op == "fork":
        assert outputs[0] is y is x
    saved = "none"
    if hasattr(ctx, "input_shape"):
        saved = f"(some {SHAPES[ctx.input_shape]})"
    dx, de = None, ()
    if ctx.requires_grad:
        grads = (h if c.consumed else None,) if op == "fork" else ()
        dx, (params,), (de,) = layer.fuser_backward([ctx], g, basic_op_grad_extra_outputs=[grads])
        assert not params and len(de) == len(extra)
    assert x.term == "a.x" and g.term == "a.g"
    return (
        y.term,
        option(outputs[0] if outputs else None),
        option(dx),
        option(de[0] if de else None),
        saved,
        e.term,
        h.term,
        str(y.storage is e.storage).lower(),
        str(dx is not None and dx.storage is h.storage).lower(),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    ops = classes()
    lines = [
        "import ShapeOpsSpec",
        "",
        "namespace ShapeOps",
        "",
        "def extracted {n : ℕ} (o : Native n) (c : Config) (a : Inputs n) : Op → Step n",
    ]
    for op in OPS:
        terms, count = explore(("grad", "inPlace", "consumed"), lambda flags: trace(ops, op, flags))
        print("ShapeOps", op, count, "paths")
        lines.append(f"| .{op} => ⟨" + ",\n    ".join(map(render, terms)) + "⟩")
    Path("ExtractedShapeOps.lean").write_text("\n".join(lines) + "\n\nend ShapeOps\n")


if __name__ == "__main__":
    emit()
