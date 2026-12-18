# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract cache transitions and per-graph values for a mutable two-child Sequential."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from check_admission import Basic, Module


class Tensor(str):
    def __add__(self, other):
        return Tensor(f"({self} + {other})")


class Identity(Module):
    def __call__(self, x):
        return x


class Group:
    tape = []

    def __init__(self, ops):
        self.ops = ops
        self.num_extra_inputs = sum(getattr(op, "num_extra_inputs", 0) for op in ops)

    def __call__(self, x, *xs, basic_op_kwargs):
        assert len(xs) == self.num_extra_inputs and basic_op_kwargs is None
        ys = []
        for op in self.ops:
            uses = getattr(op, "num_extra_inputs", 0)
            ctx = [NS()]
            x, side = op.fuser_forward(
                ctx,
                x,
                basic_op_extra_inputs=[xs[:uses]],
                prev_op_grad_output_quantizer=None,
                next_op_input_quantizer=None,
                basic_op_kwargs=[{}],
            )
            xs = xs[uses:]
            ys.extend(side[0])
            self.tape.append((op, ctx, len(side[0])))
        return (x, *ys)


def backward(tape, g, side):
    de = ()
    for op, ctx, count in reversed(tape):
        g, params, extra = op.fuser_backward(ctx, g, basic_op_grad_extra_outputs=[side[:count]])
        assert params == [()]
        de = extra[0] + de
        side = side[count:]
    assert not side
    return g, de


def boolean(b):
    return str(b).lower()


def option(b):
    return "none" if b is None else f"(some {boolean(b)})"


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = dict(
        torch=NS(nn=NS(Module=Module)),
        BasicOperation=Basic,
        FusibleOperation=Basic,
        OperationFuser=Group,
    )
    cls = load(env, "ops/sequential.py", ["Sequential"])["Sequential"]
    add = load(env, "ops/basic/add_extra_input.py", ["AddExtraInput"])["AddExtraInput"]
    copy = load(env, "ops/basic/make_extra_output.py", ["MakeExtraOutput"])["MakeExtraOutput"]

    def child(flag):
        return add() if flag else Identity()

    def observed(m):
        return isinstance(m[1], add)

    lines = ["import SequentialGraphsSpec", "", "namespace SequentialGraphs"]
    lines.append("def transition : Cache → Edit → Cache × Option Bool")
    graphs = {}
    for current, saved, edit in product(
        (False, True),
        (None, False, True),
        ("assign false", "assign true", "index false", "index true", "reset", "call"),
    ):
        m = cls(dict(a=copy(), b=child(current)))
        if saved is not None:
            m._module_groups = cls._make_module_groups([m[0], child(saved)])
        used = None
        if edit == "call":
            Group.tape = []
            y, u = m.forward(Tensor("x"), Tensor("e"))
            tape, Group.tape = Group.tape, []
            used = any(isinstance(op, add) for op, _, _ in tape)
            dx, de = backward(tape, Tensor("g"), (Tensor("s"),))
            assert len(de) == int(used)
            row = f"⟨{y}, {u}, {dx}, " + (f"some {de[0]}" if de else "none") + "⟩"
            assert graphs.setdefault(used, row) == row
        elif edit == "reset":
            m.reset_parameters()
        elif edit.startswith("assign"):
            m.b = child(edit.endswith("true"))
        else:
            m[1] = child(edit.endswith("true"))
        cache = m._module_groups
        cached = None if cache is None else cache[0].num_extra_inputs == 1
        lines.append(
            f"| ⟨{boolean(current)}, {option(saved)}⟩, .{edit} => "
            f"(⟨{boolean(observed(m))}, {option(cached)}⟩, {option(used)})"
        )
    lines.append("def result (x e g s : Int) : Bool → Result")
    for flag in (False, True):
        lines.append(f"| {boolean(flag)} => {graphs[flag]}")
    Path("ExtractedSequentialGraphs.lean").write_text("\n".join(lines) + "\nend SequentialGraphs\n")


if __name__ == "__main__":
    emit()
