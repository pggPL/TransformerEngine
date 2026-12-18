# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run one or two eager fuser autograd nodes over two symbolic widths."""

import copy
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from extract import classes
from symbolic import explore, render


class WidthError(Exception):
    pass


class Tensor:
    def __init__(self, wide, term):
        self.shape = ("n" if wide else 1,)
        self.term = term

    def size(self):
        return self.shape

    def reshape(self, *shape):
        if shape != self.shape:
            raise WidthError
        return self

    def detach(self):
        return self

    def __add__(self, other):
        assert self.term == "e" and other.term == "x"
        return Tensor(self.shape == ("n",) or other.shape == ("n",), "y")

    def __iadd__(self, other):
        out = self + other
        if out.shape != self.shape:
            raise WidthError
        return out


def methods():
    env = dict(
        torch=NS(
            compiler=NS(is_compiling=lambda: False),
            autograd=NS(function=NS(once_differentiable=lambda f: f)),
        ),
        OperationContext=lambda: NS(to_save=None),
        prepare_for_saving=lambda *ts: (ts, None),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
        FP8GlobalStateManager=NS(is_first_fp8_module=lambda: False),
        copy=copy,
        itertools=itertools,
    )
    load(env, "ops/fuser.py", ["forward", "backward"], "_OperationFuserAutogradFunction")
    return env


def run_node(env, ops, x, grad, *extra):
    chain = []
    slots = []
    sources = []
    for i, op in enumerate(ops):
        op.get_input_quantizer = op.get_grad_output_quantizer = lambda: None
        chain.append((op, [i]))
        slots.extend((i, j) for j in range(op.num_extra_inputs))
        sources.append([None] * op.num_extra_inputs)
    n = len(ops)
    fuser = NS(
        _num_basic_ops=n,
        _basic_ops=ops,
        _forward_ops=chain,
        _backward_ops=chain,
        _flat_basic_op_params=[],
        _basic_op_num_params=[0] * n,
        _external_extra_input_slots=slots,
        _basic_op_extra_input_sources=sources,
        _public_extra_output_slots=[],
        _basic_op_extra_output_channels=[[] for _ in ops],
        _basic_op_extra_output_consumers=[[] for _ in ops],
        first_op_requiring_backward=0 if grad else n - 1 if extra else n,
    )
    ctx = NS()
    ctx.save_for_backward = lambda *ts: setattr(ctx, "saved_tensors", ts)
    y = env["forward"](ctx, x, fuser, [{} for _ in ops], False, (False, False), *extra)

    def back(g):
        dx, *tail = env["backward"](ctx, g)
        assert tail[:4] == [None] * 4
        return dx, *tail[4:]

    return y, back


def reduce_to(tensor, like):
    assert tensor.term == "g"
    if tensor.shape == like.shape:
        return tensor, False
    assert like.shape == (1,)
    return Tensor(False, "g"), True


def observe(env, ops, flags):
    c = NS(**flags)
    env["torch"].compiler.is_compiling = lambda: bool(c.compile)
    x, e = Tensor(c.wideX, "x"), Tensor(c.wideE, "e")
    shape = ops["reshape"](x.shape)
    add = ops["add"](in_place=bool(c.inPlace))
    try:
        if c.grouped:
            y, back = run_node(env, [shape, add], x, c.gradX, e)
        else:
            t, restore = run_node(env, [shape], x, c.gradX)
            y, back = run_node(env, [add], t, c.gradX, e)
    except WidthError:
        return (".forwardError",)
    assert y.term == "y"
    wide = y.shape == ("n",)
    try:
        dx, de = back(Tensor(wide, "g"))
        _, se = reduce_to(de, e)
        sx = False
        if c.gradX:
            dx, sx = reduce_to(dx, x)
            if not c.grouped:
                (dx,) = restore(dx)
            assert dx.term == "g" and dx.shape == x.shape
    except WidthError:
        return (".backwardError",)
    values = " ".join(str(b).lower() for b in (wide, bool(c.gradX), sx, se))
    return (f"(.ok {values})",)


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env, ops = methods(), classes()
    (out,), n = explore(
        "wideX wideE inPlace grouped compile gradX".split(), lambda flags: observe(env, ops, flags)
    )
    print("Broadcast", n)
    Path("ExtractedShapeOpsBroadcast.lean").write_text(
        "import ShapeOpsBroadcastSpec\n\nnamespace ShapeBroadcast\n"
        "def result (c : Request) : Outcome := "
        + render(out)
        + "\nend ShapeBroadcast\n"
    )


if __name__ == "__main__":
    emit()
