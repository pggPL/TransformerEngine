# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract the saved shape for L2Normalization without fixing the input rank."""

from itertools import product
from pathlib import Path

from abstract import F
from layers.Conversions.correctness import l2_environment
from layers.Norms.fuser import context
from layers.Norms.fuser_proof_ops import Plain


class Shape:
    def __getitem__(self, k):
        assert k == slice(None, -1)
        return ("xs.dropLast",)


class Tensor(Plain):
    def __init__(self, shape, dtype):
        super().__init__(shape if not isinstance(shape, Shape) else (), dtype)
        self.shape = shape

    def float(self):
        return Tensor(self.shape, F)

    def pow(self, n):
        assert n == 2
        return self.float()

    def sum(self, *, dim, keepdim):
        assert dim == -1 and keepdim
        if isinstance(self.shape, Shape):
            return Tensor(("reduced xs",), F)
        return Tensor((*self.shape[:-1], 1) if self.shape else (), F)

    def __add__(self, value):
        assert isinstance(value, float)
        return self.float()

    def __mul__(self, other):
        if isinstance(self.shape, Shape):
            assert other.shape == ("reduced xs",)
            return self.float()
        a, b = self.shape, other.shape
        assert a[:-1] == b[:-1] and (a == b or (1,) in (a[-1:], b[-1:]))
        return Tensor(b if a[-1:] == (1,) else a, F)

    __sub__ = __truediv__ = __mul__


def extract(env):
    op = env["L2Normalization"]()
    context(env, True, False)
    x = Tensor(Shape(), F)
    args = op.pack_forward_args(
        [env["OperationContext"](requires_grad=True)],
        x,
        basic_op_kwargs=[{}],
        next_op_input_quantizer=None,
    )

    def statistic(fn):
        _, _, (saved, inv) = fn(args)
        assert saved is None and inv.dtype == F
        return inv.shape

    actual = statistic(op.forward_compute)
    fake = statistic(op.forward_compute_fake)
    expr = {("reduced xs",): "reduced xs", ("xs.dropLast", 1): "xs.dropLast ++ [1]"}
    return expr[actual], expr[fake]


def replay(env):
    for shape, side, enabled, need in product(
        ((), (1,), (2,), (2, 1), (3, 4, 5)), ("eager", "real", "fake"), (False, True), (False, True)
    ):
        fn, ctx = context(env, enabled, side != "eager")
        env.update(payloads=[], fake=side == "fake")
        x = Tensor(shape, F).requires_grad_(need)
        y = env["L2Normalization"]().forward(x)
        assert y.shape == shape
        if enabled and need:
            saved, inv = ctx.saved_tensors
            assert saved is x and inv.dtype == F
            assert inv.shape == ((*shape[:-1], 1) if shape or side == "fake" else ())
            dx, *tail = fn.backward(ctx, Tensor(shape, F))
            assert dx.shape == shape and tail == [None] * 4
        else:
            assert not getattr(ctx, "saved_tensors", ())


if __name__ == "__main__":
    env = l2_environment()
    env["torch"].rsqrt = lambda t: t.float()
    actual, fake = extract(env)
    replay(env)
    Path("ExtractedConversionsRank.lean").write_text(
        f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace L2Rank

def reduced (xs : List Nat) : List Nat :=
  if xs.isEmpty then [] else xs.dropLast ++ [1]

def real (xs : List Nat) := {actual}
def fake (xs : List Nat) := {fake}

end L2Rank
"""
    )
