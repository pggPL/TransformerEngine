# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract Bias partitioning and symbolic broadcast widths for real and fake."""

from pathlib import Path
from types import SimpleNamespace as NS

from layers.Activations.ops_meta import Context, Tensor, compute
from layers.Elementwise.check_admission import configure, make
from layers.Elementwise.correctness import setup


class World:
    def __gt__(self, value):
        assert value == 1
        return "(decide (1 < p))"


class Width:
    def __init__(self, divisible):
        self.divisible = divisible

    def __str__(self):
        return "n"

    def __mod__(self, p):
        assert type(p) is World
        return 0 if self.divisible else 1

    def __floordiv__(self, p):
        assert type(p) is World and self.divisible
        return "(n / p)"


def constructor(env, tp, divisible):
    try:
        layer = make(env, "bf16", Width(divisible), tp, World())
    except ValueError as err:
        assert "tensor parallelism" in str(err)
        return "none"
    assert layer.bias.shape == (layer.local_size,)
    sharded = str(layer.tensor_parallel).lower()
    return f"(some ({layer.local_size}, {sharded}))"


def widths(env, rank, fake):
    env["FP8GlobalStateManager"] = NS(is_fp8_enabled=lambda: False)
    prefix = ("m",) * (rank - 1)

    def broadcast(x, b):
        assert x.shape == (*prefix, "x") and b.shape == ("b",)
        return Tensor((*prefix, "(if x = 1 then b else x)"), x.dtype)

    Tensor.__add__ = broadcast
    op = env["Bias"].__new__(env["Bias"])
    op.bias = Tensor(("b",), "bf16")
    ctx = Context(True)
    args = op.pack_forward_args(
        [ctx],
        Tensor((*prefix, "x"), "bf16"),
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=None,
    )
    y, [()], aux = compute(env, op, args, fake)
    op.forward_setup_context([ctx], args, aux)
    b = op.pack_backward_args([ctx], Tensor(y.shape, y.dtype))
    replacement, [(db,)], [()] = compute(env, op, b, fake, backward=True)
    assert replacement is None
    dx = b.grad_output
    assert y.shape[:-1] == dx.shape[:-1] == prefix and len(db.shape) == 1
    return f"({y.shape[-1]}, {dx.shape[-1]}, {db.shape[-1]})"


def main():
    env = configure()
    local = constructor(env, False, False)
    assert local == constructor(env, False, True)
    divisible = constructor(env, True, True)
    other = constructor(env, True, False)
    env = setup()

    def shape_method(fake):
        (term,) = {widths(env, r, fake) for r in range(1, 5)}
        return term

    real = shape_method(False)
    fake = shape_method(True)
    x = "x" if "x" in fake else "_x"
    bias = "b" if "b" in fake else "_b"
    Path("ExtractedElementwiseParallel.lean").write_text(
        f"""namespace BiasPartition
def construct (n p : Nat) (tp : Bool) : Option (Nat × Bool) :=
  if tp then (if n % p = 0 then {divisible} else {other}) else {local}
def real (x b : Nat) : Nat × Nat × Nat := {real}
def fake ({x} {bias} : Nat) : Nat × Nat × Nat := {fake}
end BiasPartition
"""
    )


if __name__ == "__main__":
    main()
