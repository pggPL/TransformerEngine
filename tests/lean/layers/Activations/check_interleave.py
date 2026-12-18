# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract the real reshape/transpose sequence and fake GLU widths."""

from pathlib import Path
from types import SimpleNamespace as NS

from layers.Activations.correctness import Context, Tensor, compute, setup


class Dim(str):
    def __floordiv__(self, value):
        return Dim(f"({self} / {value})")

    def __rmul__(self, value):
        return Dim(f"({value} * {self})")


def trace(env, name, fake):
    steps = []
    width, size = Dim("width"), Dim("size")
    x = Tensor((Dim("rows"), width), "bf16")

    def reshape(t, *shape):
        inferred, left, right, lane = shape
        assert inferred == -1 and t.shape == x.shape
        steps.append(f"⟨{left}, {right}, {lane}⟩")

        def transpose(i, j):
            assert (i, j) == (1, 2)
            return NS(contiguous=lambda: NS(view=view))

        def view(dims):
            assert dims == t.shape
            return t.clone()

        return NS(transpose=transpose)

    Tensor.reshape = reshape
    op = env[name](glu_interleave_size=size)
    ctx = Context(True)
    args = op.pack_forward_args(
        [ctx],
        x,
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    y, [()], aux = compute(env, op, args, fake)
    assert len(steps) == int(not fake)
    op.forward_setup_context([ctx], args, aux)
    b = op.pack_backward_args([ctx], Tensor(y.shape, y.dtype))
    dx, [()], [()] = compute(env, op, b, fake, backward=True)
    assert len(steps) == 3 * int(not fake)
    assert dx.shape[:-1] == y.shape[:-1] == x.shape[:-1]
    return tuple(steps), (y.shape[-1], dx.shape[-1])


def main():
    env, names = setup()
    classes = [n for n in names if issubclass(env[n], env["SwiGLU"])]
    assert set(classes) == {"SwiGLU", "SiTUGLU", "ClampedSwiGLU"}
    (real,) = {trace(env, n, False) for n in classes}
    (fake,) = {trace(env, n, True) for n in classes}
    code = [
        """namespace GLU
structure Plan where
  left : Nat
  right : Nat
  lane : Nat
  deriving DecidableEq"""
    ]
    for name, plan in zip(("forward", "backward", "gradient"), real[0], strict=True):
        code.append(f"def {name} (width size : Nat) : Plan := {plan}")
    for method, (_, (y, dx)) in zip(("real", "fake"), (real, fake), strict=True):
        code.append(f"def {method} (width : Nat) : Nat × Nat := ({y}, {dx})")
    Path("ExtractedActivationsInterleave.lean").write_text("\n".join(code) + "\nend GLU\n")


if __name__ == "__main__":
    main()
