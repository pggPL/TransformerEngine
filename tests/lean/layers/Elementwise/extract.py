# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract dense Bias, ConstantScale and Dropout expressions from eager execution."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


@dataclass
class Tensor:
    term: str
    rank: int = 1
    dtype: str = "fp32"
    aligned: bool = False

    def __str__(self):
        return self.term

    def __mul__(self, other):
        return Tensor(f"({self} * {other})")

    def __add__(self, other):
        if self.rank == 1:
            return Tensor(f"({self} + {other})")
        return Tensor(f"(fun i => {self} i + {other})", self.rank)

    def __rsub__(self, other):
        return Tensor(f"({other} - {self})")

    def __rtruediv__(self, other):
        return Tensor(f"({other} / {self})")

    def clone(self):
        return Tensor(str(self), self.rank, self.dtype, self.aligned)

    def dim(self):
        return self.rank

    @property
    def shape(self):
        return (3,) * self.rank

    def sum(self, axes):
        assert axes == tuple(range(self.rank - 1))
        return Tensor(f"(∑ i, {self} i)")

    def numel(self):
        return Size(self.aligned)

    def bernoulli_(self, p):
        self.term = f"(draw {p})"

    def is_contiguous(self):
        return True


@dataclass
class Size:
    aligned: bool

    def __mod__(self, n):
        assert n == 16
        return 0 if self.aligned else 1


class Context:
    requires_grad = True

    def save_for_backward(self, *args):
        self.saved_tensors = args


def classes():
    methods = load({}, "ops/op.py", ["fuser_forward", "fuser_backward"], "FusibleOperation")
    env = dict(
        __name__=__name__,
        BasicOperation=type("BasicOperation", (), methods),
        dataclass=dataclass,
        Float8TensorStorage=type("Float8TensorStorage", (), {}),
        torch=NS(
            float16="fp16",
            bfloat16="bf16",
            compiler=NS(is_compiling=lambda: False),
            empty_like=lambda x: Tensor("uninitialized"),
        ),
        tex=NS(
            bgrad_quantize=lambda dy, q: (
                Tensor(f"(reduce {dy} {q}).1"),
                Tensor(f"(reduce {dy} {q}).2"),
            ),
            dropout_fwd=lambda x, p: (Tensor(f"(fwd {x} {p}).1"), Tensor(f"(fwd {x} {p}).2")),
            dropout_bwd=lambda dy, mask, p: Tensor(f"(bwd {dy} {mask} {p})"),
        ),
        is_cpu_offload_enabled=lambda: False,
        maybe_autocast_dtype=lambda *, default_dtype: default_dtype,
        is_quantized_tensor=lambda x: False,
    )
    load(env, "ops/_common.py", ["maybe_dequantize"])
    load(env, "ops/basic/bias.py", ["BiasFwdArgs", "BiasBwdArgs", "Bias"])
    load(env, "ops/basic/constant_scale.py", ["ConstantScale"])
    load(env, "ops/basic/dropout.py", ["Dropout"])
    return env


def bias(env, rank, quantize, fp8, override):
    env["FP8GlobalStateManager"] = NS(
        is_fp8_enabled=lambda: fp8,
        get_fp8_recipe=lambda: NS(backward_override="override" if override else None),
    )
    op = env["Bias"].__new__(env["Bias"])
    op.bias = Tensor("b")
    ctx = Context()
    y, extras = op.fuser_forward(
        [ctx],
        Tensor("x", rank),
        basic_op_extra_inputs=[()],
        prev_op_grad_output_quantizer="q" if quantize else None,
        next_op_input_quantizer=None,
        basic_op_kwargs=[{}],
    )
    dx, [(db,)], grad_extras = op.fuser_backward(
        [ctx], Tensor("dy", rank), basic_op_grad_extra_outputs=[()]
    )
    assert extras == grad_extras == [()]
    return f"({y}, {dx}, {db})"


def run(op, dtype="fp32", aligned=False):
    ctx = Context()
    y = op.op_forward(ctx, Tensor("x", dtype=dtype, aligned=aligned), None, None)
    dx, grads = op.op_backward(ctx, Tensor("dy", dtype=dtype, aligned=aligned))
    assert grads == ()
    return f"({y}, {dx})"


def one_result(results):
    (result,) = set(results)
    return result


def main():
    env = classes()
    rows, dropout = [], []
    flags = list(product((False, True), repeat=3))
    vector = one_result(bias(env, 1, *bits) for bits in flags)
    for bits in flags:
        case = ", ".join(str(flag).lower() for flag in bits)
        matrix = one_result(bias(env, rank, *bits) for rank in (2, 3, 4))
        rows.append(f"  | {case} => {matrix}")

        training, low_precision, aligned = bits
        op = env["Dropout"](Tensor("p"))
        op.training = training
        dtypes = ("fp16", "bf16") if low_precision else ("fp32",)
        out = one_result(run(op, dtype, aligned) for dtype in dtypes)
        dropout.append(f"  | {case} => {out}")

    text = f"""import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

noncomputable section
namespace TEElementwise

abbrev Vec (m : ℕ) := Fin m → ℝ
abbrev BGrad (m : ℕ) := Vec m → (Vec m → Vec m) → ℝ × Vec m

def vector (x dy b : ℝ) : ℝ × ℝ × ℝ := {vector}

def bias {{m : ℕ}} (reduce : BGrad m) (q : Vec m → Vec m) (x dy : Vec m) (b : ℝ) :
    Bool → Bool → Bool → Vec m × Vec m × ℝ
{chr(10).join(rows)}

def scale (x dy s : ℝ) : ℝ × ℝ := {run(env["ConstantScale"](Tensor("s")))}

def dropout {{M : Type}} (fwd : ℝ → ℝ → ℝ × M) (bwd : ℝ → M → ℝ → ℝ)
    (draw : ℝ → ℝ) (x dy p : ℝ) : Bool → Bool → Bool → ℝ × ℝ
{chr(10).join(dropout)}

end TEElementwise
"""
    Path("ExtractedElementwise.lean").write_text(text)


if __name__ == "__main__":
    main()
