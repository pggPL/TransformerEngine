# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the activation implementations with symbolic tensors."""

import abc
import ast
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, discard, load


@dataclass
class Tensor:
    value: str
    requires_grad: bool = True
    dtype = "fp32"
    device = "gpu"
    shape = (2, 12)

    def __str__(self):
        return self.value

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def float(self):
        return self

    def to(self, dtype):
        assert dtype == self.dtype
        return self

    def __mul__(self, other):
        return Tensor(f"({self} * {other})")

    def __rmul__(self, other):
        if isinstance(other, float) and other % 1 == 0:
            other = int(other)
        return Tensor(f"({other} * {self})")

    def __truediv__(self, other):
        return Tensor(f"({self} / {other})")

    def __rsub__(self, other):
        if isinstance(other, float) and other % 1 == 0:
            other = int(other)
        return Tensor(f"({other} - {self})")

    def __radd__(self, other):
        return Tensor(f"({other} + {self})")

    def square(self):
        return Tensor(f"({self} ^ 2)")

    def unsqueeze(self, dim):
        assert dim == -1
        return self

    def sum(self, dim):
        assert dim == -1
        return Tensor(f"(∑ i, {self})")

    def reshape(self, *shape):
        op = {(-1, 3, 2, 2): "unpack", (-1, 2, 3, 2): "pack"}[shape]

        def transpose(i, j):
            assert (i, j) == (1, 2)
            return NS(contiguous=lambda: NS(view=view))

        def view(size):
            assert size == self.shape
            return Tensor(f"(n.{op} {self})")

        return NS(transpose=transpose)


class Cache:
    def __init__(self, fmt, device):
        assert (fmt, device) == ("e4m3", "gpu")

    def set_usage(self, *, rowwise, columnwise):
        assert rowwise and not columnwise

    def __call__(self, x):
        assert self.internal
        return Tensor(f"(q.cache {x})")


class Native:
    def __getattr__(self, kernel):
        def invoke(*args):
            op = f'n.{self.phase} "{kernel}"'
            if self.phase in ("forward", "backward"):
                count = 1 if self.phase == "forward" else 2
                *xs, q = args[: count + 1]
                operands = " ".join(map(str, xs))
                params = ", ".join(map(str, args[count + 1 :]))
                return Tensor(f"({op} {operands} {q or 'none'} [{params}])")
            grad = self.phase == "scaledGrad"
            operands = " ".join(map(str, args[: 3 if grad else 2]))
            quantizer, *params = args[3 if grad else 2 :]
            assert quantizer is None
            flag = str(params.pop()).lower() if grad else ""
            size = params.pop() if params else 0
            expr = f"{op} {operands} [{', '.join(params)}] {size}"
            if not grad:
                return Tensor(f"({expr})")
            return Tensor(f"({expr} {flag}).1"), f"({expr} {flag}).2"

        return invoke


class Context:
    requires_grad = True

    def save_for_backward(self, *args):
        self.saved_tensors = args


def classes():
    torch = NS(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        compiler=NS(is_compiling=lambda: False),
        sigmoid=lambda x: Tensor(f"(σ {x})"),
        nn=NS(functional=NS(silu=lambda x: Tensor(f"({x} * σ {x})"))),
        relu=lambda x: Tensor(f"(max {x} 0)"),
        tanh=lambda x: Tensor(f"(th {x})"),
    )
    env = dict(
        __name__=__name__,
        abc=abc,
        math=math,
        dataclass=dataclass,
        torch=torch,
        BasicOperation=object,
        tex=Native(),
        DType=NS(kFloat8E4M3="e4m3"),
        Float8CurrentScalingQuantizer=Cache,
        clear_tensor_data=discard,
        is_cpu_offload_enabled=lambda: False,
        is_quantized_tensor=lambda x: False,
        maybe_autocast_dtype=lambda *, default_dtype: default_dtype,
    )
    load(env, "ops/_common.py", ["maybe_dequantize"])
    imports = ast.parse((ROOT / "ops/basic/__init__.py").read_text()).body
    exports = []
    for module in ("activation", "swiglu", "silu_gate"):
        file = f"ops/basic/{module}.py"
        names = [
            n.name
            for n in ast.parse((ROOT / file).read_text()).body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        ]
        load(env, file, names)
        exports.extend(
            env[a.name]
            for n in imports
            if isinstance(n, ast.ImportFrom) and n.module == module
            for a in n.names
        )
    return env, exports


def trace(env, cls, cache=False, blocks=False, train=False, grad="q.grad", out="q.out"):
    native = env["tex"]
    plain = issubclass(cls, env["_ActivationOperation"])
    kwargs = {"cache_quantized_input": cache} if plain else {}
    if issubclass(cls, (env["SwiGLU"], env["_ScaledGLU"])):
        kwargs["glu_interleave_size"] = 2 if blocks else None
    if cls is env["ScaledTanhSReLU"]:
        kwargs["tanh_clamp_scale"] = 3.0
    op = cls(**kwargs)
    params = getattr(op, "_clamped", op)
    for field in ("beta1", "beta2", "limit", "alpha", "glu_linear_offset", "tanh_clamp_scale"):
        if hasattr(params, field):
            value = {"tanh_clamp_scale": "s", "glu_linear_offset": "p.offset"}.get(
                field, f"p.{field}"
            )
            setattr(params, field, value)
    ctx = Context()
    options = dict(
        prev_op_grad_output_quantizer=grad,
        next_op_input_quantizer=out,
        basic_op_kwargs=[{}],
    )
    x, dy = Tensor("x"), Tensor("dy")
    if plain:
        args = op.pack_forward_args([ctx], x, **options)
        native.phase = "forward"
        y, extras, aux = op.forward_compute(args)
        op.forward_setup_context([ctx], args, aux)
        native.phase = "backward"
        dx, weights, grad_extras = op.backward_compute(op.pack_backward_args([ctx], dy))
        assert extras == weights == grad_extras == [()]
        return f"({y}, {dx})"

    if cls is env["ScaledTanhSReLU"]:
        x, dy = Tensor("(x i)"), Tensor("(dy i)")
    extra = Tensor("g" if cls is env["SiLUGate"] else "r", train)
    native.phase = "scaled"
    y, extras = op.fuser_forward([ctx], x, basic_op_extra_inputs=[(extra,)], **options)
    native.phase = "scaledGrad"
    dx, weights, grad_extras = op.fuser_backward([ctx], dy, basic_op_grad_extra_outputs=[()])
    assert extras == weights == [()]
    [(dr,)] = grad_extras
    if cls is env["ScaledTanhSReLU"]:
        grad = f"some {dr}" if dr is not None else "none"
        return f"((fun i => {y}), (fun i => {dx}), {grad})"
    return f"({y}, {dx}, {dr})"


def main():
    env, exports = classes()
    assert env["SiLUGate"] in exports and env["ScaledTanhSReLU"] in exports
    plain, scaled = [], []
    for cls in exports:
        if cls in (env["SiLUGate"], env["ScaledTanhSReLU"]):
            continue
        regular = issubclass(cls, env["_ActivationOperation"])
        for flag, block in product((False, True), repeat=2):
            args = (env, cls, flag and regular, block, flag and not regular)
            result = trace(*args)
            for grad, out in ((None, None), ("q.grad", None), (None, "q.out")):
                expected = result.replace("q.grad", grad or "none").replace("q.out", out or "none")
                assert trace(*args, grad, out) == expected
            row = f"  | .{cls.__name__}, {str(flag).lower()}, {str(block).lower()} => {result}"
            (plain if regular else scaled).append(row)

    text = f"""import ActivationsSpec

noncomputable section

namespace TEActivation

variable {{X Y S : Type}}

def plain (n : Native X Y S) (p : Params) (q : Quant X Y) (x : X) (dy : Y) :
    Op → Bool → Bool → Y × X
{chr(10).join(plain)}

def scaled (n : Native X Y S) (p : Params) (x : X) (dy : Y) (r : S) :
    Scaled → Bool → Bool → Y × X × Option S
{chr(10).join(scaled)}

def gate (σ : ℝ → ℝ) (x g dy : ℝ) : ℝ × ℝ × ℝ :=
  {trace(env, env["SiLUGate"], train=True)}

def clamped {{m : ℕ}} (th : ℝ → ℝ) (s r : ℝ) (x dy : Fin m → ℝ) :
    Bool → (Fin m → ℝ) × (Fin m → ℝ) × Option ℝ
  | false => {trace(env, env["ScaledTanhSReLU"])}
  | true => {trace(env, env["ScaledTanhSReLU"], train=True)}

end TEActivation
"""
    Path("ExtractedActivations.lean").write_text(text)


if __name__ == "__main__":
    main()
