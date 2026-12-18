# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the activation real and fake implementations on symbolic shapes."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from layers.Activations import extract as e
from layers.Activations.ops_meta import (
    BITS,
    DTYPES,
    X,
    Context,
    Tensor,
    compute,
    install,
    observe,
    profile,
    quant,
)


class Native:
    gated = {"glu", "geglu", "qgeglu", "reglu", "sreglu", "swiglu", "situglu", "clamped_swiglu"}

    def __getattr__(self, name):
        if name in ("dbias_dgelu", "dbias_drelu"):

            def fused(dy, x, q):
                assert x.shape == dy.shape and dy.dtype == x.dtype
                assert name == "dbias_d" + self.activation
                return Tensor((x.shape[-1],), x.dtype), q(Tensor(x.shape, x.dtype))

            return fused
        grad = name.startswith("d") or name == "clamped_dswiglu"
        op = (
            name.replace("clamped_d", "clamped_")
            if name.startswith("clamped")
            else name.removeprefix("d")
        )
        assert op in self.gated or op in {"gelu", "qgelu", "relu", "srelu", "silu"}

        def call(*args):
            x, q = args[1:3] if grad else args[:2]
            width = x.shape[-1]
            shape = (*x.shape[:-1], width // 2 if op in self.gated else width)
            if grad:
                assert args[0].shape == shape and args[0].dtype == x.dtype
            result = Tensor(x.shape if grad else shape, x.dtype)
            return result if q is None else q(result)

        return call


def reshape(tensor, *shape):
    blocks = tensor.shape[-1] // 4
    assert shape in ((-1, 2, blocks, 2), (-1, blocks, 2, 2))

    def transpose(a, b):
        assert (a, b) == (1, 2)
        return NS(contiguous=lambda: NS(view=view))

    def view(size):
        assert size == tensor.shape
        return tensor.clone()

    return NS(transpose=transpose)


def run(env, c, fake):
    env["core"]["nonTN"] = c.nonTN
    env["maybe_autocast_dtype"] = lambda **_: c.activation
    cls = env[c.op]
    opts = dict(cache_quantized_input=c.cache)
    if issubclass(cls, env["SwiGLU"]):
        opts["glu_interleave_size"] = 2 if c.blocks else None
    op = cls(**opts)
    x = Tensor(X, "fp32" if c.source == "fp32" else c.activation)
    if c.source == "quantized":
        x = quant(env, "input")(x)
    ctx = Context(c.grad)
    recipe = getattr(c, "format", "current")
    args = op.pack_forward_args(
        [ctx],
        x,
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=quant(env, "gradInput", c.qdx, column=True, recipe=recipe),
        next_op_input_quantizer=quant(env, "output", c.qout, column=True, recipe=recipe),
    )
    y, extras, aux = compute(env, op, args, fake)
    assert extras == [()] and len(aux) <= 1
    refs = dict(inp=args.input_)
    out = observe(env, y, **refs)
    if not c.grad:
        assert not aux
        return out, ".absent", ".absent", ".absent"
    op.forward_setup_context([ctx], args, aux)
    (saved,) = ctx.saved_tensors
    assert saved is (aux[0] if aux else args.input_)
    dy = Tensor(y.shape, c.activation)
    if c.qdy:
        dy = quant(env, "gradOutput")(dy)
    b = op.pack_backward_args([ctx], dy)
    assert b.input_ is saved
    dx, weights, extras = compute(env, op, b, fake, backward=True)
    assert weights == extras == [()]
    assert dx is not b.grad_output and dx is not b.input_
    return (
        out,
        observe(env, aux[0] if aux else None, **refs),
        observe(env, saved, **refs),
        observe(env, dx, **refs),
    )


class Symbol(e.Tensor):
    def elem(self, *args):
        return Symbol(f"(.one .element {self})")

    def __mul__(self, value):
        if isinstance(value, Symbol):
            return Symbol(f"(.two .multiply {self} {value})")
        return self.elem()

    __rmul__ = __rsub__ = __radd__ = __truediv__ = square = elem

    def unsqueeze(self, dim):
        assert dim == -1
        return Symbol(f"(.one .expand {self})")

    def sum(self, dim):
        assert dim == -1
        return Symbol(f"(.one .reduce {self})")


class Scaled:
    def __getattr__(self, kernel):
        if kernel in ("scaled_srelu", "scaled_swiglu", "scaled_situglu", "scaled_clamped_swiglu"):
            kind = "native" if kernel == "scaled_srelu" else "gated"
            return lambda x, r, *_: Symbol(f"(.two .{kind} {x} {r})")
        assert kernel in (
            "scaled_dsrelu",
            "scaled_dswiglu",
            "scaled_dsituglu",
            "scaled_clamped_dswiglu",
        )

        def backward(dy, x, r, *params):
            dx = Symbol(f"(.scaledGrad false {dy} {x} {r})")
            dr = Symbol(f"(.scaledGrad true {dy} {x} {r})") if params[-1] else None
            return dx, dr

        return backward


def eager():
    env, ops = e.classes()
    env["tex"] = Scaled()
    torch = env["torch"]
    torch.tanh = torch.relu = torch.sigmoid = torch.nn.functional.silu = Symbol.elem
    rows = {}
    for cls in ops:
        if issubclass(cls, env["_ActivationOperation"]):
            continue
        assert not hasattr(cls, "forward_compute_fake") and not hasattr(
            cls, "backward_compute_fake"
        )
        for train in (False, True):
            for size in (None, 2):
                kwargs = {}
                if cls is env["ScaledTanhSReLU"]:
                    kwargs["tanh_clamp_scale"] = 3.0
                if issubclass(cls, env["_ScaledGLU"]):
                    kwargs["glu_interleave_size"] = size
                op = cls(**kwargs)
                ctx = Context(True)
                y, _ = op.fuser_forward(
                    [ctx],
                    Symbol(".x"),
                    basic_op_extra_inputs=[(Symbol(".r", train),)],
                    prev_op_grad_output_quantizer=None,
                    next_op_input_quantizer=None,
                    basic_op_kwargs=[{}],
                )
                dx, _, [(dr,)] = op.fuser_backward(
                    [ctx], Symbol(".dy"), basic_op_grad_extra_outputs=[()]
                )
                ts = (y, dx, dr, *ctx.saved_tensors)
                expr = ", ".join("none" if t is None else f"some {t}" for t in ts)
                assert rows.setdefault((cls.__name__, train), expr) == expr
    names = " | ".join(dict.fromkeys(cls for cls, _ in rows))
    body = "\n".join(f"  | .{k}, {str(train).lower()} => [{v}]" for (k, train), v in rows.items())
    return f"""
namespace ActivationMeta
open OpsMeta
inductive Extra where
  | {names}

def eager : Extra → Bool → Trace
{body}
end ActivationMeta
"""


def fused_run(env, c, fake):
    env["core"]["nonTN"] = c.nonTN
    env["maybe_autocast_dtype"] = lambda **_: c.activation
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: True
    state.get_fp8_recipe = lambda: NS(backward_override=None)
    q = quant(env, "gradInput", column=True)
    prev = NS(get_grad_output_quantizer=lambda: q)
    bias = env["Bias"].__new__(env["Bias"])
    bias.bias = Tensor(X[-1:], c.activation)
    act = env[c.op](cache_quantized_input=c.cache)
    bc, ac = Context(True), Context(True)
    ba = bias.pack_forward_args(
        [bc], Tensor(X, c.activation), basic_op_kwargs=[{}], prev_op_grad_output_quantizer=q
    )
    bias.forward_setup_context([bc], ba, ())
    args = act.pack_forward_args(
        [ac],
        Tensor(X, c.activation),
        basic_op_kwargs=[{}],
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    _, _, aux = compute(env, act, args, fake)
    act.forward_setup_context([ac], args, aux)
    fuse = env["BackwardActivationBias"].fuse_backward_ops
    ops = [prev, bias, act]
    assert fuse(ops, recipe=NS(backward_override="dequantized")) == ops
    first, fused = fuse(ops, recipe=state.get_fp8_recipe())
    assert first is prev
    dy = Tensor(X, "fp32" if c.dy32 else c.activation)
    if c.qdy:
        dy = quant(env, "gradOutput")(dy)
    b = fused.pack_backward_args([bc, ac], dy)
    assert b.input_ is ac.saved_tensors[0] and b.grad_input_quantizer is q
    env["tex"].activation = c.op.lower()
    dx, [(db,), empty], extra = compute(env, fused, b, fake, backward=True)
    assert empty == () and extra == [(), ()]
    assert dx is not b.grad_output and db is not b.grad_output
    return observe(env, dx), observe(env, db)


def fused_profile(env):
    class Fused:
        def __init__(self, ops):
            self.basic_ops = ops

    env["FusedOperation"] = Fused
    file = "ops/fused/backward_activation_bias.py"
    load(env, "ops/basic/bias.py", ["Bias", "BiasFwdArgs", "BiasBwdArgs"])
    tree = ast.parse((ROOT / file).read_text())
    tree.body = [s for s in tree.body if isinstance(s, ast.Assign)]
    exec(compile(tree, file, "exec"), env)
    load(env, file, ["BackwardActivationBiasArgs", "BackwardActivationBias"])
    axes = dict(op=("GELU", "ReLU"), activation=DTYPES, cache=BITS, qdy=BITS, dy32=BITS, nonTN=BITS)
    return profile(
        "ActivationBiasMeta", axes, ("dx", "db"), lambda c, fake: fused_run(env, c, fake)
    )


def setup():
    env, exports = e.classes()
    install(env)
    env["tex"] = Native()
    Tensor.reshape = reshape

    class Cache(env["Float8CurrentScalingQuantizer"]):
        kind = "current"
        role = "input"

        def __init__(self, fmt="e4m3", device="gpu"):
            assert (fmt, device) == ("e4m3", "gpu")

    env["Float8CurrentScalingQuantizer"] = Cache
    names = tuple(cls.__name__ for cls in exports if issubclass(cls, env["_ActivationOperation"]))
    return env, names


def main():
    env, names = setup()
    axes = dict(
        activation=DTYPES,
        source=("native", "fp32", "quantized"),
        grad=BITS,
        cache=BITS,
        qout=BITS,
        qdx=BITS,
        qdy=BITS,
        nonTN=BITS,
        blocks=BITS,
        op=names,
    )
    body = profile(
        "ActivationMeta", axes, ("out", "aux", "saved", "dx"), lambda c, fake: run(env, c, fake)
    )
    Path("ExtractedActivationsCorrectness.lean").write_text(
        "import OpsMeta\n\n" + body + eager() + fused_profile(env)
    )


if __name__ == "__main__":
    main()
