# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the local and tensor-parallel BasicLinear stages on each metadata path."""

from pathlib import Path
from types import SimpleNamespace as NS

import blocks
import metadata
from abstract import discard, load
from layers.Activations.ops_meta import (
    BITS,
    DTYPES,
    X,
    N,
    K,
    Context,
    Tensor,
    add,
    compute,
    install,
    observe,
    profile,
    quant,
    reduce_bias,
)
from layers.LinearOps import extract as e


def gather(x, group, *, quantizer=None, **kw):
    tensor, handle = metadata.collect(x, group, **kw)
    return (quantizer(tensor) if quantizer else tensor), handle


class Sharded:
    def __init__(self, local):
        self.local = local

    def __mod__(self, p):
        assert isinstance(p, metadata.TP)
        return 0

    def __floordiv__(self, p):
        assert isinstance(p, metadata.TP)
        return self.local


class Local(metadata.Dim):
    def __mul__(self, p):
        assert isinstance(p, metadata.TP)
        return Sharded(self)


class Leading(metadata.Dim):
    def __mod__(self, p):
        if isinstance(p, metadata.TP):
            return 0
        return super().__mod__(p)


def construct(env, c):
    mode = {"local": None, "column": "column", "colSP": "column", "row": "row", "rowSP": "row"}[
        c.mode
    ]
    opts = dict(
        device="meta",
        dtype="fp32" if c.amp else c.activation,
        tensor_parallel_mode=mode,
        tensor_parallel_group=metadata.TP("d.p") if mode else None,
        sequence_parallel=c.mode.endswith("SP"),
    )
    k = Sharded(K) if mode == "row" else K
    n = Sharded(N) if mode == "column" else Local(N)
    if c.route == "basic":
        op = env["BasicLinear"](k, n, **opts)
        bias = collective = None
    else:
        layer = env["Linear"](k, n, bias=c.route != "linear", **opts)
        op, *tail = layer.basic_ops
        collective = tail.pop() if mode == "row" else None
        bias = tail.pop() if c.route != "linear" else None
        assert not tail and op.weight is layer.weight
        if bias:
            assert bias.bias is layer.bias and bias.bias.shape == (N,)
            bias.bias.device = "gpu"
    assert op.weight.shape == (N, K)
    op.weight.device = "gpu"
    op.weight.requires_grad = c.grad in ("weight", "both")
    return op, bias, collective


def run(env, c, fake):
    env["core"]["nonTN"] = c.nonTN
    fp8 = c.recipe != "plain"
    override = {"high": "high_precision", "restore": "dequantized"}.get(c.recipe)
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: fp8
    state.get_fp8_recipe = lambda: NS(backward_override=override)
    env["maybe_autocast_dtype"] = lambda **_: c.activation
    op, bias, collective = construct(env, c)

    def get_quantizer(mode, idx):
        role = "gradOutput" if mode == "backward" else ("weight" if idx else "input")
        if hasattr(c, "format"):
            return blocks.quantizer(env, c.format, role)
        return quant(env, role, fp8, column=True)

    op.get_quantizer = get_quantizer
    x = Tensor((Leading(X[0]), *X[1:]), "fp32" if c.amp else c.activation)
    if getattr(c, "packedW", False):
        requires_grad = op.weight.requires_grad
        op.weight = quant(env, "weight", column=True)(op.weight)
        op.weight.requires_grad = requires_grad
    if getattr(c, "packedX", False):
        x = quant(env, "input", column=True)(x)
    linear = Context(c.grad in ("input", "weight", "both"))
    bias_ctx = Context(c.grad != "disabled")
    ctxs = [linear]
    outer = op
    if c.route == "fusion":
        ops = env["ForwardLinearBiasActivation"].fuse_forward_ops([op, bias])
        if len(ops) == 1:
            outer = ops[0]
            ctxs.append(bias_ctx)

    args = outer.pack_forward_args(
        ctxs,
        x,
        basic_op_kwargs=[{}] * len(ctxs),
        prev_op_grad_output_quantizer=None,
        next_op_input_quantizer=None,
    )
    y, extras, aux = compute(env, outer, args, fake)
    assert extras == [()] * len(ctxs) and len(aux) == 2
    if any(ctx.requires_grad for ctx in ctxs):
        outer.forward_setup_context(ctxs, args, aux)
    if bias and outer is op:
        ba = bias.pack_forward_args(
            [bias_ctx],
            y,
            basic_op_kwargs=[{}],
            prev_op_grad_output_quantizer=op.get_grad_output_quantizer(),
        )
        y, extras, extra_aux = compute(env, bias, ba, fake)
        assert not extra_aux and extras == [()]
        if bias_ctx.requires_grad:
            bias.forward_setup_context([bias_ctx], ba, extra_aux)
    if collective:
        value = y.create_tensor() if fake else y
        y = collective.op_forward(None, value, None, None)
        assert (value is y) == (c.mode == "row")
    refs = dict(inp=args.input_, weight=args.weight)
    slots = [observe(env, t, **refs) for t in (y, *aux)]
    saved = linear.saved_tensors if linear.requires_grad else (None, None)
    assert len(saved) == 2
    slots += [observe(env, t, **refs) for t in saved]
    dy = Tensor(y.shape, y.dtype)
    if collective and c.grad != "disabled":
        dy, _ = collective.op_backward(None, dy)
    db = qdy = dx = dw = None
    if bias and bias_ctx.requires_grad:
        bg = bias.pack_backward_args([bias_ctx], dy)
        qdy, [(db,)], extras = compute(env, bias, bg, fake, backward=True)
        assert extras == [()] and qdy is not bg.grad_output and db is not bg.grad_output
    slots.extend([observe(env, qdy), observe(env, db)])
    if linear.requires_grad:
        b = op.pack_backward_args([linear], qdy if qdy is not None else dy)
        assert b.input_ is saved[0] and b.weight is saved[1]
        dx, [(dw,)], extras = compute(env, op, b, fake, backward=True)
        assert extras == [()]
        assert dx is not None and dx is not b.grad_output
        assert dw is None or dw is not b.weight
    return slots + [observe(env, dx, **refs), observe(env, dw, **refs)]


def setup():
    env = e.environment()
    install(env)
    env["FP8GlobalStateManager"].with_fp8_parameters = lambda: False
    env["torch"].nn = NS(Parameter=lambda x: x)

    def empty(*shape, device, dtype, **_):
        dims = tuple(shape[0]) if isinstance(shape[0], (tuple, list)) else shape
        return Tensor(dims, dtype, device)

    env["torch"].empty = empty
    env["torch"].distributed.reduce_scatter_tensor = discard
    load(env, "ops/basic/all_reduce.py", ["AllReduce"])
    load(env, "ops/basic/reduce_scatter.py", ["ReduceScatter"])
    env["torch"].distributed.all_reduce = discard
    env["torch"].promote_types = lambda a, b: a if a == b else "fp32"
    env["TensorSpec"].is_contiguous = lambda self: True
    env["gather_along_first_dim"] = gather
    Tensor.dim = lambda t: t.ndim
    Tensor.sum = reduce_bias
    Tensor.__add__ = add
    return env


def main():
    env = setup()
    axes = dict(
        activation=DTYPES,
        mode=("local", "column", "row", "colSP", "rowSP"),
        route=("basic", "linear", "separate", "fusion"),
        recipe=("plain", "current", "high", "restore"),
        grad=("disabled", "bias", "input", "weight", "both"),
        amp=BITS,
        nonTN=BITS,
    )
    body = profile(
        "LinearOpsMeta",
        axes,
        "out auxX auxW savedX savedW qdy db dx dw".split(),
        lambda c, fake: run(env, c, fake),
    )
    Path("ExtractedLinearOpsCorrectness.lean").write_text("import Metadata\n\n" + body + "\n")


if __name__ == "__main__":
    main()
