# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Follow the FP8 workspace and gradients through LayerNormLinear and its op boundary."""

from pathlib import Path
from types import SimpleNamespace as NS

from layers.NormLinear import check_admission as public
from layers.NormLinear import correctness as layer
from symbolic import explore, render
from values import Value, option

FLAGS = (
    "rms returnNorm returnInput dx dw first later present override dequant compile fuse delay"
    " overwrite"
).split()
NAMES = (
    "y returnedNorm returnedInput dx dgamma dbeta dw bias lateW lateB before main marked queued"
    " workspace custom"
).split()


def train_step(env, scope, flags):
    settings = dict(flags, cache=flags["first"] or flags["later"])
    c, model, x = public.fresh(env, scope, settings, layer.configure)
    eager = env["_LayerNormLinear"]
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: c.compile
    ctx = NS(custom=False)
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return eager.forward(ctx, *args)

    def custom(args):
        torch.is_grad_enabled = lambda: False
        ctx.custom = True
        out, ln, ws, saved, attrs = env["_layernorm_linear_forward_impl"](args)
        ctx.bwd = env["LayerNormLinearBwdArgs"]()
        ctx.saved_tensors = env["_layernorm_linear_setup_ctx"](
            ctx.bwd, args, (out, ln, ws), attrs, saved
        )
        return out, ln, ws

    env["_layernorm_linear_op"] = custom
    eager.apply = apply
    out = model.forward(x, bool(c.first) if c.cache else None)
    y, *rest = out if isinstance(out, tuple) else (out,)
    z = rest.pop(0) if c.returnNorm else None
    rx = rest.pop(0) if c.returnInput else None
    assert not rest
    g = Value((layer.M, layer.N), "a.g")
    gn = Value(x.shape, "a.gn") if z is not None else None
    if ctx.custom:
        ctx.bwd.setup_saved_tensors(ctx)
        ctx.bwd.setup_grad_outputs((g, gn, None))
        dx, dg, dt, dw, db = env["_layernorm_linear_backward_impl"](ctx.bwd)
    else:
        gx = Value(x.shape, "a.gx") if rx is not None else None
        dx, dg, dt, dw, db, meta = eager.backward(ctx, g, gn, None, gx)
        assert meta is None and ctx.backward_objects is None
    w, b = model.weight, model.bias
    assert w.grad is None and b.grad is None
    before = w.main_grad.term
    mark = layer.boolean(w.grad_added_to_main_grad)
    queue = model.wgrad_store.context
    size = queue.qsize() if queue is not None else 0
    assert size in (0, 1)
    if c.delay:
        model.backward_dw()
        assert queue.empty()
    return (
        c.nf,
        c.nb,
        y.term,
        option(z),
        option(rx),
        option(dx),
        dg.term,
        option(dt),
        option(dw),
        option(db if b.requires_grad else None),
        option(w.grad),
        option(b.grad),
        before,
        w.main_grad.term,
        mark,
        layer.boolean(size == 1),
        option(model._fp8_workspaces.get("weight")),
        layer.boolean(ctx.custom),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env, scope = public.setup()
    terms, count = explore(
        FLAGS, lambda flags: train_step(env, scope, dict(flags, fp8=True, bias=True, trainB=True))
    )
    print("LayerNormLinear FP8 values", count, "paths", flush=True)
    nf, nb, *fields = map(render, terms)
    body = "\n    ".join(f"{key} := {v}" for key, v in zip(NAMES, fields, strict=True))
    Path("ExtractedNormLinearQuantized.lean").write_text(
        "import NormLinearQuantizedSpec\n\n"
        "namespace NormLinearFP8\nopen NormLinearChecked NormLinear TELinear Joint\n"
        "def step {m n k : ℕ} (u : Norm m k) (t : Tex n k) (q : Quant m n k) "
        "(c : Batch) (a : Inputs m n k) (old cached : Mat n k) : Output m n k :=\n"
        f"  let nf := {nf}\n  let nb := {nb}\n  {{ {body} }}\n"
        "end NormLinearFP8\n"
    )


if __name__ == "__main__":
    emit()
