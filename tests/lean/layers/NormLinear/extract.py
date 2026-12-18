# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace LayerNormLinear through its Python autograd function and GEMM wrapper."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, ROOT, discard, load, make_env
from symbolic import explore, render

# values imports the Linear extractor, which has the same basename as this script.
sys.path.insert(0, str(ROOT.parents[1] / "tests/lean"))
from values import Value, gemm, option

M, N, K = object(), object(), object()
SOURCE = "module/layernorm_linear.py"
FLAGS = "rms centered fused returnNorm returnInput bias returnB trainB dx dw".split()


def setup():
    env = make_env()
    env.update(
        no_torch_dynamo=lambda: lambda f: f,
        noop_cat=lambda xs: only(xs),
        prepare_for_saving=lambda *items: (items, None),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
        FP8GlobalStateManager=NS(fp8_graph_capturing=lambda: False),
        _layernorm_linear_op=None,
    )
    env["torch"].compiler = NS(is_compiling=lambda: False)
    env["torch"].is_grad_enabled = lambda: True
    env["tex"].generic_gemm = gemm
    load(env, "module/_common.py", ["apply_normalization", "_get_normalization_func"])
    load(
        env,
        SOURCE,
        [
            "LayerNormLinearFwdArgs",
            "LayerNormLinearBwdArgs",
            "_layernorm_linear_forward_impl",
            "_layernorm_linear_backward_impl",
            "_layernorm_linear_setup_ctx",
            "_layernorm_linear_eager",
        ],
    )
    env["_LayerNormLinear"] = NS(**load(env, SOURCE, ["forward", "backward"], "_LayerNormLinear"))
    methods = load(
        env,
        SOURCE,
        [
            "forward",
            "_get_weight_and_bias_tensors",
            "_get_weight_tensors",
            "_get_quantizers",
        ],
        "LayerNormLinear",
    )
    env["LayerNormLinear"] = type("LayerNormLinear", (), methods)
    return env


def only(items):
    (item,) = items
    return item


def boolean(value):
    return "true" if value else "false"


def run(env, flags):
    c = NS(**flags)
    ctx = NS()
    ctx.save_for_backward = lambda *items: setattr(ctx, "saved_tensors", items)

    def apply(*args):
        ctx.raw = env["_LayerNormLinear"].forward(ctx, *args)
        return ctx.raw

    def forward(rms, x, w, b, eps, out, q, dtype, margin, centered):
        assert out is q is None and dtype == B and margin == 0
        assert not hasattr(ctx, "nf")
        ctx.nf = f"u.fwd {boolean(rms)} {boolean(centered)} {eps} {x.term} {w.term} {option(b)}"
        mu = None if rms else Value((M,), "nf.mean")
        return Value((M, K), "nf.y"), mu, Value((M,), "nf.inv")

    def backward(rms, g, x, mu, s, w, margin, centered, extra=None):
        assert margin == 0 and not hasattr(ctx, "nb")
        if extra is None:
            op = f"u.bwd {boolean(rms)}"
            arg = option(mu)
        else:
            op = "u.bwdAdd"
            arg = extra.term
        ctx.nb = f"{op} {boolean(centered)} {g.term} {x.term} {arg} {s.term} {w.term}"
        result = Value((M, K), "nb.dx"), Value((K,), "nb.dgamma")
        return result if rms else (*result, Value((K,), "nb.dbeta"))

    tex = env["tex"]
    tex.layernorm_fwd = lambda *args: forward(False, *args)
    tex.rmsnorm_fwd = lambda x, w, *rest: forward(True, x, w, None, *rest)
    tex.layernorm_bwd = lambda *args: backward(False, *args)
    tex.rmsnorm_bwd = lambda g, x, *rest: backward(True, g, x, None, *rest)
    tex.rmsnorm_bwd_add = lambda g, x, r, *rest: backward(True, g, x, None, *rest, extra=r)
    env["_rmsnorm_bwd_add_supported"] = lambda _: c.fused
    env["_LayerNormLinear"].apply = apply
    x = Value((M, K), "a.x")
    x.requires_grad = c.dx
    layer = env["LayerNormLinear"]()
    layer.weight_names, layer.bias_names = ["weight"], ["bias"]
    layer.weight = Value((N, K), "a.w")
    layer.weight.requires_grad = c.dw
    layer.bias = Value((N,), "a.b") if c.bias else None
    if layer.bias is not None:
        layer.bias.requires_grad = c.trainB
    layer.use_bias = c.bias
    layer.return_bias = c.bias and c.returnB
    layer.apply_bias = c.bias and not layer.return_bias
    layer.gemm_bias_unfused_add = False
    layer.layer_norm_weight = Value((K,), "a.gamma")
    layer.layer_norm_weight.requires_grad = True
    layer.layer_norm_bias = None if c.rms else Value((K,), "a.beta")
    if layer.layer_norm_bias is not None:
        layer.layer_norm_bias.requires_grad = True
    layer.normalization = "RMSNorm" if c.rms else "LayerNorm"
    layer.zero_centered_gamma = c.centered
    layer.eps = "a.eps"
    layer.return_layernorm_output = c.returnNorm
    layer.return_layernorm_output_gathered = False
    layer.return_input = c.returnInput
    layer.fwd_ln_sm_margin = layer.bwd_ln_sm_margin = 0
    layer.activation_dtype = B
    layer.tp_size = layer.tp_group = 1
    layer.parallel_mode = layer.symmetric_ar_type = layer.fsdp_group = layer.ub_name = None
    layer.sequence_parallel = layer.is_fsdp2 = layer.fp8 = layer.fp8_calibration = False
    layer.ub_overlap_ag_fprop = layer.ub_overlap_rs_fprop = False
    layer.ub_overlap_ag_dgrad = layer.ub_overlap_rs_dgrad = False
    layer.ub_bulk_dgrad = layer.ub_bulk_wgrad = layer.fuse_wgrad_accumulation = False
    layer.wgrad_store = env["WeightGradStore"](False, False)
    layer.is_debug_iter = lambda: False
    layer.prepare_forward = lambda inp, **kwargs: inp
    layer.end_forward = discard

    outputs = layer.forward(x)
    y, *rest = outputs if isinstance(outputs, tuple) else (outputs,)
    b = rest.pop(0) if layer.return_bias else None
    z = rest.pop(0) if c.returnNorm else None
    inp = rest.pop(0) if c.returnInput else None
    assert not rest and all(a is b for a, b in zip(ctx.raw, (y, z, None, inp), strict=True))
    gn = Value(x.shape, "a.gn") if z is not None else None
    gx = Value(x.shape, "a.gx") if inp is not None else None
    dx, dg, dbeta, dw, db, meta = env["_LayerNormLinear"].backward(
        ctx, Value((M, N), "a.g"), gn, None, gx
    )
    assert meta is None
    if b is not None:
        assert b is layer.bias and db is None
        db = Value((N,), "a.gb")
    return (
        ctx.nf,
        ctx.nb,
        y.term,
        option(z),
        option(inp),
        option(b),
        option(dx),
        dg.term,
        option(dbeta),
        option(dw),
        option(db if c.trainB else None),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    terms, count = explore(FLAGS, lambda flags: run(env, flags))
    nf, nb, *values = map(render, terms)
    names = "y returnedNorm returnedInput returnedB dx dgamma dbeta dw bias".split()
    body = "\n    ".join(f"{k} := {v}" for k, v in zip(names, values, strict=True))
    Path("ExtractedNormLinear.lean").write_text(
        "import NormLinearSpec\n\nnamespace NormLinear\nopen TELinear Joint\n\n"
        "def extracted {m n k : ℕ} (u : Norm m k) (t : Tex n k) (c : Flags) "
        "(a : Inputs m n k) : Result m n k :=\n"
        f"  let nf := {nf}\n  let nb := {nb}\n  {{ {body} }}\n\nend NormLinear\n"
    )
    print("LayerNormLinear", count, "paths for", 2 ** len(FLAGS), "assignments")


if __name__ == "__main__":
    emit()
