# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace one public eager call and the lifetime of its backward operands."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, load
from symbolic import explore, render

# public_linear uses tests/lean/extract.py, distinct from NormLinear/extract.py.
sys.path.insert(0, str(ROOT.parents[1] / "tests/lean"))
import public_linear
from values import Value, setup

FIELDS = (
    "norm mean returned quantAct separate quantWeight active savedInput savedAct "
    "savedWeight savedStats prepBias quantGrad rebuild dgrad wgrad intoMain gemmBias "
    "queued clearAct normBwd deliverX deliverB"
).split()
M, N, K = object(), object(), object()


def environment(norm):
    env = setup()
    env["_linear_op"] = None
    env["preprocess"] = env["TransformerEngineBaseModule"].grad_output_preprocess
    env["quantize"] = env["tex"].quantize
    env["bgrad_quantize"] = env["tex"].bgrad_quantize
    if norm:
        src = "module/layernorm_linear.py"
        load(env, "module/_common.py", ["apply_normalization", "_get_normalization_func"])
        load(
            env,
            src,
            [
                "LayerNormLinearFwdArgs",
                "LayerNormLinearBwdArgs",
                "_layernorm_linear_forward_impl",
                "_layernorm_linear_backward_impl",
                "_layernorm_linear_setup_ctx",
                "_layernorm_linear_eager",
            ],
        )
        methods = load(
            env,
            src,
            [
                "forward",
                "_get_weight_and_bias_tensors",
                "_get_weight_tensors",
                "_get_quantizers",
                "_get_weight_quantizers",
            ],
            "LayerNormLinear",
        )
        env["Linear"] = type("LayerNormLinear", (env["Linear"],), methods)
        env["_LayerNormLinear"] = NS(**load(env, src, ["forward", "backward"], "_LayerNormLinear"))
        env["_layernorm_linear_op"] = None
    return env


def run(env, norm, flags):
    c = NS(
        parallel=None,
        sequence=False,
        group=1,
        overlap="",
        fsdp_group=None,
        fsdp2=False,
        returnB=False,
        extra=False,
        **{k: bool(v) for k, v in {"save": False, **flags}.items()},
    )
    x, w = Value((M, K), "x"), Value((N, K), "w")
    b = Value((N,), "b") if c.bias else None
    x.requires_grad, w.requires_grad = c.dx, c.dw
    w.main_grad = Value(w.shape, "old") if c.fuse and c.dw else None
    if w.main_grad is not None:
        w.main_grad.dtype = F
    if b is not None:
        b.requires_grad = c.trainB

    def quantizer(role):
        if not c.fp8:
            return None
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = role
        return q

    layer = public_linear.module(env, c, w, b, quantizer, None)
    if norm:
        layer.layer_norm_weight = Value((K,), "gamma")
        layer.layer_norm_weight.requires_grad = True
        layer.layer_norm_bias = None if c.rms else Value((K,), "beta")
        if not c.rms:
            layer.layer_norm_bias.requires_grad = True
        layer.normalization = "RMSNorm" if c.rms else "LayerNorm"
        layer.eps = 1e-5
        layer.zero_centered_gamma = False
        layer.return_layernorm_output = c.returnNorm
        layer.return_layernorm_output_gathered = False
        layer.fwd_ln_sm_margin = layer.bwd_ln_sm_margin = layer.inf_ln_sm_margin = 0

    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: c.fp8
    state.get_fp8_recipe = lambda: NS(backward_override=None, custom=lambda: False)
    torch = env["torch"]
    torch.is_grad_enabled = lambda: c.train
    ctx = NS()
    ctx.save_for_backward = lambda *items: setattr(ctx, "saved_tensors", items)
    fn = env["_LayerNormLinear" if norm else "_Linear"]

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return fn.forward(ctx, *args)

    fn.apply = apply
    tex = env["tex"]
    calls = {}
    trace = []
    seen = set()
    quantized_grads = []

    def norm_forward(rms, x, gamma, beta, eps, out, q, dtype, *rest):
        assert out is None and dtype == B
        trace.append("norm")
        z = Value(x.shape, "z")
        mu = None if rms else Value((M,), "mu")
        ctx.stats = (mu, Value((M,), "inv"))
        for stat in ctx.stats:
            if stat is not None:
                stat.dtype = F
        ctx.norm = z if q is None else q(z)
        return ctx.norm, *ctx.stats

    def norm_backward(rms, grad, *args):
        assert grad.shape == x.shape
        assert (grad is not calls["dgrad"][2]) == c.returnNorm
        trace.append("normBwd")
        seen.add("normBwd")
        data = Value(x.shape, "dx"), Value((K,), "dgamma")
        return data if rms else (*data, Value((K,), "dbeta"))

    def trace_gemm(a, ta, b, tb, out, q, dtype, bias, *args, **kwargs):
        layout = "fwd" if ta else ("wgrad" if tb else "dgrad")
        assert layout not in calls and q is None and kwargs["C"] is None
        trace.append(layout)
        if out is None:
            assert dtype == B
            out = Value({"fwd": (M, N), "wgrad": (N, K), "dgrad": (M, K)}[layout], layout)
        else:
            assert layout == "wgrad" and out is w.main_grad and dtype == F
        db = Value((N,), "db") if tb and bias is not None else None
        calls[layout] = (a, b, out, db)
        return out, db, None, None

    def trace_quantize(x, q, *args, **kwargs):
        trace.append(q.role)
        result = env["quantize"](x, q, *args, **kwargs)
        assert result._data is not None and result._transpose is None
        if q.role == "grad":
            quantized_grads.append(result)
        return result

    def trace_bgrad(x, q):
        trace.append("grad")
        db, dy = env["bgrad_quantize"](x, q)
        assert dy._data is not None and dy._transpose is None
        quantized_grads.append(dy)
        return db, dy

    def clear(*items):
        if norm and "wgrad" in calls and any(t is calls["wgrad"][0] for t in items):
            trace.append("clearAct")
            seen.add("clearAct")

    def preprocess(*args):
        trace.append("prep")
        dy, db = env["preprocess"](*args)
        if isinstance(dy, env["Float8TensorStorage"]):
            assert len(quantized_grads) == 1 and quantized_grads[0] is dy
            seen.add("quantGrad")
        ctx.dy = dy
        return dy, db

    tex.generic_gemm = trace_gemm
    tex.quantize = trace_quantize
    tex.bgrad_quantize = trace_bgrad
    env["TransformerEngineBaseModule"].grad_output_preprocess = preprocess
    tex.layernorm_fwd = lambda *args: norm_forward(False, *args)
    tex.rmsnorm_fwd = lambda x, w, *args: norm_forward(True, x, w, None, *args)
    tex.layernorm_bwd = lambda *args: norm_backward(False, *args)
    tex.rmsnorm_bwd = lambda *args: norm_backward(True, *args)
    env["clear_tensor_data"] = clear

    output = layer.forward(x)
    torch.is_grad_enabled = lambda: False
    y, z = output if isinstance(output, tuple) else (output, None)
    wt, act, result, _ = calls["fwd"]
    assert y is result and y.shape == (M, N)
    quant = env["Float8TensorStorage"]
    if isinstance(act, quant):
        seen.add("quantAct")
    if isinstance(wt, quant):
        seen.add("quantWeight")
    else:
        assert wt is w
    if norm:
        seen.add("norm")
        if ctx.stats[0] is not None:
            seen.add("mean")
        if z is not None:
            assert z is ctx.norm
            seen.add("returned")
    if act is not (ctx.norm if norm else x):
        seen.add("separate")
    if c.train and (norm or c.dx or c.dw or (c.bias and c.trainB)):
        seen.add("active")
        if norm:
            sx, sw, param, sb, gamma, sa, mu, inv = ctx.saved_tensors
            assert gamma is layer.layer_norm_weight and sx is x
            assert mu is ctx.stats[0] and inv is ctx.stats[1]
            seen.add("savedStats")
        else:
            sa, sw, param, sb = ctx.saved_tensors
            sx = sa
        assert param is w and sb is b and sw is wt
        assert sa is None or sa is act or sa is x
        if sx is x:
            seen.add("savedInput")
        if sa is act and act is not x and act is not z:
            seen.add("savedAct")
        if sw is not w:
            seen.add("savedWeight")
        g = Value((M, N), "g")
        if norm:
            gn = Value(x.shape, "gn") if z is not None else None
            dx, _, _, dw, db, _ = fn.backward(ctx, g, gn, None, None)
        else:
            dw, dx, db, _ = fn.backward(ctx, g, None, None)
        if dx is not None:
            seen.add("deliverX")
        if "dgrad" in calls:
            seen.add("dgrad")
        if c.delay:
            if not layer.wgrad_store.context.empty():
                assert "wgrad" not in calls
                seen.add("queued")
            layer.backward_dw()
            assert layer.wgrad_store.context.empty()
        if "wgrad" in calls:
            seen.add("wgrad")
            arg, dy, out, bg = calls["wgrad"]
            assert dy is ctx.dy
            if arg is not sa:
                assert isinstance(arg, quant) and sa is x
                seen.add("rebuild")
            if out is w.main_grad:
                seen.add("intoMain")
            else:
                assert out is (dw if dw is not None else w.grad)
            if bg is not None:
                seen.add("gemmBias")
        if db is not None and ("wgrad" not in calls or calls["wgrad"][3] is None):
            seen.add("prepBias")
        if b is not None and b.requires_grad and (db is not None or b.grad is not None):
            seen.add("deliverB")
    order = ["norm"] if norm else []
    if "quantAct" in seen:
        order += ["input", "weight"]
    order.append("fwd")
    if "active" in seen:
        order.append("prep")
        if "quantGrad" in seen:
            order.append("grad")
        if "rebuild" in seen:
            order.append("input")
        tail = ("normBwd", "wgrad") if "queued" in seen else ("wgrad", "clearAct", "normBwd")
        order += [k for k in ("dgrad", *tail) if k in seen]
    assert trace == order, (trace, order)
    return tuple("true" if k in seen else "false" for k in FIELDS)


def emit(name):
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    norm = name == "NormLinear"
    env = environment(norm)
    keys = "train fp8 dx dw bias trainB delay fuse".split() + (
        ["rms", "returnNorm"] if norm else ["save"]
    )
    terms, count = explore(keys, lambda flags: run(env, norm, flags))
    body = "\n".join(f"  {k} := {render(v)}" for k, v in zip(FIELDS, terms, strict=True))
    Path(f"Extracted{name}Memory.lean").write_text(
        f"import LinearMemorySupport\n\nnamespace {name}Memory\nopen ProjectionMemory\n\n"
        f"def python (c : Flags) : Events where\n{body}\n\nend {name}Memory\n"
    )
    print(name, "storage", count, "paths")
