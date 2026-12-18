# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract public routing, fake and real metadata and eager weight updates."""

import ast
import dataclasses
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F, ROOT, load
from symbolic import explore, render
from layers.NormLinear.correctness_support import install_fake, snapshot
from layers.Linear.memory_support import environment

sys.path.insert(0, str(ROOT.parents[1] / "tests/lean"))
import public_linear
from extract import assignment, branch, fragment, function
from metadata import Dim
from values import Value, option
from layers.NormLinear import correctness_parallel

SOURCE = "module/layernorm_linear.py"
M, K, N = map(Dim, ("d.m", "d.k", "d.n"))
META = (
    "x32 w32 trainB rms fp8 nonTN train dx dw bias returnNorm cache first present override dequant"
    .split()
)
TRAIN = (
    "rms centered fused returnNorm returnInput bias returnB trainB dx dw fp8 fuse delay overwrite"
    " first later".split()
)
GUARD = "train dx fp8 fuse delay returnInput quantOut quantIn skip opaque offload manual".split()
NAMES = "inp ln_weight ln_bias weight bias weight_workspace".split()
SAVED = "inputmat weight_fp8 saved_weight bias ln_weight ln_out mu rsigma".split()
TREE = ast.parse((ROOT / SOURCE).read_text())
INIT = function(
    "__init__",
    next(t for t in TREE.body if isinstance(t, ast.ClassDef) and t.name == "LayerNormLinear"),
)
ROUTING = fragment(
    *(
        assignment(INIT, "self." + key)
        for key in (
            "use_bias",
            "return_bias",
            "apply_bias",
            "return_input",
            "return_layernorm_output",
            "return_layernorm_output_gathered",
            "fuse_wgrad_accumulation",
            "wgrad_store",
        )
    ),
    branch(INIT, "self.parallel_mode == 'row' and self.apply_bias"),
)


def boolean(x):
    return "true" if x else "false"


def setup():
    env = environment(True)
    install_fake(env)
    env["Float8TensorStorage"].dequantize = lambda t, dtype: Parameter(t.shape, t.term, dtype == F)
    load(env, SOURCE, ["_layernorm_linear_forward_fake", "_layernorm_linear_backward_fake"])
    load(env, "module/_common.py", ["compile_unsupported_quantizer_reason"])
    guard = "_compile_eager_fallback_reason"
    setattr(env["Linear"], guard, load(env, SOURCE, [guard], "LayerNormLinear")[guard])
    return env


class Parameter(Value):
    def __init__(self, shape, term, fp32):
        super().__init__(shape, term)
        self.dtype = F if fp32 else B

    def to(self, dtype):
        assert dtype == B
        return self if self.dtype == B else Value(self.shape, self.term)


def configure(env, flags):
    settings = dict.fromkeys(set(TRAIN + META + GUARD), False)
    settings.update(train=True, nonTN=True, opaque=True)
    settings.update(flags)
    settings["delay"] = bool(settings["delay"])
    c = NS(
        parallel=None,
        sequence=False,
        group=1,
        overlap="",
        fsdp_group=None,
        fsdp2=False,
        save=False,
        **settings,
    )
    c.returnB = c.bias and c.returnB
    c.extra = c.returnInput
    env["nonTN"] = c.nonTN
    env["is_cpu_offload_enabled"] = lambda: c.offload
    env["is_value_opaque_quantizer"] = lambda _: c.opaque
    state = env["FP8GlobalStateManager"]
    state.is_fp8_enabled = lambda: c.fp8
    override = ("dequantized" if c.dequant else "high_precision") if c.fp8 and c.override else None
    state.get_fp8_recipe = lambda: NS(backward_override=override, custom=lambda: False)
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: False
    torch.is_grad_enabled = lambda: c.train
    x = Parameter((M, K), "a.x", c.x32)
    w = Parameter((N, K), "a.w", c.w32)
    b = Parameter((N,), "a.b", c.w32) if c.bias else None
    w.requires_grad, x.requires_grad = c.dw, c.dx
    w.overwrite_main_grad = c.overwrite
    w.main_grad = Value(w.shape, "old")
    w.grad_added_to_main_grad = False
    if b is not None:
        b.requires_grad = c.trainB

    def quantizer(role):
        if not c.fp8:
            return None
        q = env["Float8CurrentScalingQuantizer"]()
        q.role = role
        return q

    workspace = None
    if c.fp8 and c.cache and c.present:
        q = quantizer("weight")
        q.set_usage(rowwise=True, columnwise=True)
        workspace = env["Float8TensorStorage"](w, q)
        workspace.term = "cached"
    layer = public_linear.module(env, c, w, b, quantizer, workspace)
    exec(
        ROUTING,
        env,
        dict(
            self=layer,
            bias=c.bias,
            return_bias=c.returnB,
            return_input=c.returnInput,
            return_layernorm_output=c.returnNorm,
            return_layernorm_output_gathered=False,
            delay_wgrad_compute=c.delay,
            fuse_wgrad_accumulation=c.fuse,
            ub_bulk_wgrad=False,
        ),
    )
    layer.layer_norm_weight = Parameter((K,), "a.gamma", c.w32)
    layer.layer_norm_weight.requires_grad = True
    layer.layer_norm_bias = None if c.rms else Parameter((K,), "a.beta", c.w32)
    if not c.rms:
        layer.layer_norm_bias.requires_grad = True
    layer.normalization = "RMSNorm" if c.rms else "LayerNorm"
    layer.eps = "a.eps"
    layer.zero_centered_gamma = c.centered
    layer.fwd_ln_sm_margin = layer.bwd_ln_sm_margin = layer.inf_ln_sm_margin = 0

    def forward(rms, x, gamma, beta, eps, out, q, dtype, margin, centered):
        assert out is None and dtype == B and margin == 0 and not hasattr(c, "nf")
        c.nf = (
            f"u.fwd {boolean(rms)} {boolean(centered)} {eps} {x.term} {gamma.term} {option(beta)}"
        )
        z = Value(x.shape, "nf.y")
        mu, rs = Value((M,), "nf.mean"), Value((M,), "nf.inv")
        mu.dtype = rs.dtype = F
        return (z if q is None else q(z)), (None if rms else mu), rs

    def backward(rms, g, x, mu, s, w, margin, centered, extra=None):
        assert margin == 0 and not hasattr(c, "nb") and g.shape == x.shape
        op = f"u.bwd {boolean(rms)}" if extra is None else "u.bwdAdd"
        arg = option(mu) if extra is None else extra.term
        c.nb = f"{op} {boolean(centered)} {g.term} {x.term} {arg} {s.term} {w.term}"
        result = Value(x.shape, "nb.dx"), Value(w.shape, "nb.dgamma")
        return result if rms else (*result, Value(w.shape, "nb.dbeta"))

    tex = env["tex"]
    tex.layernorm_fwd = lambda *args: forward(False, *args)
    tex.rmsnorm_fwd = lambda x, w, *rest: forward(True, x, w, None, *rest)
    tex.layernorm_bwd = lambda *args: backward(False, *args)
    tex.rmsnorm_bwd = lambda g, x, *rest: backward(True, g, x, None, *rest)
    tex.rmsnorm_bwd_add = lambda g, x, r, *rest: backward(True, g, x, None, *rest, extra=r)
    env["_rmsnorm_bwd_add_supported"] = lambda _: c.fused
    return c, layer, x


def guard(env, flags):
    c, layer, x = configure(env, flags)
    layer.fsdp_group = 1 if c.manual else None
    reason = layer._compile_eager_fallback_reason(
        x,
        object() if c.skip else None,
        c.quantOut,
        c.quantIn,
        c.train,
        False,
        layer._get_quantizers(c.quantOut, c.quantIn, c.train),
    )
    return (boolean(reason is None),)


def metadata(env, side, flags):
    c, layer, x = configure(env, flags)
    torch = env["torch"]
    torch.compiler.is_compiling = lambda: True
    trace = []
    first = bool(c.first) if c.cache else None
    workspace = layer._fp8_workspaces.get("weight")
    outputs = []

    def convert(t):
        return env["to_tensor_spec"](t) if side == "fake" and t is not None else t

    def compiled(args):
        torch.is_grad_enabled = lambda: False
        assert args.inp is x and args.weight is layer.weight and args.bias is layer.bias
        assert args.ln_weight is layer.layer_norm_weight and args.ln_bias is layer.layer_norm_bias
        assert args.wgrad_store is None and args.activation_dtype == B
        assert args.input_requires_grad == c.dx and args.weight_requires_grad == c.dw
        assert args.bias_requires_grad == (c.bias and c.trainB)
        assert args.ln_weight_requires_grad and args.ln_bias_requires_grad == (not c.rms)
        assert args.is_grad_enabled == c.train and args.fp8 == c.fp8
        assert args.return_layernorm_output == c.returnNorm
        assert args.normalization == layer.normalization and args.eps == layer.eps
        assert args.input_quantizer is layer.quantizers["scaling_fwd"][0]
        assert args.weight_quantizer is layer.quantizers["scaling_fwd"][1]
        assert args.grad_output_quantizer is (
            layer.quantizers["scaling_bwd"][0] if c.train else None
        )
        assert (
            args.output_quantizer is args.grad_input_quantizer is args.grad_weight_quantizer is None
        )
        assert args.weight_workspace is (None if first else workspace)
        assert args.cache_weight == c.cache and args.is_first_microbatch is first
        assert (
            args.backward_override
            == env["FP8GlobalStateManager"].get_fp8_recipe().backward_override
        )
        assert not args.debug and not args.cpu_offloading and not args.tensor_parallel
        aliases = {name: convert(getattr(args, name)) for name in NAMES}
        args = dataclasses.replace(args, **aliases)
        y, z, ws, saved, attrs = env["_layernorm_linear_forward_" + side](args)
        outputs.extend((y, z, ws))
        if side == "fake":
            assert y.requires_grad == c.train and (z is None or z.requires_grad == c.train)
        trace.extend(snapshot((y, z, ws), aliases, {}))
        if not c.train:
            assert attrs is saved is None
            trace.extend(["none"] * 21)
            return y, z, ws
        assert not attrs["fsdp_shapes"] and not attrs["ln_out_needs_gather"]
        assert not attrs["is_weight_param_quantized"]
        aliases.update(ln_out=z, new_weight_workspace=ws, out=y)
        assert not any(t is v for t in saved if t is not None for v in aliases.values())
        trace.extend(snapshot(saved, aliases, {}, attrs["saved_tensor_aliases"]))
        b = env["LayerNormLinearBwdArgs"]()
        restored = env["_layernorm_linear_setup_ctx"](b, args, (y, z, ws), attrs, saved)
        b.setup_saved_tensors(NS(saved_tensors=restored))
        values = tuple(getattr(b, name) for name in SAVED)
        trace.extend(snapshot(values, aliases, {}))
        g = convert(Value((M, N), "a.g"))
        gz = convert(Value((M, K), "a.gn")) if z is not None else None
        b.setup_grad_outputs((g, gz, None))
        aliases.update(g=g, gz=gz)
        grads = env["_layernorm_linear_backward_" + side](b)
        trace.extend(snapshot(grads, aliases, {}))
        return y, z, ws

    env["_layernorm_linear_op"] = compiled
    output = layer.forward(x, first)
    y, z, ws = outputs
    if c.returnNorm:
        assert isinstance(output, tuple) and len(output) == 2 and output[0] is y and output[1] is z
    else:
        assert output is y and z is None
    assert layer._fp8_workspaces.get("weight") is (ws if ws is not None else workspace)
    assert len(trace) == 24
    return trace


class Previous(Value):
    added = None

    def add_(self, part):
        assert self.shape == part.shape and self.dtype == part.dtype and self.added is None
        self.added = part
        return self


def eager(env, flags, prior=False):
    c, layer, x = configure(env, flags)
    w, b = layer.weight, layer.bias
    if prior:
        w.grad = prevW = Previous(w.shape, "prevW")
        b.grad = prevB = Previous(b.shape, "prevB")
        w.main_grad.term = "start"

        def head():
            assert w.main_grad.term == "start"
            w.main_grad.term = "old"
            return "first"

        layer.wgrad_store.put([], head)
    fn = env["_LayerNormLinear"]
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)

    def apply(*args):
        env["torch"].is_grad_enabled = lambda: False
        return fn.forward(ctx, *args)

    fn.apply = apply
    out = layer.forward(x, True if c.first else (False if c.later else None))
    y, *rest = out if isinstance(out, tuple) else (out,)
    rb = rest.pop(0) if c.returnB else None
    z = rest.pop(0) if c.returnNorm else None
    rx = rest.pop(0) if c.returnInput else None
    assert not rest
    gn = Value(x.shape, "a.gn") if z is not None else None
    gx = Value(x.shape, "a.gx") if rx is not None else None
    dx, dg, dbeta, dw, db, meta = fn.backward(ctx, Value((M, N), "a.g"), gn, None, gx)
    assert meta is None and ctx.backward_objects is None
    if rb is not None:
        assert rb is b and db is None
        db = Value((N,), "a.gb")
    if b is not None and not b.requires_grad:
        db = None
    if prior:
        assert layer.wgrad_store.pop() == ("first", [])
        assert prevW.added is prevB.added is None
    else:
        assert w.grad is None and (b is None or b.grad is None)
    before = w.main_grad.term
    mark = boolean(w.grad_added_to_main_grad)
    queue = layer.wgrad_store.context
    size = queue.qsize() if queue is not None else 0
    assert size in (0, 1)
    if c.delay:
        layer.backward_dw()
        assert queue.empty()
    if prior:
        assert w.grad is prevW and b.grad is prevB
        lateW, lateB = prevW.added, prevB.added
    else:
        lateW, lateB = w.grad, None if b is None else b.grad
    return (
        c.nf,
        c.nb,
        y.term,
        option(z),
        option(rx),
        option(rb),
        option(dx),
        dg.term,
        option(dbeta),
        option(dw),
        option(db),
        option(lateW),
        option(lateB),
        before,
        w.main_grad.term,
        mark,
        boolean(size == 1),
        option(layer._fp8_workspaces.get("weight")),
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    lines = [
        "import NormLinearCorrectnessSpec",
        "namespace NormLinearChecked",
        "open NormLinear TELinear Joint NormMeta",
    ]
    for side in ("impl", "fake"):
        terms, count = explore(META, lambda flags: metadata(env, side, flags))
        print("LayerNormLinear", side, count, "metadata paths", flush=True)
        values = ",\n   ".join(map(render, terms))
        lines.append(f"def {side} (c : Profile) (d : Dims) : List Slot :=\n  [{values}]")
    (term,), count = explore(GUARD, lambda flags: guard(env, flags))
    lines.append(f"def accepted (c : Admission) : Bool := {render(term)}")
    print("LayerNormLinear admission", count, "paths", flush=True)
    for bits in product((False, True), repeat=5):
        cfg = dict(zip(("fp8", "trainB", "fuse", "first", "overwrite"), bits, strict=True))
        cfg.update(delay=True, dw=True, bias=True)
        assert eager(env, cfg) == eager(env, cfg, prior=True)
    terms, count = explore(TRAIN, lambda flags: eager(env, flags))
    print("LayerNormLinear updates", count, "paths", flush=True)
    nf, nb, *terms = map(render, terms)
    names = (
        "y returnedNorm returnedInput returnedB dx dgamma dbeta dw bias lateW lateB before main"
        " marked queued workspace".split()
    )
    body = "\n    ".join(f"{key} := {v}" for key, v in zip(names, terms, strict=True))
    lines.append(
        "def implTraining {m n k : ℕ} (u : Norm m k) (t : Tex n k) (q : Quant m n k) "
        "(c : Train) (a : Inputs m n k) (old : Mat n k) : Trace m n k :=\n"
        f"  let nf := {nf}\n  let nb := {nb}\n  {{ {body} }}"
    )
    lines.append("end NormLinearChecked")
    lines.append(correctness_parallel.emit(env, configure, INIT))
    Path("ExtractedNormLinearCorrectness.lean").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()
