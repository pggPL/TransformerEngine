# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract training values at the LayerNormMLP native and fused JIT boundaries."""

import ast
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, ROOT, Tensor, Unsupported, discard, load, make_env

FILE = "module/layernorm_mlp.py"
ACTS = "gelu geglu glu qgelu qgeglu relu reglu srelu sreglu silu swiglu clamped_swiglu".split()
BIAS = ("off", "applied", "returned")
BITS = (False, True)


class Value(Tensor):
    def __init__(self, shape, term, train=True):
        super().__init__(tuple(shape), B)
        self.term = term
        self.requires_grad = train

    def to(self, dtype):
        assert dtype == B
        return self

    def numel(self):
        assert self.shape in (("k",), ("n",))
        return self.shape[0]

    def __add__(self, other):
        assert self.shape == other.shape
        return Value(self.shape, f"({self.term} + {other.term})")

    def sum(self, dim):
        assert self.shape == ("m", "n") and dim == (0,)
        return Value("n", f"(db {self.term})")


def option(t):
    return "none" if t is None else f"(some {t.term})"


def gemm(
    a,
    ta,
    b,
    tb,
    out,
    q,
    dtype,
    bias,
    bdtype,
    gelu,
    gelu_in,
    grad,
    workspace,
    size,
    accumulate,
    *,
    alpha,
    beta,
    C,
    comm_overlap,
    comm_type,
    extra_output,
    bulk_overlap,
):
    assert q is out is C is comm_overlap is comm_type is extra_output is None
    assert dtype == bdtype == B and not accumulate and not bulk_overlap
    assert alpha == 1 and beta == 0
    weight = (b.shape[1], a.shape[1]) if tb else a.shape
    tex = {("n", "k"): "t₁", ("k", "h"): "t₂"}[weight]
    assert bias is None or bias.shape == weight[:1]
    db = pre = None
    if ta:
        assert not grad and not tb and gelu_in is None
        y = Value(("m", weight[0]), f"({tex}.tn {a.term} {b.term} {option(bias)})")
        if gelu:
            pre, y = y, activate("gelu", y)
    elif not tb:
        assert grad and bias is None and gelu == (gelu_in is not None)
        y = Value(("m", weight[1]), f"({tex}.nn {a.term} {b.term} none)")
        if gelu:
            y = pull("gelu", y, gelu_in)
    else:
        assert (grad or bias is None) and not gelu and gelu_in is None
        y = Value(weight, f"({tex}.nt {a.term} {b.term})")
        if bias is not None:
            db = Value(weight[:1], f"({tex}.reduce {b.term})")
    return y, db, pre, None


def activate(name, x, q=None):
    assert q is None and x.shape == ("m", "n")
    return Value("mh", f"(p.act .{name} {x.term})")


def pull(name, g, x, q=None):
    assert q is None and x.shape == ("m", "n") and g.shape == ("m", "h")
    return Value("mn", f"(p.actBack .{name} {g.term} {x.term})")


def add_bias(x, b):
    return Value(x.shape, f"(plusBias {x.term} {b.term})")


def bias_pull(g, x, b):
    dz = pull("gelu", g, add_bias(x, b))
    return dz.sum((0,)), dz


def setup():
    env = make_env()
    torch, tex = env["torch"], env["tex"]
    torch.compiler = NS(is_compiling=lambda: False)
    torch.get_rng_state, torch.set_rng_state = discard, discard
    env.update(
        _get_cuda_rng_state=discard,
        _set_cuda_rng_state=discard,
        no_torch_dynamo=lambda: lambda f: f,
        _layernorm_mlp_op=None,
        FP8GlobalStateManager=NS(
            fp8_graph_capturing=lambda: False,
            get_autocast_state=discard,
            set_autocast_state=discard,
        ),
        use_reentrant_activation_recompute=lambda: True,
        Float8Tensor=Unsupported,
        prepare_for_saving=lambda *ts: (ts, None),
        restore_from_func_ctx=lambda ctx: ctx.saved_tensors,
        gpu_autocast_ctx=lambda **kw: nullcontext(),
        bias_gelu_fused_=lambda x, b: activate("gelu", add_bias(x, b)),
        gelu_fused_=lambda x: activate("gelu", x),
        bgrad_dgelu_fused_=bias_pull,
        dgelu_fused_=lambda g, x: pull("gelu", g, x),
    )
    tex.generic_gemm = gemm
    for name in ACTS:
        setattr(tex, name, lambda x, q, name=name: activate(name, x, q))
        dname = "clamped_dswiglu" if name == "clamped_swiglu" else "d" + name
        setattr(tex, dname, lambda g, x, q, name=name: pull(name, g, x, q))
        setattr(tex, "dbias_d" + name, None)

    nodes = ast.parse((ROOT / FILE).read_text()).body
    for node in nodes:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in (
            "_ACT_FUNCS",
            "_CHECKPOINT_SAVED_ALIASES",
        ):
            exec(compile(ast.Module([node], []), FILE, "exec"), env)
    assert set(env["_ACT_FUNCS"]) == set(ACTS)
    load(env, "module/_common.py", ["apply_normalization", "_get_normalization_func"])
    load(env, "jit.py", ["bias_gelu_fused", "bgrad_dgelu_fused"])
    load(
        env,
        FILE,
        [
            "_act_func",
            "LayerNormMLPFwdArgs",
            "LayerNormMLPBwdArgs",
            "_layernorm_mlp_forward_impl",
            "_layernorm_mlp_setup_ctx",
            "_layernorm_mlp_recompute",
            "_layernorm_mlp_backward_impl",
            "_layernorm_mlp_eager",
        ],
    )
    env["_LayerNormMLP"] = NS(**load(env, FILE, ["forward", "backward"], "_LayerNormMLP"))
    methods = ["forward", "_get_quantizers", "_get_weight_quantizers", "_get_weight_tensors"]
    env["Layer"] = type("Layer", (), load(env, FILE, methods, "LayerNormMLP"))
    return env


def run(env, rms, bias, aux, dw1, dw2, act, fusion, centered, checkpoint):
    tex, torch = env["tex"], env["torch"]
    ctx, autograd = NS(), env["_LayerNormMLP"]
    ctx.save_for_backward = lambda *ts: setattr(ctx, "saved_tensors", ts)
    torch.is_grad_enabled = lambda: True
    calls = 0

    def apply(*args):
        torch.is_grad_enabled = lambda: False
        return autograd.forward(ctx, *args)

    def norm(is_rms, x, gamma, beta, eps, out, q, dtype, margin, zero):
        nonlocal calls
        calls += 1
        assert zero == centered and is_rms == rms
        assert eps == "a.eps" and q is out is None and dtype == B
        s = f"(p.norm c.rms c.centered {eps} {x.term} {gamma.term} {option(beta)})"
        return (
            Value("mk", s + ".y"),
            None if rms else Value("m", s + ".mean"),
            Value("m", s + ".inv"),
        )

    def backward(is_rms, g, x, mu, inv, gamma, margin, zero):
        assert zero == centered and is_rms == rms
        p = f"(p.normBack c.rms c.centered {g.term} {x.term} {option(mu)} {inv.term} {gamma.term})"
        return Value("mk", p + ".dx"), Value("k", p + ".dgamma"), Value("k", p + ".dbeta")

    tex.layernorm_fwd = lambda *args: norm(False, *args)
    tex.rmsnorm_fwd = lambda x, gamma, *args: norm(True, x, gamma, None, *args)
    tex.layernorm_bwd = lambda *args: backward(False, *args)
    tex.rmsnorm_bwd = lambda g, x, *args: backward(True, g, x, None, *args)[:2]
    autograd.apply = apply
    layer = env["Layer"]()
    layer.fp8 = layer.fp8_calibration = layer.is_fsdp2 = layer.fuse_wgrad_accumulation = False
    layer.ub_overlap_ag = layer.ub_overlap_rs = layer.ub_overlap_rs_dgrad = False
    layer.ub_bulk_wgrad = layer.ub_bulk_dgrad = False
    layer.sequence_parallel = layer.set_parallel_mode = False
    layer.return_layernorm_output_gathered = False
    layer.gemm_bias_unfused_add = layer.gemm_gelu_fusion = False
    layer.fsdp_group = layer.symmetric_ar_type = layer.activation_params = layer.fp8_meta = None
    layer.tp_size = layer.tp_group = 1
    layer.wgrad_store = env["WeightGradStore"](False, False)
    layer.is_debug_iter = lambda: False
    layer.prepare_forward = lambda x, **kw: x
    layer.end_forward = discard
    layer.activation_dtype = B
    layer.activation = act
    layer.bias_gelu_nvfusion = fusion
    layer.checkpoint = checkpoint
    layer.fwd_ln_sm_margin = layer.bwd_ln_sm_margin = 0
    layer.normalization = "RMSNorm" if rms else "LayerNorm"
    layer.zero_centered_gamma = centered
    layer.eps = "a.eps"
    layer.use_bias = bias != "off"
    layer.apply_bias = bias == "applied"
    layer.return_bias = bias == "returned"
    layer.return_layernorm_output = aux
    layer.layer_norm_weight = Value("k", "a.gamma")
    layer.layer_norm_bias = None if rms else Value("k", "a.beta")
    layer.fc1_weight = Value("nk", "a.w₁", dw1)
    layer.fc2_weight = Value("kh", "a.w₂", dw2)
    layer.fc1_bias = Value("n", "a.b₁")
    layer.fc2_bias = Value("k", "a.b₂")
    out = layer.forward(Value("mk", "a.x"))
    y, *rest = out if isinstance(out, tuple) else (out,)
    b = rest.pop(0) if bias == "returned" else None
    ln = rest.pop(0) if aux else None
    assert not rest
    residual = Value("mk", "a.residual") if aux else None
    dx, dg, db, w1, b1, w2, b2, other = autograd.backward(
        ctx, Value("mk", "a.g"), residual, None, None
    )
    assert other is None and calls == 1 + checkpoint
    if b is not None:
        assert b is layer.fc2_bias and b2 is None
        b2 = Value("k", "a.gb")
    return (
        y.term,
        option(b),
        option(ln),
        dx.term,
        dg.term,
        option(db),
        option(w1),
        option(b1),
        option(w2),
        option(b2),
    )


def extract():
    env, rows = setup(), {}
    count = 0
    for key in product(BITS, BIAS, BITS, BITS, BITS):
        for act, fusion, zero, checkpoint in product(ACTS, BITS, BITS, BITS):
            if fusion and act != "gelu":
                continue
            terms = run(env, *key, act, fusion, zero, checkpoint)
            row = tuple(t.replace(f".{act} ", "c.act ") for t in terms)
            route = (*key, fusion)
            if rows.setdefault(route, row) != row:
                raise ValueError(
                    f"Different trace for {key}, {act}, {fusion}, {zero}, {checkpoint}"
                )
            count += 1

    def emit(field, path=()):
        if path in rows:
            return rows[path][field]
        flag = ("rms", "bias", "aux", "dw₁", "dw₂", "biasGelu")[len(path)]
        if flag == "bias":
            arms = [emit(field, (*path, b)) for b in BIAS]
            if len(set(arms)) == 1:
                return arms[0]
            return (
                "(match c.bias with " + " ".join(f"| .{b} => {v}" for b, v in zip(BIAS, arms)) + ")"
            )
        no, yes = (emit(field, (*path, b)) for b in BITS)
        return yes if no == yes else f"(if c.{flag} then {yes} else {no})"

    fields = "y returnedB returnedNorm dx dgamma dbeta dw₁ db₁ dw₂ db₂".split()
    output = """import NormMLPSpec
namespace NormMLP
open Joint TELinear

def python {m k n h : ℕ} (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h)
    (c : Config) (a : Inputs m k n h) : Result m k n h where
"""
    output += "".join(f"  {field} := {emit(i)}\n" for i, field in enumerate(fields))
    Path("ExtractedNormMLP.lean").write_text(output + "\nend NormMLP\n")
    print(f"LayerNormMLP: {count} eager training configurations")


if __name__ == "__main__":
    extract()
