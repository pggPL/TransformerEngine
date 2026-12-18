# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run the fused Q projection, its saved state, and the Linear backward adapter."""

import __future__
import builtins
import functools
import itertools
import math
import weakref
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, load


class Value:
    dtype = B
    device = "gpu"
    main_grad = object()

    def __init__(self, term, shape):
        self.term, self.shape = term, tuple(shape)

    def detach(self):
        return self

    def contiguous(self):
        return self

    def reshape(self, *shape):
        if isinstance(shape[0], tuple):
            (shape,) = shape
        size = math.prod(self.shape)
        full = tuple(-size // math.prod(shape) if n == -1 else n for n in shape)
        assert math.prod(full) == size
        return Value(self.term, full)

    def view(self, *shape):
        return self if shape == ("fp8",) else self.reshape(*shape)

    def stride(self, index):
        return math.prod(self.shape[index + 1 :])

    def unsqueeze(self, dim):
        assert dim == 1
        return self.reshape(self.shape[0], 1, -1)

    def expand(self, s, b, d):
        assert self.shape == (s, 1, d)
        return Value(self.term, (s, b, d))

    def to(self, dtype):
        assert dtype == B
        return self


class MX(Value):
    _with_gemm_swizzled_scales = False

    def __init__(self, term=None, shape=None, **kw):
        if kw:
            term = kw["rowwise_data"].term
            assert kw["columnwise_data"].term == term
            assert kw["rowwise_scale_inv"].term == "row"
            assert kw["columnwise_scale_inv"].term == "col"
            assert kw["rowwise_data"].shape == kw["columnwise_data"].shape == shape
            assert kw["rowwise_scale_inv"].shape == (*shape[:-1], shape[-1] // 32)
            assert kw["columnwise_scale_inv"].shape == (shape[0] // 32, *shape[1:])
            assert kw["dtype"] == B and not kw["with_gemm_swizzled_scales"]
        super().__init__(term, shape)
        self._rowwise_data = self
        self._rowwise_scale_inv = object()

    def update_usage(self, rowwise_usage, columnwise_usage):
        self.usage = (rowwise_usage, columnwise_usage)


def imports(name, globals, locals, fromlist, level):
    return {
        (0, "__future__", ("annotations",)): __future__,
        (0, "cuda.bindings", ("driver",)): NS(driver=NS(CUstream=int)),
        (2, "module._common", ("apply_normalization",)): NS(apply_normalization=norm),
        (2, "module.linear", ("LinearBwdArgs", "_linear_backward_impl")): NS(
            LinearBwdArgs=NS, _linear_backward_impl=linear
        ),
    }[level, name, tuple(fromlist)]


def norm(x, out, g, b, eps, q, dtype, kind, margin, z):
    assert kind == "RMSNorm" and out is b is None and eps == 1e-5 and dtype == B
    assert (q is not None) == cfg.fp8 and z == cfg.centered
    if q is not None:
        assert q.rowwise and q.columnwise
    v = MX if q else Value
    return (
        v(f"(o.norm fp8 centered {x.term} {g.term})", x.shape),
        None,
        Value(f"(o.stat {x.term})", (x.shape[0],)),
    )


def project(x, w, c, r, *, w_out_in, stream, **scales):
    assert w_out_in and stream == 1
    assert x.shape == (cfg.tokens, 64) and w.shape == (384, 64)
    assert c.shape == r.shape == (cfg.tokens, 32)
    if cfg.fp8:
        assert scales == dict(x_scale=x._rowwise_scale_inv, w_scale=w._rowwise_scale_inv)
        assert w.usage == (True, None)
    else:
        assert not scales
    term = f"(o.project fp8 {x.term} {w.term} {c.term} {r.term})"
    shape = (cfg.tokens, 3, 128)
    return dict(
        out_fp8_row=Value(term, shape),
        out_fp8_col=Value(term, shape),
        out_scales_row=Value("row", (cfg.tokens, 3, 4)),
        out_scales_col=Value("col", (cfg.tokens // 32, 3, 128)),
    )


class RotaryBackward:
    def __getitem__(self, grid):
        def apply(d, c, r, *args, **kwargs):
            assert d.shape == (cfg.tokens, 3, 128)
            assert args == (96, 32, 3, 1, None, None, None, 384, 128, 32, 32, 0, 1)
            assert kwargs == dict(INVERSE=False, REMOVE_INTERLEAVING=False)
            d.term = f"(o.rotateBack {d.term} {c.term} {r.term})"

        return apply


def linear(a):
    assert a.requires_dgrad and a.requires_wgrad and a.saved_weight is a.weight_fp8
    assert a.fp8 == cfg.fp8 == a.is_weight_param_quantized
    assert not a.tensor_parallel and a.tp_size == 1 and a.sequence_parallel == cfg.sequence
    assert a.wgrad_store is cfg.store and a.fuse_wgrad_accumulation == cfg.fuse
    if cfg.fuse:
        assert (
            a.origin_weight_ref() is a.saved_weight
            and a.main_grad_func() is a.saved_weight.main_grad
        )
    if cfg.fp8:
        assert a.grad_output_quantizer.optimize_for_gemm and a.inputmat.usage == (False, True)
    else:
        assert a.grad_output_quantizer is None
    d, x, w = a.grad_output, a.inputmat, a.saved_weight
    assert d.shape == (cfg.tokens, 384)
    res = f"(o.linearBack fp8 fuse delay {d.term} {x.term} {w.term})"
    return Value(res + ".2", w.shape), Value(res + ".1", x.shape), None


def norm_back(d, x, sigma, g, margin, z):
    assert z == cfg.centered and x.shape == d.shape == (cfg.tokens, 64)
    res = f"(o.normBack centered {d.term} {x.term} {sigma.term} {g.term})"
    return Value(res + ".1", d.shape), Value(res + ".2", g.shape)


cfg = NS()
env = dict(
    __builtins__=dict(vars(builtins), __import__=imports),
    functools=functools,
    weakref=weakref,
    os=NS(getenv=lambda key, default: default),
    torch=NS(
        autograd=NS(Function=object),
        bfloat16=B,
        float8_e4m3fn="fp8",
        cuda=NS(current_stream=lambda device: NS(cuda_stream=1)),
    ),
    tex=NS(rmsnorm_bwd=norm_back),
    get_distributed_world_size=lambda p: p,
    DType=NS(kFloat8E4M3="fp8"),
    MXFP8_BLOCK_SCALING_SIZE=32,
    QuantizedTensor=MX,
    MXFP8Tensor=MX,
    MXFP8Quantizer=NS,
    rotary_bwd_q_kernel=RotaryBackward(),
)
load(env, "attention/fused_mla_q_uproj.py", ["FusedMLAQUpProjFunction", "FusedMLAQUpProjRopeQuant"])
env["FusedMLAQUpProjRopeQuant"]._kernel = staticmethod(lambda: project)
op = env["FusedMLAQUpProjFunction"]


def run(b, fp8, centered, fuse, delay, sequence, tp=None, kind="RMSNorm"):
    s = 64
    cfg.tokens = s * b
    cfg.fp8, cfg.centered, cfg.fuse, cfg.sequence = fp8, centered, fuse, sequence
    cfg.store = object() if delay else None
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    x = Value("a.x", (s, b, 64))
    g = Value("a.gamma", (64,))
    w = (MX if fp8 else Value)("a.w", (384, 64))
    c, r = [Value(name, (s, 1, 1, 32)) for name in ("a.cos", "a.sin")]
    q = op.forward(
        ctx,
        x,
        g,
        w,
        c,
        r,
        cfg.store,
        fuse,
        3,
        128,
        96,
        32,
        s,
        b,
        tp,
        sequence,
        1e-5,
        kind,
        centered,
    )
    assert q.shape == (s, b, 3, 128)
    dx, dg, dw, *rest = op.backward(ctx, Value("a.dq", q.shape))
    assert rest == [None] * 15 and (dx.shape, dg.shape, dw.shape) == (x.shape, g.shape, w.shape)
    return f"⟨{q.term}, {dx.term}, {dg.term}, {dw.term}⟩"


if __name__ == "__main__":
    terms = {run(b, *flags) for b in (1, 3) for flags in itertools.product((False, True), repeat=5)}
    (term,) = terms
    for tp, kind, msg in [(2, "RMSNorm", "TP>1"), (1, "LayerNorm", "RMSNorm only")]:
        try:
            run(1, False, False, False, False, False, tp, kind)
        except RuntimeError as err:
            assert msg in str(err)
        else:
            raise AssertionError("Missing rejection")
    Path("ExtractedMLA.lean").write_text(
        "import MLASpec\nnamespace MLA\ndef extracted {T : Type} (o : Ops T) (a : Input T) (fp8"
        f" centered fuse delay : Bool) : Output T :=\n  {term}\nend MLA\n"
    )
