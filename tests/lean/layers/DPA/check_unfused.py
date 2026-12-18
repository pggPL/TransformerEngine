# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run UnfusedDotProductAttention's high-precision path with checked logical axes."""

import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from extract import BASE, setup
from symbolic import explore, render


class Value:
    dtype = "fp16"

    def __init__(self, shape, term):
        self.shape = tuple(shape)
        self.term = term

    def size(self, axis):
        return self.shape[axis]

    def unary(self, op, shape=None):
        return Value(shape or self.shape, f"(.unary {op} {self.term})")

    def binary(self, op, rhs, shape=None):
        return Value(shape or self.shape, f"(.binary .{op} {self.term} {rhs.term})")

    def __add__(self, rhs):
        assert self.shape == rhs.shape
        return self.binary("add", rhs)

    def __mul__(self, x):
        assert 1 / x in (8, 16)
        return self.unary(f"(.scale {int(1/x)})")

    def __truediv__(self, x):
        assert x in (2, 4)
        return self.unary(f"(.divide {int(x)})")

    def __rmul__(self, x):
        assert x in (2, 4)
        return self.unary(f"(.times {int(x)})")

    def to(self, dtype):
        assert dtype == self.dtype
        return self

    def permute(self, *axes):
        return Value([self.shape[i] for i in axes], self.term)

    def transpose(self, i, j):
        axes = list(range(len(self.shape)))
        axes[i], axes[j] = axes[j], axes[i]
        return self.permute(*axes)

    def repeat_interleave(self, n, dim):
        assert n == 2 and dim == 2 and self.shape[2] == 2
        return self.unary(".duplicate", (*self.shape[:2], 4, self.shape[3]))

    def contiguous(self):
        return self

    def reshape(self, *shape):
        if -1 in shape:
            n = math.prod(self.shape) // -math.prod(shape)
            shape = tuple(n if d == -1 else d for d in shape)
        assert math.prod(shape) == math.prod(self.shape)
        return Value(shape, self.term)

    view = reshape

    def expand(self, *shape):
        assert shape == (2, -1, 3, -1) and self.shape == (1, 4, 1, 1)
        return self.unary(".broadcast", (2, 4, 3, 1))

    def __getitem__(self, index):
        assert index == (Ellipsis, slice(None, -1)) and self.shape == (2, 4, 3, 6)
        return self.unary(".removeSink", (2, 4, 3, 5))

    def masked_fill(self, mask, x):
        assert mask == "padding" and x == 0
        return self.unary(".zeroPads")


class Dropout:
    _forward_hooks = _forward_pre_hooks = _backward_hooks = _backward_pre_hooks = ()

    def __call__(self, t):
        return t.unary(".drop")


def unpack(t, cu, seqlen):
    assert (t.shape[0], cu, seqlen) in ((5, "cuQ", 3), (8, "cuKV", 5))
    return t.unary(".unpackQ" if cu == "cuQ" else ".unpackKV", (2, seqlen, *t.shape[1:]))


def pack(t, cu, count):
    assert t.shape == (2, 3, 4, 11) and cu == "cuQ" and count == 5
    return t.unary(".pack", (count, 4, 11))


def concat(ts, dim):
    x, y = ts
    assert dim == -1 and x.shape == (2, 4, 3, 5) and y.shape == (2, 4, 3, 1)
    return x.binary("sink", y, (2, 4, 3, 6))


def pad(mask, shape, mode, value):
    assert shape == (0, 1) and mode == "constant" and value is False
    return mask + "+"


def execute(env, layer, flags):
    c = NS(**flags)
    terms = {}
    fmt = "thd" if c.thd else "bshd" if c.batchFirst else "sbhd"
    layout = "_".join([fmt] * 3)
    env["QKVLayouts"] = (layout,)
    mask = "padding" if c.thd else "causal"
    env["dpa_utils"].get_full_mask = lambda sq, sk, attn_mask_type, **kw: (
        attn_mask_type,
        attn_mask_type,
        None,
        None,
    )

    def observe(name, t):
        assert name not in terms
        terms[name] = t.term
        return Value(t.shape, name)

    def bmm(a, b):
        if a.shape == (8, 3, 7):
            assert b.shape == (8, 7, 5)
            return observe("raw", a.binary("score", b, (8, 3, 5)))
        assert a.shape == (8, 3, 5) and b.shape == (8, 5, 11)
        return observe("context", a.binary("mix", b, (8, 3, 11)))

    def badd(base, a, b, beta, alpha):
        assert base.shape == (8, 3, 5) and beta == 0
        return bmm(a, b) * alpha

    def softmax(x, m, kind, scale, *, overwrite_output_grads):
        assert m == mask + ("+" if c.sink else "")
        assert kind == ("arbitrary" if c.sink else mask)
        assert overwrite_output_grads
        x = observe("logits", x)
        return observe("prob", x.unary(f"(.softmax {scale or 1})"))

    env["torch"].bmm = bmm
    env["torch"].baddbmm = badd
    layer.scale_mask_softmax = softmax
    layer.apply_qk_layer_scaling = bool(c.scaled)
    layer.softmax_type = "learnable" if c.sink else "vanilla"

    def operand(name, s, t, d):
        h = 2 if c.grouped and name != "q" else 4
        axes = {"bshd": (2, s), "sbhd": (s, 2), "thd": (t,)}
        return Value((*axes[fmt], h, d), f"(.input .{name})")

    bias = "pre_scale_bias" if c.pre else "post_scale_bias" if c.post else "no_bias"
    y = layer.forward(
        {},
        operand("q", 3, 5, 7),
        operand("k", 5, 8, 7),
        operand("v", 5, 8, 11),
        qkv_layout=layout,
        cu_seqlens_q="cuQ",
        cu_seqlens_kv="cuKV",
        max_seqlen_q=3,
        max_seqlen_kv=5,
        attn_mask_type=mask,
        attention_mask=mask,
        core_attention_bias_type=bias,
        core_attention_bias=Value((2, 4, 3, 5), "(.input .bias)") if bias != "no_bias" else None,
        softmax_offset=Value((1, 4, 1, 1), "(.input .offset)") if c.sink else None,
        softcap=4 if c.cap else 0,
    )
    assert y.shape == {"bshd": (2, 3, 44), "sbhd": (3, 2, 44), "thd": (5, 44)}[fmt]
    return *(terms[k] for k in ("raw", "logits", "prob", "context")), y.term


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env, _ = setup()
    env["torch"] = NS(
        float16="fp16",
        cuda=NS(current_device=lambda: 0),
        empty=lambda *s, **kw: Value(s, "unused"),
        tanh=lambda t: t.unary(".tanh"),
        cat=concat,
    )
    env.update(ConvertTHDtoBSHD=NS(apply=unpack), ConvertBSHDtoTHD=NS(apply=pack), F=NS(pad=pad))
    env["dpa_utils"].get_qkv_format = load(env, BASE + "utils.py", ["get_qkv_format"])[
        "get_qkv_format"
    ]
    methods = load(env, BASE + "backends.py", ["forward", "_forward"], "UnfusedDotProductAttention")
    layer = type("Unfused", (), methods)()
    vars(layer).update(
        softmax_scale=0.125,
        attention_type="cross",
        layer_number=2,
        return_max_logit=False,
        attention_dropout=Dropout(),
        attention_dropout_ctx=nullcontext,
    )
    keys = "thd batchFirst grouped scaled pre post cap sink".split()
    terms, count = explore(keys, lambda f: execute(env, layer, f))
    print("Unfused", count, "paths")
    lines = ["import DPAUnfusedSpec", "", "namespace Unfused"]
    for field, t in zip(
        (
            "score",
            "logits (raw : Expr)",
            "probs (logits : Expr)",
            "mix (prob : Expr)",
            "output (context : Expr)",
        ),
        terms,
        strict=True,
    ):
        lines.append(
            f"def {field.split()[0]} (c : Flags) {field[len(field.split()[0]):].strip()} : Expr"
            " :=\n  "
            + render(t)
        )
    lines.extend(["", "end Unfused", ""])
    Path("ExtractedDPAUnfused.lean").write_text("\n".join(lines))


if __name__ == "__main__":
    emit()
