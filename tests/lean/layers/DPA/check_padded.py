# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the second backend probe and public head-width transformations."""

import ast
from dataclasses import replace
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from check_admission import setup_public
from correctness import Tensor, environment
from extract import BASE
from symbolic import explore, render


def setup():
    env = environment()
    setup_public(env)
    env.update(replace=replace, os=NS(environ={}, getenv=lambda _, d: d), F=NS(pad=pad))
    env["torch"].no_grad = lambda: lambda f: f
    for node in ast.parse((ROOT / BASE / "utils.py").read_text()).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            name = ast.unparse(node.targets[0] if isinstance(node, ast.Assign) else node.target)
            if name in ("BACKEND_SELECTION_ENV_VARS", "_should_pad_qkv_head_dim_cache"):
                env[name] = ast.literal_eval(node.value)
    load(env, BASE + "dot_product_attention.py", ["_pad_qkv_head_dim", "_trim_output"])
    helpers = load(
        env, BASE + "utils.py", ["should_pad_qkv_head_dim", "clear_should_pad_qkv_head_dim_cache"]
    )
    vars(env["dpa_utils"]).update(helpers)
    return env


def selection(flash, fused):
    return flash and not fused, NS(major=3), fused, 1, not (flash or fused), (flash, fused, True)


def decision(env, flags):
    c = NS(**flags)
    q = 64 if c.equal else 32
    params = env["AttentionParams"](
        head_dim_qk=q, head_dim_v=64, fp8=bool(c.fp8), fp8_meta={"recipe": NS(fp8_dpa=c.active)}
    )

    def choose(p):
        if p.head_dim_qk == q and p.head_dim_v == 64:
            return selection(bool(c.flash), bool(c.fused))
        assert p.head_dim_qk == p.head_dim_v == 64
        return selection(bool(c.largerFlash), bool(c.largerFused))

    env["get_attention_backend"] = choose
    return (env["should_pad_qkv_head_dim"](params, bool(c.packed), invalidate_cache=True),)


def history(env, flags):
    c = NS(**flags)
    env["os"].environ = {}
    params = env["AttentionParams"](head_dim_qk=32, head_dim_v=64)
    calls = []

    def choose(p):
        calls.append(p.head_dim_qk)
        return selection(False, p.head_dim_qk == 64)

    env["get_attention_backend"] = choose
    probe = env["should_pad_qkv_head_dim"]
    assert probe(params, False, invalidate_cache=True) and calls == [32, 64]
    params.is_training = not c.training
    if c.backend:
        env["os"].environ["NVTE_FUSED_ATTN"] = "0"
    env["get_attention_backend"] = lambda _: selection(False, False)
    return (probe(params, bool(c.packed), invalidate_cache=bool(c.invalidate)),)


def pad(t, amt):
    assert amt[0] == 0 and amt[1] > 0
    return Tensor((*t.shape[:-1], t.shape[-1] + amt[1]), t.dtype, t.device, t.term)


class Output:
    def __init__(self, shape):
        self.shape = shape

    def reshape(self, *shape):
        if shape[-1] == -1:
            shape = (*shape[:-1], self.shape[-2] * self.shape[-1])
        assert prod(shape) == prod(self.shape)
        return Output(shape)

    def __getitem__(self, idx):
        dots, col = idx
        assert dots is Ellipsis and col == slice(None, col.stop) and 0 < col.stop <= self.shape[-1]
        assert self.shape[-2] == 8
        return Output((*self.shape[:-1], col.stop))


def dispatch(env, flags):
    c = NS(**flags)
    qk = 64
    v = 64 if c.equal else 128 if c.left else 32
    prefix = (10,) if c.thd else (2, 5)
    fmt = "thd" if c.thd else "bshd"
    layer = env["DotProductAttention"](
        8,
        (qk, v),
        qkv_format=fmt,
        attn_mask_type="padding" if c.thd else "no_mask",
        return_max_logit=bool(c.maximum),
    )
    assert layer.fused_attention.scale == 0.125
    widths = []
    marker = object()

    def child(q, k, v, **kwargs):
        assert [x.term for x in (q, k, v)] == list("qkv")
        for t in (q, k, v):
            assert t.shape[:-1] == (*prefix, 8)
            widths.append(t.shape[-1])
        res = Output((*prefix, 8 * v.shape[-1]))
        return (res, marker) if c.maximum else res

    layer.fused_attention = child
    env["get_attention_backend"] = lambda p: selection(
        False, p.head_dim_qk == p.head_dim_v or not c.pad
    )
    env["dpa_utils"].get_attention_backend = env["get_attention_backend"]
    env["_attention_backends"] = state = dict(
        backend_selection_requires_update=True, attention_params=None
    )
    device = NS(type="cuda")
    args = [
        Tensor((*prefix, 8, d), "bf16", device, role)
        for d, role in zip([qk, qk, v], "qkv", strict=True)
    ]
    cu = Tensor((3,), ".int32", device)
    out = layer.forward(
        *args,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=5,
        max_seqlen_kv=5,
        checkpoint_core_attention=bool(c.replay),
    )
    pair = isinstance(out, tuple)
    if pair:
        out, maximum = out
        assert maximum is marker
    assert out.shape[:-1] == prefix and out.shape[-1] % 8 == 0
    p = state["attention_params"]
    assert widths == [p.head_dim_qk, p.head_dim_qk, p.head_dim_v]
    return (*map(str, widths), str(out.shape[-1] // 8), widths != [qk, qk, v], pair)


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup()
    lines = ["import DPAPaddedSpec", "", "namespace Pad"]
    for fn, typ, out, keys in [
        (
            decision,
            "Support",
            "Bool",
            "equal fp8 active packed flash fused largerFlash largerFused",
        ),
        (history, "Cache", "Bool", "invalidate packed training backend"),
        (dispatch, "Public", "Route", "equal left pad maximum thd replay"),
    ]:
        ts, n = explore(keys.split(), lambda flags: fn(env, flags))
        print(fn.__name__, n)
        val = ", ".join(render(t, lambda x: str(x).lower()) for t in ts)
        lines.append(
            f"def {fn.__name__} (c : {typ}) : {out} := " + (f"⟨{val}⟩" if len(ts) > 1 else val)
        )
    Path("ExtractedDPAPadded.lean").write_text("\n".join(lines) + "\nend Pad\n")


if __name__ == "__main__":
    emit()
