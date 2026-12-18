# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute FlashAttention and its custom autograd boundaries."""

import math
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, load
from extract import BASE, setup
from symbolic import explore, render


class Tensor:
    device = NS(type="cuda")
    dtype = "bf16"

    def __init__(self, shape, term):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.term = term

    def reshape(self, *shape):
        if -1 in shape:
            d = math.prod(self.shape) // -math.prod(shape)
            shape = tuple(d if v == -1 else v for v in shape)
        assert math.prod(shape) == math.prod(self.shape)
        return Tensor(shape, self.term)

    view = reshape

    def contiguous(self):
        return self

    def transpose(self, i, j):
        assert (i, j) == (0, 1)
        return Tensor((self.shape[1], self.shape[0], *self.shape[2:]), self.term)

    def masked_fill(self, mask, value):
        assert mask.shape == (self.shape[0], 1, 1) and value == 0
        return Tensor(self.shape, f"(o.clear {mask.term} {self.term})")


class Offsets:
    def __init__(self, role, padded=False):
        self.role = role
        self.padded = padded

    def clone(self):
        return Offsets(self.role, self.padded)

    def __getitem__(self, index):
        assert index in (slice(1, None), slice(None, -1))
        return Offsets(self.role, index.start == 1)

    def __sub__(self, other):
        assert self.role == other.role and self.padded and not other.padded
        return self.role


def pack(indices, t):
    return Tensor(t.shape, f"(o.pack {indices} {t.term})")


def unpack(indices, n, t):
    return Tensor((n, *t.shape[1:]), f"(o.unpack {indices} {t.term})")


def mask(n, cu, padded):
    assert cu.role == padded.role and not cu.padded and padded.padded
    return Tensor((n,), cu.role)


def environment():
    env, _ = setup()
    env.update(
        PkgVersion=str,
        Tuple=tuple,
        List=list,
        Float8Tensor=Unsupported,
        is_cpu_offload_enabled=lambda: False,
        get_device_compute_capability=lambda: (9, 0),
        CPLoadBalancingStrategy=NS(DUAL_CHUNK_SWAP=None),
        fa_utils=NS(
            v2_3_plus=True,
            v2_4_plus=True,
            v2_4_1_plus=True,
            v2_6_0_plus=True,
            fa3_supports_softcap=True,
        ),
        jit_fuser=lambda f: f,
        _pack_tensor=pack,
        _unpack_tensor=unpack,
    )
    env["torch"].autograd = NS(Function=object)
    env["torch"].float16, env["torch"].bfloat16 = "fp16", "bf16"
    utils = load(
        env,
        BASE + "utils.py",
        [
            "get_qkv_format",
            "PackTensors",
            "UnpackTensor",
            "_pack_2_tensors",
            "_pack_3_tensors",
            "_unpack_2_tensors",
            "_unpack_3_tensors",
        ],
    )
    vars(env["dpa_utils"]).update(
        utils, get_indices=lambda s, cu: cu.role, get_thd_padding_mask=mask
    )
    load(
        env,
        BASE + "backends.py",
        ["_mask_thd_padding", "_MaskTHDPaddingGrad", "_unalias_cu_seqlens"],
    )
    env["mask"] = env["_MaskTHDPaddingGrad"]
    load(env, BASE + "backends.py", ["forward"], "FlashAttention")
    return env


def context():
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    return ctx


def run(env, flags):
    c = NS(**flags)
    fmt = "thd" if c.thd else "bshd" if c.batch else "sbhd"
    version = 4 if c.v4 else 3 if c.v3 else 2
    holes = fmt == "thd" and version != 2 and bool(c.holes)
    padding = fmt == "thd" or bool(c.padding)
    causal = bool(c.causal)
    attn_mask = (
        ("padding_causal" if causal else "padding")
        if padding
        else ("causal" if causal else "no_mask")
    )
    training = bool(c.training)
    dropout = 0.1 if version == 2 and c.dropout else 0
    cap = 4.0 if version != 4 and dropout == 0 and c.cap else 0.0
    layer = NS(
        attention_type="cross" if c.cross else "self",
        attention_dropout=dropout,
        training=training,
        deterministic=True,
        attention_dropout_ctx=nullcontext,
        softmax_scale=0.125,
    )
    layout = "_".join([fmt] * 3)
    env["QKVLayouts"] = (layout,)
    env["torch"].compiler.is_compiling = lambda: bool(c.compiling)
    cq = Offsets(".q")
    ck = Offsets(".kv") if c.cross else cq
    pq = Offsets(".q", True)
    pk = Offsets(".kv", True) if c.cross else pq
    sk = 5 if c.cross else 3

    def shape(s):
        return {"thd": (2 * s, 4, 64), "sbhd": (s, 2, 4, 64), "bshd": (2, s, 4, 64)}[fmt]

    q = Tensor(shape(3), "x.q")
    k, v = Tensor(shape(sk), "x.k"), Tensor(shape(sk), "x.v")
    saves = []
    inputs = []
    outctx = []

    def pack_input(indices, *xs):
        ctx = context()
        saves.append((ctx, len(xs)))
        return env["PackTensors"].forward(ctx, indices, *xs)

    def unpack_output(idx, n, t):
        ctx = context()
        outctx.append(ctx)
        return env["UnpackTensor"].forward(ctx, idx, n, t)

    def clean(t, m):
        ctx = context()
        saves.append((ctx, 1))
        return env["mask"].forward(ctx, t, m)

    def kernel(api, varlen, a, b, d, *args, **kw):
        assert api == version and varlen == padding
        assert kw["causal"] == causal and kw["softmax_scale"] == 0.125
        assert kw["deterministic"] and kw["window_size"] == (-1, 0 if causal else -1)
        assert kw.get("softcap", 0) == cap
        if version == 2:
            *args, rate = args
            assert rate == (dropout if training else 0)
        if varlen:
            if version == 4:
                u, w = kw["cu_seqlens_q"], kw["cu_seqlens_k"]
                sq, s = kw["max_seqlen_q"], kw["max_seqlen_k"]
            else:
                u, w, sq, s = args
            assert (u.role, w.role, sq, s) == (cq.role, ck.role, 3, sk)
            assert u.padded == w.padded == holes
            assert not c.compiling or u is not w
            if holes:
                assert (kw["seqused_q"], kw["seqused_k"]) == (cq.role, ck.role)
        assert a.shape == ((6, 4, 64) if varlen else (2, 3, 4, 64))
        assert b.shape == d.shape == ((2 * sk, 4, 64) if varlen else (2, sk, 4, 64))
        inputs.extend((a, b, d))
        return Tensor(a.shape, "y")

    env["dpa_utils"].PackTensors = NS(apply=pack_input)
    env["dpa_utils"].UnpackTensor = NS(apply=unpack_output)
    env["_MaskTHDPaddingGrad"] = NS(apply=clean)
    for api in (2, 3, 4):
        for varlen in (False, True):
            name = (
                "flash_attn_"
                + ("varlen_" if varlen else "")
                + "func"
                + (f"_v{api}" if api > 2 else "")
            )
            env[name] = partial(kernel, api, varlen)
    y = env["forward"](
        layer,
        q,
        k,
        v,
        qkv_layout=layout,
        attn_mask_type=attn_mask,
        softcap=cap,
        cu_seqlens_q=cq,
        cu_seqlens_kv=ck,
        max_seqlen_q=3,
        max_seqlen_kv=sk,
        window_size=(-1, 0 if causal else -1),
        flash_attention_backend=NS(major=version),
        pad_between_seqs=holes,
        cu_seqlens_q_padded=pq if holes else None,
        cu_seqlens_kv_padded=pk if holes else None,
    )
    assert y.shape == (*q.shape[:-2], 256) and len(inputs) == 3
    g = Tensor(inputs[0].shape, "g")
    if outctx:
        (ctx,) = outctx
        a, b, g = env["UnpackTensor"].backward(ctx, g)
        assert a is b is None
    elif y.term != "y":
        assert y.term.endswith(" y)")
        g = Tensor(g.shape, y.term[:-3] + " g)")
    raw = [Tensor(t.shape, "d." + p) for t, p in zip(inputs, "qkv", strict=True)]
    dx = []
    for ctx, n in saves:
        direct = raw[len(dx) : len(dx) + n]
        if holes:
            grad, dm = env["mask"].backward(ctx, *direct)
            assert dm is None
            dx.append(grad)
        else:
            di, *grads = env["PackTensors"].backward(ctx, *direct)
            assert di is None
            dx.extend(grads)
    if not saves:
        dx = raw
    assert len(dx) == 3
    return tuple(t.term for t in (*inputs, y, g, *dx))


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = environment()
    keys = "thd batch v4 v3 holes padding causal cross training compiling dropout cap".split()
    terms, count = explore(keys, lambda f: run(env, f))
    q, k, v, y, g, dq, dk, dv = map(render, terms)
    print("Flash", count, "paths")
    Path("ExtractedDPAFlash.lean").write_text(
        f"""import DPAFlashSpec

namespace Flash

def extracted {{T : Type}} (o : Ops T) (c : Flags) (x : Triple T) (g : T) : T × Triple T :=
  let a := Triple.mk {q} {k} {v}
  let y := o.run a
  let d := o.pull a {g}
  ({y}, ⟨{dq}, {dk}, {dv}⟩)

end Flash
"""
    )


if __name__ == "__main__":
    emit()
