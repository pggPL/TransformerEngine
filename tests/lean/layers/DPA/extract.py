# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the Python attention wrapper and the final preference among eligible backends."""

import ast
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Unsupported, discard, load
from symbolic import explore, render
from thd import padded

BASE = "attention/dot_product_attention/"
BACKENDS = ("flash", "fused", "unfused")


def preference():
    path = ROOT / BASE / "utils.py"
    func = next(
        f
        for f in ast.parse(path.read_text()).body
        if getattr(f, "name", "") == "get_attention_backend"
    )
    start = next(
        i
        for i, stmt in enumerate(func.body)
        if isinstance(stmt, ast.Assign)
        and ast.unparse(stmt.targets[0]) == "use_flash_attention"
        and "use_flash_attention_4" in ast.unparse(stmt.value)
    )
    func.body = func.body[start:]
    func.args = (
        ast.parse(
            "def choose(use_fused_attention, use_unfused_attention, fused_attention_backend=1,"
            " flash_attention_backend=None): pass"
        )
        .body[0]
        .args
    )
    func.decorator_list = []
    func.returns = None
    env = dict(
        logger=NS(debug=discard), FlashAttentionUtils=NS(version=2, fa3_version=3, fa4_version=4)
    )
    exec(compile(ast.Module([func], []), str(path), "exec"), env)

    def evaluate(flags):
        c = NS(**flags)
        env.update(
            use_flash_attention_2=bool(c.fa2),
            use_flash_attention_3=bool(c.fa3),
            use_flash_attention_4=bool(c.fa4),
            is_training=c.training,
            attention_dropout=0.1 if c.dropout else 0.0,
            qkv_format="thd" if c.thd else "sbhd" if c.seqFirst else "bshd",
            device_compute_capability=(
                (10, 0) if c.sm100 else (10, 3) if c.sm103 else (9, 0) if c.hopper else (8, 9)
            ),
        )
        flash, _, fused, _, unfused, _ = env["get_attention_backend"](
            bool(c.fused), bool(c.unfused)
        )
        enabled = [f"some .{name}" for name, flag in zip(BACKENDS, (flash, fused, unfused)) if flag]
        assert len(enabled) <= 1
        return (enabled[0] if enabled else "none",)

    keys = "fa2 fa3 fa4 fused unfused sm100 sm103 hopper training dropout thd seqFirst".split()
    (term,), count = explore(keys, evaluate)
    print("DPA backend preferences", count, "paths")
    text = render(term)
    for key in ("thd", "seqFirst", "training", "dropout"):
        text = text.replace(f"c.{key}", f"cfg.{key}")
    return text


@dataclass(frozen=True)
class Length:
    term: str

    def __mul__(self, size):
        return Length(f"({self.term} * {size})")


@dataclass(frozen=True)
class Offsets:
    term: str
    shape = (4,)
    dtype = "int32"

    def __len__(self):
        return self.shape[0]


def setup():
    env = dict(
        torch=NS(
            compiler=NS(is_compiling=lambda: False), is_grad_enabled=lambda: True, int32="int32"
        ),
        get_distributed_world_size=lambda group: group,
        math=math,
        no_torch_dynamo=lambda **kw: lambda fn: fn,
        _needs_eager_dpa=None,
        te_device_type=lambda: "cuda",
        Float8TensorStorage=Unsupported,
        MXFP8TensorStorage=Unsupported,
        FlashAttentionUtils=NS(quack_version=None, cutlass_dsl_version=None),
        _alibi_cache={},
        is_graph_capturing=lambda: False,
        is_in_onnx_export_mode=lambda: False,
        guard_scalar=lambda x: x,
        os=NS(getenv=lambda _, default: default),
        warnings=NS(warn=discard),
        dist_group_type=int,
    )
    constants = ast.parse((ROOT / "constants.py").read_text())
    env["AttnMaskTypes"] = next(
        ast.literal_eval(stmt.value)
        for stmt in constants.body
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "AttnMaskTypes"
    )
    env["dpa_utils"] = NS(
        **load(env, BASE + "utils.py", ["check_set_window_size"]),
        AttentionParams=NS,
        should_pad_qkv_head_dim=lambda *args, **kw: False,
        get_qkv_layout=lambda q, k, v, qkv_format, inference_params: (
            "_".join([qkv_format] * 3),
            q,
            k,
            v,
            qkv_format,
            qkv_format,
        ),
        get_cu_seqlens=lambda m: f".{m}",
        get_full_cu_seqlens=lambda batch, n, _: f"(.full {batch} {n.term})",
    )
    file = BASE + "dot_product_attention.py"
    load(env, file, ["_unpack_packed_qkv"])
    methods = load(env, file, ["forward", "_checkpointed_attention_forward"], "DotProductAttention")
    layer = type("Layer", (), methods)()
    vars(layer).update(
        logger=NS(info=discard),
        prepare_forward_ctx=lambda x, **kw: nullcontext(x),
        softmax_type="vanilla",
        softmax_offset=None,
        softmax_scale=0.125,
        softcap=0.0,
        fp8=False,
        fp8_meta={},
        quantizers={},
        deterministic=False,
        return_max_logit=False,
        num_gqa_groups_per_partition=4,
        hidden_size_per_attention_head_k=64,
        hidden_size_per_attention_head_v=64,
        rng_states_tracker=None,
        get_rng_state_tracker=None,
        tp_group=None,
        cp_comm_type="p2p",
        cp_global_ranks=(0, 1),
        cp_stream="stream",
        load_balancing_strategy="dual",
        window_size=(-1, -1),
        bottom_right_diagonal=None,
    )
    return env, layer


def trace(env, layer, selected, flags):
    c = NS(**flags)
    fmt = "thd" if c.thd else "sbhd" if c.seqFirst else "bshd"
    layer.cp_group = 2 if c.cp else None
    layer.attention_type = "cross" if c.cross else "self"
    layer.training = bool(c.training)
    layer.attention_dropout = 0.1 if c.dropout else 0.0
    qlen = Length("a.qLen")
    klen = Length("a.kvLen") if c.cross else qlen
    qtokens = Length("qTokens")
    ktokens = Length("kvTokens") if c.cross else qtokens

    def tensor(name, n, heads):
        tokens = qtokens if name == "q" else ktokens
        axes = {"thd": (tokens,), "sbhd": (n, "a.batch"), "bshd": ("a.batch", n)}
        return NS(
            shape=(*axes[fmt], heads, 64),
            term=f"a.{name}",
            requires_grad=True,
            dtype="bf16",
            device=NS(type="cuda"),
        )

    padding = c.thd or c.padding
    if c.causal:
        if c.bottom:
            mask = "padding_causal_bottom_right" if padding else "causal_bottom_right"
        elif padding:
            mask = "causal,padding" if c.cross else "padding,causal"
        else:
            mask = "causal"
    else:
        mask = "padding" if padding else "arbitrary" if c.arbitrary else "no_mask"
    masks = {
        "absent": None,
        "arbitrary": "arbitrary",
        "shared": "shared",
        "separate": ("query", "memory"),
    }
    data = None
    if padding and not c.thd:
        data = masks["separate"] if c.cross else masks["shared"]
    elif mask == "arbitrary":
        data = masks["arbitrary"]
    packed = {}
    if c.thd:
        packed = dict(
            max_seqlen_q=qlen,
            max_seqlen_kv=klen,
            cu_seqlens_q=Offsets(".packedQ"),
            cu_seqlens_kv=Offsets(".packedKV"),
        )
    env["_attention_backends"] = dict(backend_selection_requires_update=True, attention_params=None)
    env["dpa_utils"].get_attention_backend = lambda params: (
        selected == "flash",
        NS(major=3),
        selected == "fused",
        1,
        selected == "unfused",
        None,
    )
    replay = False
    calls = []

    def checkpoint(fn, *args, distribute_saved_activations, get_rng_state_tracker, tp_group, **kw):
        nonlocal replay
        assert not distribute_saved_activations
        replay = True
        return fn(*args, **kw)

    def capture(name, q, k, v, **kw):
        params = env["_attention_backends"]["attention_params"]
        assert params.num_tokens_q == (qtokens if c.thd else 0)
        assert params.num_tokens_kv == (ktokens if c.thd else 0)
        assert (
            params.is_training == layer.training
            and params.attention_dropout == layer.attention_dropout
        )
        assert params.checkpoint_core_attention == bool(c.checkpoint)
        for key in ("qkv_layout", "max_seqlen_q", "max_seqlen_kv", "attn_mask_type", "window_size"):
            assert kw[key] == getattr(params, key)
        assert not kw["fp8"] and not kw["fp8_output"]
        if name != "unfused":
            assert kw["cp_group"] == layer.cp_group and kw["cp_comm_type"] == "p2p"
            assert (
                kw["cp_stream"] == layer.cp_stream
                and kw["cp_global_ranks"] == layer.cp_global_ranks
            )
            assert params.cp_size == (kw["cp_group"] or 1)
        diag = kw.get("bottom_right_diagonal")
        if diag is not None:
            assert diag == params.bottom_right_diagonal
        (tensor_mask,) = [k for k, value in masks.items() if value == kw["attention_mask"]]
        cu_q, cu_kv = kw["cu_seqlens_q"], kw["cu_seqlens_kv"]
        calls.append(
            (
                "." + name,
                str(replay).lower(),
                q.term,
                k.term,
                v.term,
                f'"{kw["qkv_layout"]}"',
                "." + kw["attn_mask_type"],
                "." + tensor_mask,
                "none" if diag is None else f"(some {str(diag).lower()})",
                str(kw["window_size"]),
                kw["max_seqlen_q"].term,
                kw["max_seqlen_kv"].term,
                getattr(cu_q, "term", cu_q),
                getattr(cu_kv, "term", cu_kv),
                str(kw.get("cp_group") or 1),
            )
        )
        return calls[-1]

    env["checkpoint"] = checkpoint
    layer.flash_attention = lambda *a, **kw: capture("flash", *a, **kw)
    layer.fused_attention = lambda *a, **kw: capture("fused", *a, **kw)
    layer.unfused_attention = lambda cache, *a, **kw: capture("unfused", *a, **kw)
    out = layer.forward(
        tensor("q", qlen, 8),
        tensor("k", klen, 4),
        tensor("v", klen, 4),
        attention_mask=data,
        attn_mask_type=mask,
        qkv_format=fmt,
        bottom_right_diagonal=False if c.forceLeft else None,
        window_size=(19, 3) if c.windowed else None,
        checkpoint_core_attention=bool(c.checkpoint),
        **packed,
    )
    assert len(calls) == 1 and out is calls[0]
    return out


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env, layer = setup()
    keys = (
        "thd seqFirst cross padding causal bottom arbitrary forceLeft windowed cp checkpoint"
        " training dropout".split()
    )
    lines = [
        "import DPASpec",
        "",
        "namespace DPA",
        "",
        "def selected (c : Support) (cfg : Config) : Option Backend :=",
        "  " + preference(),
        "",
        "def extracted {α : Type} (c : Config) (a : Inputs α) : Backend → Call α",
    ]
    for backend in BACKENDS:
        terms, count = explore(keys, lambda flags: trace(env, layer, backend, flags))
        print("DPA", backend, count, "paths")
        name, replay, *args = map(render, terms)
        lines.append(f"| .{backend} => ⟨{name}, {replay}, ⟨" + ",\n    ".join(args) + "⟩⟩")
    try:
        trace(env, layer, None, dict.fromkeys(keys, False))
    except ValueError as exc:
        assert "No dot product attention backend" in str(exc)
    else:
        raise AssertionError("Expected an unavailable-backend error")
    lines.extend(["", padded()])
    Path("ExtractedDPA.lean").write_text("\n".join(lines) + "\n\nend DPA\n")


if __name__ == "__main__":
    emit()
