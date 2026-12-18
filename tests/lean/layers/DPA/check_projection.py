# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the packed edge emitted by the cross-attention MHA forward."""

import json
import subprocess
import sys
from pathlib import Path

from check_joint import DIMS, initialize
from correctness import run


def trace(env, edge, mode):
    heads, width, ctor = edge["ctor"]
    query, key, value, options = edge["call"]
    visits = []

    def native(**kw):
        assert kw["qkv_layout"] == "bshd_bsh2d"
        assert kw["num_attn_heads"] == 8 and kw["num_gqa_groups"] == 4
        assert kw["head_dim_qk"] == kw["head_dim_v"] == 64
        assert kw["requires_backward"] and kw["attn_mask_type"] == "no_mask"
        visits.append("native")
        return 1, "query"

    env["probe"]["_get_fused_attn_backend"] = native

    def tensor(spec, t, term, dtype):
        assert spec["term"] == term and spec["dtype"] == dtype
        assert tuple(spec["shape"]) == t.shape and tuple(spec["stride"]) == t.stride()
        return t

    def build(layer, qkv, kw):
        owner = env["DotProductAttention"](heads, width, **ctor)
        assert owner.attention_type == "cross" and owner.tp_size == 1
        assert owner.softmax_scale == 0.125 and owner.softmax_type == "vanilla"
        assert owner.attention_dropout == 0
        q, k, v = qkv
        assert key is value is k is v is None
        tensor(query, q, "query", "fp16")
        args = options.copy()
        args["window_size"] = tuple(options["window_size"])
        for name, term, dtype in (
            ("kv_layer", "kv", "fp16"),
            ("cu_seqlens_q", "sq", "int32"),
            ("cu_seqlens_kv", "sk", "int32"),
        ):
            args[name] = tensor(options[name], kw[name], term, dtype)
        kw.clear()
        kw.update(args)
        call = dict(self=owner, query_layer=q, key_layer=k, value_layer=v, **kw)
        assert env["_needs_eager_dpa"](call) is None
        child = owner.fused_attention
        forward = child.forward

        def fused(*xs, **options):
            assert env["_needs_eager_fused_attention"](dict(self=child, **options)) is None
            assert options["packed_kv"] is args["kv_layer"]
            assert options["qkv_layout"] == "bshd_bsh2d"
            visits.append("fused")
            return forward(*xs, **options)

        child.forward = fused
        visits.append("built")
        return owner

    params = dict(ragged=True, bias=False, offset=False, dropout=False, maximum=False)
    row = run(env, "bshd", "kvHead", params, mode, dims=DIMS, build=build)
    assert visits == ["built", "native", "fused"]
    assert env["_attention_backends"]["use_fused_attention"]
    return row


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    mha = Path(__file__).resolve().parents[1] / "MHA" / "check_attention.py"
    edge = json.loads(subprocess.check_output([sys.executable, str(mha), "--edge"]))
    env = initialize()
    lines = ["import DPAJoint", "", "namespace DPAProof.Projection"]
    for mode, name in (("real", "observed"), ("fake", "shadow"), ("compiled", "compiled")):
        row = trace(env, edge, mode)
        assert len(row) == 43
        lines.append(
            f"def {name} : List (Option Meta) :=\n  let d := Joint.dimensions\n  ["
            + ",\n   ".join(row)
            + "]"
        )
    for mode, name in (("values", "run"), ("eager", "eager")):
        args, saved, out, dy, value, *grad = trace(env, edge, mode)
        assert len(grad) == 5
        lines.append(
            f"def {name} {{T : Type}} [Zero T] (o : Native T) (x : Args T) (g : T) : Result T :=\n"
            f"  let y := o.run {args}\n  let z := o.pull {saved} {out} {dy}\n"
            f"  ⟨{value}, ⟨"
            + ", ".join(grad)
            + "⟩⟩"
        )
    Path("ExtractedDPAProjection.lean").write_text("\n".join(lines) + "\nend DPAProof.Projection\n")


if __name__ == "__main__":
    emit()
