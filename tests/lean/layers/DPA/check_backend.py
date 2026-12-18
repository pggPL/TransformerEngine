# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute the full attention availability filters and fused probes."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, discard, load
from check_admission import setup_public
from correctness import environment
from extract import BASE
from symbolic import explore, render


class Symbols:
    def __getitem__(self, key):
        return key


def setup_filters():
    env = environment()
    setup_public(env)
    env.update(
        no_op_logger=NS(debug=discard, warning=discard),
        te=NS(__version__="test"),
        os=NS(environ={}, getenv=lambda k, d: d),
        _NVTE_FLASH_ATTN=True,
        FlashAttentionUtils=NS(
            version=2,
            fa3_version=3,
            fa4_version=4,
            is_installed=True,
            v3_is_installed=True,
            v4_is_installed=True,
            fa3_supports_softcap=True,
            v4_validate_head_dims=None,
            v2_3_plus=True,
            v2_4_plus=True,
            v2_4_1_plus=True,
            v2_5_plus=True,
            v2_6_0_plus=True,
            v4_0_0_beta31=True,
            v4_0_0_beta33=True,
        ),
        Float8Tensor=Unsupported,
        MXFP8Tensor=Unsupported,
        QKVFormat=Symbols(),
        QKVLayout=Symbols(),
        AttnMaskType=Symbols(),
        AttnBiasType=Symbols(),
        SoftmaxType=Symbols(),
        TE_DType=Symbols(),
        FusedAttnBackend=NS(F16=NS(value=1), FP8=NS(value=2), No_Backend=NS(value=0)),
        get_fp8_te_dtype=lambda recipe, fprop_tensor: ".e4" if fprop_tensor else ".e5",
    )
    torch = env["torch"]
    torch.version = NS(cuda="13")
    torch.float8_e4m3fn, torch.float8_e5m2 = ".e4", ".e5"
    env["tex"].NVTEScalingMode = NS(
        NVTE_DELAYED_TENSOR_SCALING=".scalar", NVTE_MXFP8_1D_SCALING=".block"
    )
    env["mxfp8_support_error"] = load(env, "../common/cudnn/mxfp8_utils.py", ["support_error"])[
        "support_error"
    ]
    load(env, BASE + "utils.py", ["get_fused_attn_spec", "FusedAttnSpec", "get_attention_backend"])
    return env


def run(env, dev, native, *, thd=False, bad_version=False, recipe=None, **kw):
    env["get_device_compute_capability"] = lambda _: dev
    env["get_cudnn_version"] = lambda: (9, 23, 1) if bad_version else (9, 24, 0)
    layout = "thd_thd_thd" if thd else "bshd_bshd_bshd"

    def query(**a):
        assert a["qkv_layout"] in (layout, "bhsd_bhsd_bhsd")
        assert a["head_dim_qk"] == a["head_dim_v"] == 64
        assert a["requires_backward"] == kw.get("requires_backward", True)
        return ((1 if recipe is None else 2) if native else 0, "probe")

    env["_get_fused_attn_backend"] = query
    p = env["AttentionParams"](
        qkv_layout=layout,
        batch_size=2,
        num_heads=8,
        num_gqa_groups=4,
        attn_mask_type="padding" if thd else "no_mask",
        num_tokens_q=256 if thd else 0,
        num_tokens_kv=256 if thd else 0,
        fp8=recipe is not None,
        fp8_meta={"recipe": recipe},
        **kw,
    )
    f, version, b, _, u, candidates = env["get_attention_backend"](p)
    assert sum(map(bool, (f, b, u))) <= 1
    assert (not f or candidates[0]) and (not b or candidates[1]) and (not u or candidates[2])
    return (*map(bool, candidates), str(version or 0), bool(f), bool(b), bool(u))


def features(env, flags):
    c = NS(**flags)
    return run(
        env,
        (9, 0) if c.hopper else (10, 0),
        bool(c.native),
        thd=True,
        pad_between_seqs=bool(c.holes),
        attention_dropout=0.1 if c.dropout else 0,
        return_max_logit=bool(c.maximum),
        softmax_type="learnable" if c.sink else "vanilla",
        softcap=4 if c.cap else 0,
        num_splits=2 if c.split else 1,
        core_attention_bias_requires_grad=False,
    )


def precision(env, flags):
    c = NS(**flags)
    n = 8192 if c.large else 8191
    return (
        run(
            env,
            (9, 0) if c.hopper else (8, 9),
            True,
            thd=bool(c.thd),
            max_seqlen_q=n,
            max_seqlen_kv=n,
            deterministic=bool(c.deterministic),
            requires_backward=bool(c.backward),
            core_attention_bias_requires_grad=False,
            softmax_type="learnable" if c.sink else "vanilla",
        )[1],
    )


def recipe(name, mha=False):
    return NS(
        mxfp8=lambda: name == "mx",
        float8_current_scaling=lambda: name == "current",
        delayed=lambda: name == "delayed",
        float8_block_scaling=lambda: name == "block",
        nvfp4=lambda: name == "nv4",
        fp8_mha=mha,
        fp8_dpa=True,
    )


def quantized(env, name, flags):
    c = NS(**flags)
    result = run(
        env,
        (12, 0) if c.sm12 else (10, 0) if c.blackwell else (9, 0),
        bool(c.native),
        recipe=recipe(name, bool(c.mha)),
        bad_version=bool(c.defect),
        thd=bool(c.thd),
        return_max_logit=bool(c.maximum),
        core_attention_bias_requires_grad=False,
        softmax_type="learnable" if c.sink else "vanilla",
    )
    assert not any(result[::2]) and result[1] == result[5]
    return (result[1],)


def specification(env, name, flags):
    c = NS(**flags)
    layout = "thd_thd_thd" if c.thd else "bshd_bshd_bshd"
    nominal = env["torch"].bfloat16
    s = env["get_fused_attn_spec"](
        recipe(name),
        ".e4" if c.prequantized else nominal,
        layout,
        cs_o_in_f16=bool(c.plainOut),
        nominal_dtype=nominal,
    )
    assert s.o_format == s.do_format == layout.split("_")[0] and s.dqkv_layout == layout
    assert s.qkv_layout in (layout, "bhsd_bhsd_bhsd")
    return (
        s.qkv,
        s.o,
        s.do,
        s.dqkv,
        s.scaling_mode,
        s.qkv_layout != layout,
        s.scale_inv_format == "bhsd",
    )


def term(t):
    return render(t, lambda x: str(x).lower())


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = setup_filters()
    lines = ["import DPABackendSpec", "", "namespace Filters"]
    ts, n = explore(
        "hopper native holes dropout maximum sink cap split".split(), lambda f: features(env, f)
    )
    print("backend features", n, "paths")
    lines.append("def observed (c : Features) : Decision := ⟨" + ",\n".join(map(term, ts)) + "⟩")
    (t,), n = explore(
        "large hopper thd deterministic backward sink".split(), lambda f: precision(env, f)
    )
    lines.append("def supports (c : Precision) : Bool := " + term(t))
    lines.append("def fp8 (c : Hardware) : Recipe → Bool")
    for name in ("delayed", "current", "mx", "block", "nv4"):
        (t,), n = explore(
            "sm12 blackwell native mha defect thd maximum sink".split(),
            lambda f: quantized(env, name, f),
        )
        lines.append(f"| .{name} => {term(t)}")
    lines.append("def formats (c : Formats) : Recipe → Option Probe")
    for name in ("delayed", "current", "mx"):
        ts, n = explore("thd prequantized plainOut".split(), lambda f: specification(env, name, f))
        lines.append(f"| .{name} => some ⟨" + ", ".join(map(term, ts)) + "⟩")
    lines.append("| .block | .nv4 => none")
    Path("ExtractedDPABackend.lean").write_text("\n".join(lines) + "\nend Filters\n")


if __name__ == "__main__":
    emit()
