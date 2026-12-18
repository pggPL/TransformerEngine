# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run one common public DPA domain through construction, dispatch and autograd."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import discard, load
from check_admission import Base
from check_backend import setup_filters
from check_padded import setup
from correctness import BACKENDS, DEVICE, Tensor, dense, run, value_definition
from symbolic import explore, render

DIMS = (128, 128, 8, 4, 256, 256, 64, 64)
KEYS = "bias offset maximum dropout tp".split()


class Module(Base):
    def __call__(self, *args, **kw):
        return self.forward(*args, **kw)


def initialize():
    env = setup()
    env["torch"].nn = NS(Module=Module)
    env["torch"].zeros = lambda n, **kw: Tensor((n,), ".fp32", DEVICE, "x.offset")
    load(env, BACKENDS, ["FusedAttention"])
    env["FP8GlobalStateManager"].quantization_state = NS(fp8_enabled=False, fp8_recipe=None)
    probe = setup_filters()
    probe["get_device_compute_capability"] = lambda _: (9, 0)
    probe["get_cudnn_version"] = lambda: (9, 23, 0)
    probe["os"].environ.update(NVTE_FLASH_ATTN="0", NVTE_UNFUSED_ATTN="0")
    probe["torch"].compiler = env["torch"].compiler
    probe["AttentionLogging"] = NS(_log_level=0)
    logger = NS(setLevel=discard, hasHandlers=lambda: True, debug=discard, warning=discard)
    probe["logging"] = NS(getLogger=lambda _: logger)
    env["dpa_utils"].get_attention_backend = probe["get_attention_backend"]
    env["probe"] = probe
    return env


def expected_rejection(cls, bad, error):
    tb = error.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    origin = tb.tb_frame.f_code
    if bad.groups:
        return (
            origin is cls.__init__.__code__
            and isinstance(error, AssertionError)
            and "divisible by the number of GQA groups" in str(error)
        )
    if origin is not cls.forward.__code__:
        return False
    if bad.dim:
        return isinstance(error, AssertionError) and str(error).startswith("Values have head_dim")
    return (
        bool(bad.miss)
        and isinstance(error, ValueError)
        and str(error).startswith("No dot product attention backend is available")
    )


def joint(env, flags, mode, invalid=None):
    c = NS(**flags)
    probe = env["probe"]
    bad = NS(**(invalid or dict(dim=False, groups=False, miss=False)))
    visits = []

    def native(**kw):
        assert kw["qkv_layout"] == "bshd_bshd_bshd"
        assert kw["num_attn_heads"] == 8 and kw["num_gqa_groups"] == 4
        assert kw["head_dim_qk"] == kw["head_dim_v"] == 64 and kw["requires_backward"]
        visits.append("native")
        return (0 if bad.miss else 1), "query"

    probe["_get_fused_attn_backend"] = native

    def build(layer, qkv, kw):
        n = 2 if c.tp else 1
        owner = env["DotProductAttention"](
            n * 8,
            64,
            num_gqa_groups=3 if bad.groups else n * 4,
            tp_size=n,
            qkv_format="bshd",
            attention_type="cross",
            attn_mask_type="no_mask",
            attention_dropout=layer.attention_dropout,
            return_max_logit=layer.return_max_logit,
            softmax_type=layer.softmax_type,
        )
        if bad.dim:
            qkv[2].shape = (*qkv[2].shape[:-1], 32)
            qkv[2].strides = dense(qkv[2].shape)
        call = dict(self=owner, query_layer=qkv[0], key_layer=qkv[1], value_layer=qkv[2], **kw)
        assert (env["_needs_eager_dpa"](call) is not None) == (mode == "checkpoint")
        assert owner.fused_attention.softmax_scale == 0.125
        assert (owner.registered == "softmax_offset") == bool(c.offset)
        visits.append("built")
        return owner

    params = {**flags, "ragged": True}
    try:
        row = run(env, "bshd", "plain", params, mode, dims=DIMS, build=build)
    except (ValueError, AssertionError) as error:
        if invalid is None or not expected_rejection(env["DotProductAttention"], bad, error):
            raise
        return (False,)
    assert visits == ["built", "native"]
    assert env["_attention_backends"]["use_fused_attention"]
    return (True,) if invalid is not None else row


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = initialize()
    lines = ["import DPAJointSpec", "", "namespace DPAProof.Joint"]
    decisions = set()
    for mode in ("values", "eager", "checkpoint"):
        (ok,), _ = explore(
            KEYS + ["dim", "groups", "miss"],
            lambda f: joint(
                env, {k: f[k] for k in KEYS}, mode, {k: v for k, v in f.items() if k not in KEYS}
            ),
        )
        decisions.add(ok)
    (ok,) = decisions
    lines.append("def accepted (c : Profile) : Bool := " + render(ok, lambda b: str(b).lower()))
    for mode in ("real", "compiled", "fake", "values", "eager", "checkpoint"):
        ts, n = explore(KEYS, lambda f: joint(env, f, mode))
        print("DPA joint", mode, n)
        if mode in ("values", "eager", "checkpoint"):
            lines.append(value_definition(mode, mode, ts, "Profile"))
        else:
            lines.append(
                f"\ndef {mode} (c : Profile) : List (Option Meta) :=\n  let d := dimensions\n  ["
                + ",\n   ".join(map(render, ts))
                + "]"
            )
    Path("ExtractedDPAJoint.lean").write_text("\n".join(lines) + "\nend DPAProof.Joint\n")


if __name__ == "__main__":
    emit()
