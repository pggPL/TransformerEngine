# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Connect each fused MHA input projection to the LayerNormLinear FSDP2 trace."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, F
from layers.MHA import extract as mha
from symbolic import explore, render

keys = ("cross", "rms", "extra", "w32", "biasOut")


def trace(flags, fp8, first):
    c = NS(**flags)
    calls = []
    terms = []
    seen = []

    def make(width, out, *, normalized=False, **kw):
        assert kw["bias"] and kw["parallel_mode"] is None and not kw["fuse_wgrad_accumulation"]
        if normalized:
            assert kw["parameters_split"] is None and not kw["return_bias"]
            calls.append(
                (
                    kw["normalization"] == "RMSNorm",
                    kw["return_layernorm_output"],
                    kw["params_dtype"] == F,
                    width,
                    out,
                )
            )

        def call(src, **opts):
            batch = opts.pop("is_first_microbatch")
            assert not any(opts.values())
            if normalized:
                seen.append(batch)
            else:
                assert batch is first
            if src == "attention":
                assert not normalized and width == 128 and out == 256
                return ("tail.y", "tail.bias") if kw["return_bias"] else "tail.y"
            assert src == ("hidden" if normalized else "encoder")
            label = "(head.outputs.headD none)" if normalized else "k.kv"
            view = mha.View((32,), (out,), [(label, i) for i in range(out)])
            if normalized and kw["return_layernorm_output"]:
                return view, "(head.outputs[1]?.join)"
            return view

        call.name = "input" if normalized else "linear"
        return call

    def core(q, k, v, **opts):
        q, k, v, _ = mha.env["_unpack_packed_qkv"](
            opts["qkv_layer"],
            opts["kv_layer"],
            q,
            k,
            v,
            opts["qkv_format"],
            opts["qkv_interleave_dim"],
            None,
        )
        assert q.shape == (32, 8, 16) and k.shape == v.shape == (32, 4, 16)
        query, key, value = [x.lanes[0][0] for x in (q, k, v)]
        assert key == value
        terms.append((query, "none" if key == query else f"(some {key})"))
        return "attention"

    core.name = "core"
    mha.env.update(
        FP8GlobalStateManager=NS(is_fp8_enabled=lambda: fp8),
        is_cpu_offload_enabled=lambda: False,
        Linear=make,
        LayerNormLinear=lambda *args, **kw: make(*args, normalized=True, **kw),
        DotProductAttention=lambda *args, **kw: core,
    )
    module = mha.env["MultiheadAttention"](
        256,
        8,
        kv_channels=16,
        num_gqa_groups=4,
        params_dtype=F if c.w32 else B,
        input_layernorm=True,
        normalization="RMSNorm" if c.rms else "LayerNorm",
        attention_type="cross" if c.cross else "self",
        fuse_qkv_params=True,
        qkv_format="thd",
        return_layernorm_output=c.extra,
        return_bias=c.biasOut,
    )
    result = module.forward("hidden", encoder_output="encoder", is_first_microbatch=first)
    (known,) = seen
    assert known is first
    ((rms, extra, w32, width, projected),) = calls
    ((q, kv),) = terms
    values = result if isinstance(result, tuple) else (result,)
    return (
        *(str(bool(v)).lower() for v in (rms, extra, w32)),
        f"⟨32, {width}, {projected}⟩",
        q,
        kv,
        "[" + ", ".join(values) + "]",
    )


def run(bits):
    results = {trace(bits, fp8, first) for fp8 in (False, True) for first in (None, True, False)}
    (result,) = results
    return result


terms, _ = explore(keys, run)
rms, extra, w32, dims, q, kv, outputs = map(render, terms)
Path("ExtractedNormLinearAttention.lean").write_text(
    """import NormLinearSharding
namespace MHA.Sharding
open NormLinearFSDP NormLinearChecked NormMeta

structure Mode where
"""
    + "".join(f"  {field} : Bool\n" for field in keys)
    + """
structure Remaining where
  y : Slot
  bias : Slot
  saved : List Slot
  gradients : List Slot

structure Children where
  kv : Slot
  finish : Slot → Option Slot → Remaining

structure Trace where
  outputs : List Slot
  saved : List Slot
  gradients : Option (List Slot)

def combine (c : Mode) (k : Children) (head : Observation) : Trace :=
"""
    + f"""
  let tail := k.finish {q} {kv}
  ⟨{outputs}, head.outputs.drop 2 ++ tail.saved,
    head.gradients.map (· ++ tail.gradients)⟩

def observed (c : Mode) (req : Request) (k : Children)
    (layer : Request → Dims → Observation) : Trace :=
  combine c k (layer {{req with rms := {rms}, returnNorm := {extra}, w32 := {w32}}} {dims})

end MHA.Sharding
"""
)
