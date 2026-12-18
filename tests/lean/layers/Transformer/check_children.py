# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute TransformerLayer construction and its public LayerNormMLP child."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, discard
from layers.Transformer import extract as tr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "NormMLP"))
api = import_module("check_admission")


def setup():
    env = tr.setup()
    env["torch"].bool = "bool"
    env.update(
        os=NS(getenv=lambda key, default: "0"),
        get_distributed_world_size=lambda p: p,
        RMSNorm=env["LayerNorm"],
        warnings=NS(warn=discard),
    )
    norm = api.setup()
    norm["get_ub_is_fp8"] = lambda *a: False
    norm["torch"].is_grad_enabled = lambda: True
    events = {}

    def attention(*args, **kw):
        name = kw["attention_type"]
        events[name] = kw

        def run(x, **options):
            events[name + "_forward"] = options
            outputs = [tr.Value(name)]
            if kw["return_bias"]:
                outputs.append(tr.Value(name + ".bias") if kw["bias"] else None)
            if kw["input_layernorm"] and kw["return_layernorm_output"]:
                outputs.append(tr.Value(name + ".norm"))
            return tuple(outputs) if len(outputs) > 1 else outputs[0]

        return run

    def feed(*args, **kw):
        events["feed"] = kw
        m = norm["LayerNormMLP"](*args, **kw)

        def run(x, is_first_microbatch):
            inp = api.layer.Value((16, 64), x.term)
            comp, a, output, y, aux = api.public(norm, m, inp, is_first_microbatch)
            assert not comp and a.inp is inp
            events["args"] = a
            out, *rest = output if isinstance(output, tuple) else (output,)
            if out is not y:
                assert out.term == "(result + fc2_bias)"
            events["added"] = out is not y
            outputs = [tr.Value("mlp")]
            if m.return_bias:
                assert rest.pop(0) is (m.fc2_bias if kw["bias"] else None)
                outputs.append(tr.Value("mlp.bias") if kw["bias"] else None)
            if m.return_layernorm_output:
                assert rest.pop(0) is aux
                outputs.append(tr.Value("mlp.norm"))
            assert not rest
            return tuple(outputs) if len(outputs) > 1 else outputs[0]

        return run

    env.update(MultiheadAttention=attention, LayerNormMLP=feed)

    def construct(**kw):
        events.clear()
        layer = env["TransformerLayer"](64, 128, 4, params_dtype=B, **kw)
        layer._bias_dropout_add = lambda *args: tr.Value("merge")
        return layer

    return construct, events


def admission(make, c):
    try:
        make(
            layer_type="bad" if c.invalid else ("decoder" if c.decoder else "encoder"),
            parallel_attention_mlp=c.parallel,
            apply_residual_connection_post_layernorm=c.post,
            output_layernorm=c.finalNorm,
            fuse_qkv_params=c.fused,
            fuse_wgrad_accumulation=c.accum,
        )
    except ValueError as exc:
        if not str(exc).startswith(("parallel_attention", "layer_type", "Gradient accumulation")):
            raise
        return (False,)
    return (True,)


def masks(make, c):
    layer = make(
        layer_type="decoder" if c.decoder else "encoder",
        tp_group=2 if c.tp else 1,
        sequence_parallel=c.sp,
        seq_length=8 if c.short else 16,
        set_parallel_mode=True,
    )
    mask = lambda bad: [NS(dtype="bool"), NS(dtype="fp32" if bad else "bool")]
    try:
        layer.forward(
            tr.Value("x"),
            attention_mask=mask(c.badSelf),
            enc_dec_attn_mask=mask(c.badCross),
            self_attn_mask_type="bad" if c.invalidSelf else ("padding" if c.padSelf else "causal"),
            enc_dec_attn_mask_type=(
                "bad" if c.invalidCross else ("padding" if c.padCross else "no_mask")
            ),
            encoder_output=tr.Value("e"),
        )
    except (ValueError, TypeError, AssertionError) as exc:
        if not str(exc).startswith(
            (
                "Invalid attn_mask_type",
                "Sequence dimension",
                "Attention mask",
                "Encoder-decoder attention mask",
            )
        ):
            raise
        return (False,)
    return (True,)


def routing(make, events, c):
    layer = make(
        layer_type="decoder" if c.decoder else "encoder",
        parallel_attention_mlp=c.parallel,
        apply_residual_connection_post_layernorm=c.post,
        output_layernorm=c.finalNorm,
        bias=c.bias,
        normalization="RMSNorm" if c.rms else "LayerNorm",
        activation="swiglu" if c.gated else "relu",
        zero_centered_gamma=c.centered,
        fuse_qkv_params=c.fused,
        qkv_weight_interleaved=c.interleave,
    )
    layer.forward(
        tr.Value("x"),
        encoder_output=tr.Value("e"),
        is_first_microbatch=c.first,
        checkpoint_core_attention=c.checkpoint,
    )
    for name in ("self", "cross"):
        if name not in events:
            continue
        kw, options = events[name], events[name + "_forward"]
        assert options["is_first_microbatch"] == c.first
        assert options["checkpoint_core_attention"] == c.checkpoint
        assert kw["bias"] == events["feed"]["bias"]
        assert kw["normalization"] == events["feed"]["normalization"]
        assert kw["zero_centered_gamma"] == events["feed"]["zero_centered_gamma"]
        assert kw["return_bias"] == events["feed"]["return_bias"]
        assert kw["return_layernorm_output"] == events["feed"]["return_layernorm_output"]
        if name == "cross":
            assert kw["input_layernorm"] and options["encoder_output"].term == "e"
    a = events["args"]
    assert not events["added"]
    return (
        events["self"]["input_layernorm"],
        "cross" in events,
        events["self"]["qkv_weight_interleaved"],
        events["feed"]["return_bias"],
        a.return_layernorm_output,
        a.fc1_bias is not None,
        a.fc2_bias is not None,
        a.ln_bias is None,
        a.activation == "swiglu",
        a.zero_centered_gamma,
        a.is_first_microbatch,
    )


def overlap(make, events, c):
    layer = make(
        tp_group=2 if c.tp else 1,
        sequence_parallel=c.sp,
        set_parallel_mode=True,
        ub_tp_comm_overlap=c.enable,
        ub_overlap_ag=c.ag,
        ub_overlap_rs=c.rs,
        ub_overlap_rs_dgrad=c.rsD,
        ub_bulk_wgrad=c.bulkW,
        ub_bulk_dgrad=c.bulkD,
    )
    layer.forward(tr.Value("x"))
    a = events["args"]
    for key in (
        "sequence_parallel",
        "set_parallel_mode",
        "tp_size",
        "ub_overlap_ag",
        "ub_overlap_rs",
        "ub_overlap_rs_dgrad",
        "ub_bulk_dgrad",
        "ub_bulk_wgrad",
    ):
        assert events["self"][key] == events["feed"][key]
    assert a.set_parallel_mode and a.tp_size == layer.tp_size
    return (
        a.sequence_parallel,
        a.ub_overlap_ag,
        a.ub_overlap_rs,
        a.ub_overlap_rs_dgrad,
        a.ub_bulk_dgrad,
        a.ub_bulk_wgrad,
    )


def main():
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    make, events = setup()
    lean = "namespace TETransformer.Public\n"
    keys = "invalid decoder post finalNorm parallel fused accum".split()
    admitted = api.table(keys, lambda c: admission(make, c))
    lean += api.emit("Build", keys, admitted, "accepted")
    keys = "decoder tp sp short invalidSelf invalidCross padSelf padCross badSelf badCross".split()
    calls = api.table(keys, lambda c: masks(make, c))
    lean += api.emit("Call", keys, calls, "allowed")
    keys = (
        "decoder post finalNorm parallel bias rms gated centered first checkpoint fused interleave"
        .split()
    )

    def policy(c):
        if c.parallel:
            c.decoder = c.post = c.finalNorm = False
        return routing(make, events, c)

    modes = api.table(keys, policy)
    lean += api.emit(
        "Wire", keys, modes, "pre cross interleaved separate aux fc1 fc2 rms gated centered first"
    )
    keys = "tp sp enable ag rs rsD bulkD bulkW".split()
    comm = api.table(keys, lambda c: overlap(make, events, c))
    lean += api.emit("Comm", keys, comm, "seq ag rs rsD bulkD bulkW")
    print(
        f"TransformerLayer: {len(admitted)} builds, {len(calls)} calls, {len(modes)} policies,"
        f" {len(comm)} overlap profiles"
    )
    Path("ExtractedTransformerChildren.lean").write_text(lean + "\nend TETransformer.Public\n")


if __name__ == "__main__":
    main()
