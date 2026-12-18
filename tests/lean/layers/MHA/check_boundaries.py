# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe recipe negotiation, cache lookups and replay controls on public MHA."""

import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from layers.MHA import extract as mha
from symbolic import explore, render

env = mha.env
RECIPES = ("enabled", "custom", "attention", "whole", "current", "mx", "rope", "override")
CONTROL = ("inference", "cached", "rope", "padded", "checkpoint", "normalized", "offload")
STALE = object()


class FloatView(mha.View):
    def view(self, *shape):
        x = super().view(*shape)
        return FloatView(x.leading, x.tail, x.lanes)

    def split(self, dim, sizes):
        return [FloatView(x.leading, x.tail, x.lanes) for x in super().split(dim, sizes)]


def execute(recipe, mode, cross, pre, first, fuse):
    projections = []
    calls = []
    positions = []
    allocations = []
    core_calls = []
    negotiations = []
    roles = []
    seq = ("q", "kv")
    padded = ("qp", "kvp")
    axis = 8

    def allocate(layer):
        assert layer == 3 and layer not in cache
        allocations.append(layer)
        cache[layer] = "allocated"

    cache = {3: "old"} if mode.cached else {2: "old"}
    inference = (
        NS(
            cache_manager=NS(cache=cache),
            allocate_memory=allocate,
            get_seqlens_pre_step=lambda: "start",
        )
        if mode.inference
        else None
    )

    def role(actual, module, tensor, name):
        if actual is None:
            return False
        assert actual == NS(module_type=module, tensor_type=tensor, name=name)
        return True

    def boundaries():
        first_op = projections[0]
        q, *others = [
            role(p.output_quantizer_role, "dpa", "qkv", core.name) for p in projections[:-1]
        ]
        assert all(v == q for v in others)
        y = role(core.output_quantizer_role, "linear", "input", projections[-1].name)
        d = role(core.grad_input_quantizer_role, "linear", "grad_output", first_op.name)
        assert y == d
        g = role(projections[-1].grad_input_quantizer_role, "dpa", "do", core.name)
        return q, y, g

    def capabilities():
        negotiations.append(boundaries())
        return recipe.current, recipe.mx

    def linear(width, out, **kw):
        assert kw["fuse_wgrad_accumulation"] is fuse
        if "normalization" in kw:
            assert pre and kw["normalization"] == "RMSNorm" and kw["zero_centered_gamma"]

        def call(src, *, is_first_microbatch, **opts):
            assert is_first_microbatch is first
            if inference:
                assert 3 in cache
            calls.append((call, opts))
            if out == 128:
                assert src == "attention"
                return "result"
            roles.append(boundaries())
            cls = FloatView if opts["fp8_output"] else mha.View
            return cls((4,), (out,), list(range(out)))

        call.name = kw.get("name") or f"auto_{len(projections)}"
        call.output_quantizer_role = call.grad_input_quantizer_role = STALE
        projections.append(call)
        return call

    def core(q, k, v, **options):
        assert options["inference_params"] is inference
        assert options["cu_seqlens_q"] == seq[0] and options["cu_seqlens_kv"] == seq[1]
        assert options["cu_seqlens_q_padded"] == padded[0]
        assert options["cu_seqlens_kv_padded"] == padded[1]
        assert options["pad_between_seqs"] is mode.padded
        packed = options["kv_layer" if cross else "qkv_layer"] is not None
        assert (k is None) == (v is None) == packed and (q is None) == (packed and not cross)
        core_calls.append((packed, options["checkpoint_core_attention"], options["fp8_output"]))
        return "attention"

    def rotate(x, angle, fmt, **kw):
        assert kw["interleaved"] and fmt == "thd" and not isinstance(x, FloatView)
        positions.append((angle, kw["start_positions"], kw["cu_seqlens"]))
        return x

    core.name = "mha.core_attention"
    core.get_qkv_quantization_capabilities = capabilities
    core.output_quantizer_role = core.grad_input_quantizer_role = STALE
    selected = (
        "MXFP8BlockScaling"
        if recipe.mx
        else "Float8CurrentScaling" if recipe.current else "DelayedScaling"
    )
    negotiated = recipe.enabled and recipe.custom and recipe.whole
    env.update(
        QuantizerRole=NS,
        Float8Tensor=FloatView,
        QuantizedTensorStorage=FloatView,
        Linear=linear,
        LayerNormLinear=linear,
        DotProductAttention=lambda *args, **kw: core,
        RMSNorm=lambda **kw: lambda x: x,
        apply_rotary_pos_emb=rotate,
        FP8GlobalStateManager=NS(
            is_fp8_enabled=lambda: recipe.enabled,
            get_fp8_recipe=lambda: NS(
                custom=lambda: recipe.custom,
                fp8_mha=recipe.whole,
                fp8_dpa=recipe.attention,
                float8_current_scaling=lambda: recipe.current != negotiated,
                mxfp8=lambda: recipe.mx != negotiated,
            ),
        ),
        _dpa_fp8_recipe=selected if recipe.override else "",
        _dpa_fp8_recipe_dpa=recipe.attention,
        _dpa_fp8_recipe_mha=recipe.whole,
        is_cpu_offload_enabled=lambda: mode.offload,
    )
    module = env["MultiheadAttention"](
        128,
        4,
        kv_channels=axis,
        attention_type="cross" if cross else "self",
        input_layernorm=pre,
        normalization="RMSNorm",
        zero_centered_gamma=True,
        qk_norm_type="RMSNorm" if mode.normalized else None,
        params_dtype="bf16",
        qkv_format="thd",
        rotary_pos_interleaved=True,
        fuse_wgrad_accumulation=fuse,
        name="mha",
        layer_number=3,
    )
    result = module.forward(
        "hidden",
        encoder_output="encoder",
        rotary_pos_emb=("Q", "K") if recipe.rope else None,
        inference_params=inference,
        pad_between_seqs=mode.padded,
        checkpoint_core_attention=mode.checkpoint,
        is_first_microbatch=first,
        cu_seqlens_q=seq[0],
        cu_seqlens_kv=seq[1],
        cu_seqlens_q_padded=padded[0],
        cu_seqlens_kv_padded=padded[1],
    )
    assert result == "result"
    assert [op for op, _ in calls] == (
        projections[1::-1] if cross else projections[:1]
    ) + projections[-1:]
    (qout,) = {o["fp8_output"] for _, o in calls[:-1]}
    ((packed, checkpoint, aout),) = core_calls
    assert not (qout and packed)
    grad = calls[-1][1]["fp8_grad"]
    wire = boundaries()
    assert roles and all(r == wire for r in roles)
    assert not negotiations or negotiations == [wire]
    assert len(allocations) <= 1
    if positions:
        assert len(positions) == 2 and [a for a, _, _ in positions] == ["Q", "K"]
        (starts,) = {s for _, s, _ in positions}
        lengths = tuple(n for _, _, n in positions)
        assert lengths in (seq, padded) and starts in (None, "start")
    else:
        lengths, starts = seq, None
    return (qout, aout, grad, *wire, bool(negotiations)), (
        bool(allocations),
        packed,
        checkpoint,
        bool(positions),
        starts is not None,
        lengths == padded,
    )


def emit(name, keys, fields, idx):
    def run(bits):
        active = {k: bool(v) for k, v in bits.items()}
        recipe = NS(**{k: active.get(k, False) for k in RECIPES})
        mode = NS(**{k: active.get(k, False) for k in CONTROL})
        configs = itertools.product(
            (False, True), (False, True), (None, True, False), (False, True)
        )
        rows = {execute(recipe, mode, *layout)[idx] for layout in configs}
        (row,) = rows
        return row

    terms, _ = explore(keys, run)
    props = "".join(f"  {k} : Bool\n" for k in keys)
    outputs = "".join(f"  {k} : Bool\n" for k in fields.split())
    values = ", ".join(render(t, lambda v: str(v).lower()) for t in terms)
    return f"""
structure {name} where
{props}
structure {name}Result where
{outputs}
def {name}.observed (c : {name}) : {name}Result :=
  ⟨{values}⟩
"""


Path("ExtractedMHABoundaries.lean").write_text(
    "namespace MHA.Boundaries\n"
    + emit("Recipe", RECIPES, "projection attention grad qRole dRole gRole negotiate", 0)
    + emit("Control", CONTROL, "allocate packed replay rotate starts padded", 1)
    + "end MHA.Boundaries\n"
)
