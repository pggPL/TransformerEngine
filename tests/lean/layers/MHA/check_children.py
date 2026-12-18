# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Construct both projection classes and check the MHA views against their partitions."""

import itertools
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import B, discard
from layers.MHA import extract as mha
from layers.NormLinear import check_admission as norm
from constructor import constructor
from symbolic import explore, render

_, normalized = norm.setup()
ordinary = constructor(normalized)
ordinary["Linear"].init_fp8_metadata = discard
ordinary.update(torch=normalized["torch"], divide=normalized["divide"], mp=False)
normalized.update(using_cublasmp_backend=lambda: False, is_ub_initialized=lambda: True)
flags = ("cross", "pre", "fused", "primary", "onMeta", "badNorm", "multi", "parallel")


class WidthMismatch(Exception):
    pass


class Projection(mha.View):
    def view(self, *shape):
        if prod(shape) != prod(self.shape):
            raise WidthMismatch
        return super().view(*shape)


def trace(c, ranks, groups, interleaved):
    p = ranks if c.multi else 1
    per = p if c.parallel else 1
    inputs = []
    calls = []

    for scope in (normalized, ordinary):
        scope["FP8GlobalStateManager"].with_fp8_parameters = lambda: c.primary

    def child(width, out, *, use_norm=False, **kw):
        cls = normalized["LayerNormLinear"] if use_norm else ordinary["Linear"]
        mod = cls(width, out, **kw)
        assert mod.tp_size == p
        assert sum(mod.parameter_split_sizes) == mod.out_features
        for n, size in zip(mod.weight_names, mod.parameter_split_sizes, strict=True):
            assert mod.params[n].shape == (size, mod.in_features)
        inputs.append((use_norm, mod.in_features, mod.out_features, mod.parameter_split_sizes))

        def call(src, **kwargs):
            calls.append(src)
            if src == "attention":
                return "out"
            return Projection((4,), (mod.out_features,), list(range(mod.out_features)))

        call.name = kw.get("name")
        return call

    def dpa(q, k, v, **kwargs):
        q, k, v, _ = mha.env["_unpack_packed_qkv"](
            kwargs["qkv_layer"],
            kwargs["kv_layer"],
            q,
            k,
            v,
            kwargs["qkv_format"],
            kwargs["qkv_interleave_dim"],
            None,
        )
        assert q.tail == (12 // p, 8)
        assert k.tail == v.tail == (groups // p, 8)
        return "attention"

    dpa.name = "attention"
    mha.env.update(
        get_distributed_world_size=lambda p: p,
        is_cpu_offload_enabled=lambda: False,
        Linear=child,
        LayerNormLinear=lambda *args, **kw: child(*args, use_norm=True, **kw),
        DotProductAttention=lambda *args, **kw: dpa,
    )
    try:
        m = mha.env["MultiheadAttention"](
            128,
            12,
            kv_channels=8,
            params_dtype=B,
            num_gqa_groups=groups,
            tp_group=p,
            set_parallel_mode=c.parallel,
            input_layernorm=c.pre,
            normalization="invalid" if c.badNorm else "RMSNorm",
            attention_type="cross" if c.cross else "self",
            fuse_qkv_params=c.fused,
            qkv_weight_interleaved=interleaved,
            device="meta" if c.onMeta else "cuda",
            qkv_format="thd",
        )
    except (RuntimeError, AssertionError) as err:
        if not any(
            msg in str(err)
            for msg in (
                "Unsupported normalization",
                "Cannot split module",
                "Splitting QuantizedTensor",
            )
        ):
            raise
        return ".rejected"
    q, kv = 96 // per, 8 * groups // per
    parts = [[q], [kv, kv]] if c.cross else [[q, kv, kv]]
    expected = [
        (i == 0 and c.pre, 128, sum(row), [sum(row)] if c.fused else row)
        for i, row in enumerate(parts)
    ]
    expected.append((False, q, 128, [128]))
    assert inputs == expected
    assert m.qkv_weight_interleaved == (c.fused and interleaved)
    try:
        assert m.forward("hidden", encoder_output="encoder") == "out"
    except WidthMismatch:
        return ".width"
    assert calls == (["encoder"] if c.cross else []) + ["hidden", "attention"]
    return ".fits"


def run(bits):
    c = NS(**{k: bool(v) for k, v in bits.items()})
    outcomes = {trace(c, *layout) for layout in itertools.product((2, 3), (6, 12), (False, True))}
    (outcome,) = outcomes
    return (outcome,)


overlap_flags = "active pre ag rs scatter bulkD bulkW mp".split()


def overlap(c, cross, ranks, parallel, sequence):
    mha.env.update(
        Linear=ordinary["Linear"],
        LayerNormLinear=normalized["LayerNormLinear"],
        DotProductAttention=discard,
    )
    ordinary["mp"] = c.mp
    normalized["using_cublasmp_backend"] = lambda: c.mp
    for scope in (normalized, ordinary):
        scope["FP8GlobalStateManager"].with_fp8_parameters = lambda: False
        scope["warnings"] = NS(warn=discard)

    def create(ready):
        for scope in (normalized, ordinary):
            scope["is_ub_initialized"] = lambda: ready
        return mha.env["MultiheadAttention"](
            128,
            12,
            kv_channels=8,
            params_dtype=B,
            num_gqa_groups=6,
            tp_group=ranks,
            set_parallel_mode=parallel,
            sequence_parallel=sequence,
            input_layernorm=c.pre,
            attention_type="cross" if cross else "self",
            ub_overlap_ag=c.ag,
            ub_overlap_rs=c.rs,
            ub_overlap_rs_dgrad=c.scatter,
            ub_bulk_dgrad=c.bulkD,
            ub_bulk_wgrad=c.bulkW,
        )

    m = create(True)
    try:
        create(False)
    except AssertionError as err:
        assert "initialize_ub" in str(err)
        requires = True
    else:
        requires = False

    if cross:
        assert not any(
            (
                m.key_value.ub_overlap_ag_fprop,
                m.key_value.ub_overlap_rs_dgrad,
                m.key_value.ub_bulk_dgrad,
                m.key_value.ub_bulk_wgrad,
            )
        )
        first = m.layernorm_query if c.pre else m.query_layer
    else:
        first = m.layernorm_qkv if c.pre else m.qkv
    assert m.proj.ub_name == "proj" and first.ub_name == ("qkv" if c.pre else None)
    return (
        requires,
        first.ub_overlap_ag_fprop,
        first.ub_overlap_rs_dgrad,
        first.ub_bulk_dgrad,
        first.ub_bulk_wgrad,
        m.proj.ub_overlap_rs_fprop,
        m.proj.ub_overlap_ag_dgrad,
    )


def transport(bits):
    c = NS(**{k: bool(v) for k, v in bits.items()})
    cases = [
        (p, par, sp)
        for p, par, sp in itertools.product((1, 2), (False, True), (False, True))
        if (p > 1 and par and sp) == c.active
    ]
    routes = {overlap(c, cross, *args) for cross in (False, True) for args in cases}
    (route,) = routes
    return route


if __name__ == "__main__":
    (term,), _ = explore(flags, run)
    ub, _ = explore(overlap_flags, transport)
    Path("ExtractedMHAChildren.lean").write_text(
        """namespace MHA.Children
inductive Result | rejected | width | fits
structure Choice where
"""
        + "".join(f"  {field} : Bool\n" for field in flags)
        + f"\ndef observed (c : Choice) : Result := {render(term)}\n\nstructure Overlap where\n"
        + "".join(f"  {field} : Bool\n" for field in overlap_flags)
        + """
structure Transport where
  requiresInit : Bool
  columnAG : Bool
  columnRS : Bool
  bulkD : Bool
  bulkW : Bool
  rowRS : Bool
  rowAG : Bool

def route (c : Overlap) : Transport :=
"""
        + "  ⟨"
        + ", ".join(render(t, lambda v: str(v).lower()) for t in ub)
        + "⟩\n\nend MHA.Children\n"
    )
