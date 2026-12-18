# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Exercise construction, public rejection, cache lookup and graph break predicates."""

import ast
import dataclasses
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, discard, load
from correctness import Tensor, environment
from extract import BASE
from symbolic import explore, render


class Base:
    def __init__(self, **kw):
        self.fp8, self.fp8_meta, self.quantizers = False, {}, {}
        self.training, self.registered, self.tp_group = True, None, None

    def prepare_forward_ctx(self, x, **kw):
        return nullcontext(x)

    def set_tensor_parallel_group(self, group):
        self.tp_group = group

    def register_parameter(self, name, param, **kw):
        self.registered = name
        setattr(self, name, param)

    register_load_state_dict_post_hook = staticmethod(discard)


class Child:
    def __init__(self, scale, **kw):
        self.scale = scale
        vars(self).update(kw)

    def __call__(self, *args, **kw):
        self.kw = kw
        return self


def setup_public(env):
    path = ROOT / BASE / "dot_product_attention.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if getattr(node, "name", "") == "DotProductAttention"
    )
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("__init__", "forward", "_checkpointed_attention_forward")
    ]
    logger = NS(setLevel=discard, hasHandlers=lambda: True, info=discard)
    env.update(
        TransformerEngineBaseModule=Base,
        logging=NS(getLogger=lambda _: logger),
        attn_log=NS(_log_level=0),
        fields=dataclasses.fields,
        nullcontext=nullcontext,
        set_all_rng_states=discard,
        Parameter=lambda t: t,
        FlashAttention=Child,
        FusedAttention=Child,
        UnfusedDotProductAttention=Child,
        checkpoint=lambda f, *a, **kw: f(*a, **kw),
    )
    env["AttnTypes"] = next(
        ast.literal_eval(s.value)
        for s in ast.parse((ROOT / "constants.py").read_text()).body
        if isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "AttnTypes"
    )
    env["torch"].zeros = lambda n, **kw: NS(size=n, requires_grad=False)
    env["torch"].are_deterministic_algorithms_enabled = lambda: False
    env["torch"].compiler.is_compiling = lambda: True
    load(env, BASE + "dot_product_attention.py", ["_needs_eager_dpa"])
    helpers = load(env, BASE + "utils.py", ["AttentionParams", "qkv_layout_needs_detection"])
    vars(env["dpa_utils"]).update(helpers)
    env["dpa_utils"].get_full_cu_seqlens = lambda batch, n, _: (batch, n)
    annotations = ast.ImportFrom("__future__", [ast.alias("annotations")], 0)
    module = ast.fix_missing_locations(ast.Module([annotations, cls], []))
    exec(compile(module, str(path), "exec"), env)
    return env["DotProductAttention"]


def construct(cls, flags):
    c = NS(**flags)
    tracker = NS(get_states=lambda: {}, fork=lambda: nullcontext())
    instance = cls(
        8,
        (64, 32) if c.split else 64,
        num_gqa_groups=4 if c.gqa else None,
        tp_size=2 if c.tp else 1,
        tp_group=4 if c.group else None,
        sequence_parallel=bool(c.sp),
        get_rng_state_tracker=(lambda: tracker) if c.tracker else None,
        attention_dropout=0.1 if c.dropout else 0.0,
        return_max_logit=bool(c.maximum),
        softmax_type="learnable" if c.learn else "off-by-one" if c.fixed else "vanilla",
    )
    children = instance.flash_attention, instance.fused_attention, instance.unfused_attention
    for child in children:
        assert child.scale == 0.125 and child.attention_dropout == instance.attention_dropout
        assert child.attention_dropout_ctx is children[0].attention_dropout_ctx
    for child in children[1:]:
        assert child.softmax_type == instance.softmax_type
        assert child.return_max_logit == bool(c.maximum)
    return (
        str(instance.tp_size),
        str(instance.num_gqa_groups_per_partition),
        str(instance.hidden_size_per_attention_head_k),
        str(instance.hidden_size_per_attention_head_v),
        str(instance.softmax_offset.size if instance.softmax_offset is not None else 0),
        instance.registered == "softmax_offset",
        instance.rng_states_tracker is tracker,
        children[0].attention_dropout_ctx is not nullcontext,
    )


def admission(env, cls, tensor, flags):
    c = NS(**flags)
    try:
        layer = cls(
            8,
            64,
            num_gqa_groups=3 if c.badDiv else 4,
            attention_type="unknown" if c.badKind else "cross",
            attn_mask_type="bad" if c.badMask else "padding,causal",
            window_size=(-2, 1) if c.badWindow else None,
            tp_size=2,
        )
        q = tensor((7, 4, 64), "bf16", NS(type="cuda"))
        k = tensor((9, 2, 64), "bf16", q.device)
        v = tensor((9, 2, 64), "bf16", q.device)
        q.device = NS(type="cpu") if c.badDevice else q.device
        k.dtype = "fp16" if c.badDtype else k.dtype
        v.shape = (8, 2, 64) if c.badKV else v.shape
        q.shape = (7, 4, 32) if c.badQK else q.shape
        v.shape = (9, 2, 32) if c.badV else v.shape
        if c.badGroups:
            k.shape = v.shape = (9, 3, 64)
        kw = dict(
            qkv_format="thd",
            max_seqlen_q=7,
            max_seqlen_kv=9,
            cu_seqlens_q=tensor((3,), ".int32", q.device),
            cu_seqlens_kv=tensor((3,), ".int32", q.device),
        )
        if c.badTHD:
            kw["attn_mask_type"] = "causal"
        if c.badOffsets:
            kw["cu_seqlens_q"].dtype = ".int64"
        if c.badCap:
            kw["softcap"] = -1
        if c.missing:
            v = None
        env["_attention_backends"] = dict(
            backend_selection_requires_update=True, attention_params=None
        )
        env["dpa_utils"].get_attention_backend = lambda _: (
            False,
            None,
            not c.unavailable,
            1,
            False,
            None,
        )
        out = layer.forward(q, k, v, **kw)
    except (AssertionError, ValueError):
        return (False,)
    assert out is layer.fused_attention
    return (True,)


def cache(env, cls, tensor, flags):
    c = NS(**flags)
    env["_attention_backends"] = cache = dict(
        backend_selection_requires_update=True, attention_params=None
    )
    layer = cls(8, 64, num_gqa_groups=4)
    layer.fp8_meta = dict(recipe=1, ignored=0)
    args = [tensor((5, 2, h, 64), "bf16", NS(type="cuda")) for h in (8, 4, 4)]
    for t in args:
        t.requires_grad = False
    env["dpa_utils"].get_attention_backend = lambda _: (False, None, True, 1, False, None)
    assert layer.forward(*args) is layer.fused_attention
    cache["backend_selection_requires_update"] = bool(c.invalidate)
    layer.fp8_meta = dict(recipe=2 if c.recipe else 1, ignored=int(bool(c.noise)))
    layer.training = not c.evalMode
    args[0].requires_grad = bool(c.queryGrad)
    args[2].requires_grad = bool(c.valueGrad)
    env["torch"].is_grad_enabled = lambda: not c.noGrad
    env["dpa_utils"].get_attention_backend = lambda _: (True, NS(major=3), False, 0, False, None)
    out = layer.forward(*args, checkpoint_core_attention=bool(c.replay))
    env["torch"].is_grad_enabled = lambda: True
    assert out in (layer.flash_attention, layer.fused_attention)
    return (
        out is layer.flash_attention,
        cache["attention_params"].requires_backward,
        cache["use_flash_attention"],
        cache["backend_selection_requires_update"],
    )


def fallback(env, flags):
    c = NS(**flags)
    env["FP8GlobalStateManager"].quantization_state = NS(
        fp8_enabled=bool(c.fp8), fp8_recipe=NS(fp8_dpa=c.dpa, fp8_mha=c.mha)
    )
    owner = NS(
        qkv_format="thd" if c.thd else "bshd",
        cp_group=1 if c.cp else None,
        rng_states_tracker=1 if c.tracker else None,
        attention_dropout=0.1 if c.dropout else 0,
    )
    x = NS(
        is_contiguous=lambda: not c.strided,
        untyped_storage=lambda: NS(size=lambda: 4 if c.shared else 2),
        numel=lambda: 1,
        element_size=lambda: 2,
    )
    call = dict(
        self=owner,
        checkpoint_core_attention=c.replay,
        thd_attention_policies=[] if c.policies else None,
        max_seqlen_q=None if c.missingQ else 5,
        max_seqlen_kv=None if c.missingKV else 5,
        kv_layer=x if c.declared else None,
        query_layer=x,
    )
    return (env["_needs_eager_dpa"](call) is not None,)


def distributed(env, cls, tensor, flags):
    c = NS(**flags)
    if c.hierarchical:
        group, comm, ranks = [2, 3], "a2a+p2p", list(range(6))
    elif c.cp:
        group, ranks = 2, [0, 1]
        comm = "all_gather" if c.gather else "a2a" if c.a2a else "p2p"
    else:
        group, comm, ranks = None, "p2p", None
    stream = object() if group is not None else None
    fmt = "thd" if c.thd else "bshd"
    layer = cls(
        8,
        64,
        qkv_format=fmt,
        attn_mask_type="padding" if c.thd else "no_mask",
        cp_group=group,
        cp_comm_type=comm,
        cp_global_ranks=ranks,
        cp_stream=stream,
        bottom_right_diagonal=not c.left,
        softcap=1.5 if c.cap else 0.0,
        softmax_scale=0.25 if c.scale else None,
        layer_number=3 if c.third else None,
    )
    shape = (10, 8, 64) if c.thd else (2, 5, 8, 64)
    device = NS(type="cuda")
    args = [tensor(shape, "bf16", device) for _ in range(3)]
    cu = tensor((3,), ".int32", device)
    env["_attention_backends"] = state = dict(
        backend_selection_requires_update=True, attention_params=None
    )
    env["dpa_utils"].get_attention_backend = lambda _: (True, NS(major=3), False, 0, False, None)
    out = layer.forward(*args, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=5, max_seqlen_kv=5)
    p = state["attention_params"]
    kw = out.kw
    assert kw["cp_group"] is group and kw["cp_global_ranks"] is ranks and kw["cp_stream"] is stream
    assert kw["cp_comm_type"] == p.cp_comm_type == comm
    assert kw["qkv_layout"] == "_".join([fmt] * 3)
    assert kw["max_seqlen_q"] == p.max_seqlen_q and kw["max_seqlen_kv"] == p.max_seqlen_kv
    assert kw["softcap"] == p.softcap and p.softmax_scale == out.scale
    return (
        str(p.cp_size),
        str(p.cp_size_a2a),
        p.context_parallel,
        str(p.max_seqlen_q),
        str(p.max_seqlen_kv),
        p.bottom_right_diagonal,
        str(int(p.softcap * 2)),
        str(int(p.softmax_scale * 8)),
        str(layer.layer_number),
    )


def fused_fallback(env, flags):
    c = NS(**flags)
    env["_fused_attn_op"] = None if c.missing else object()
    env["is_cpu_offload_enabled"] = lambda: bool(c.offload)
    call = dict(
        self=NS(use_FAv2_bwd=bool(c.fa2)),
        fp8=c.fp8,
        cp_group=1 if c.cp else None,
        score_mod=object() if c.score else None,
    )
    return (env["_needs_eager_fused_attention"](call) is not None,)


def emit_public(env, tensor):
    cls = setup_public(env)
    lines = []
    for name, kind, output, cases, run in [
        (
            "constructed",
            "Init",
            "Prepared",
            "split gqa tp group sp tracker dropout maximum learn fixed",
            lambda f: construct(cls, f),
        ),
        (
            "accepts",
            "Invalid",
            "Bool",
            (
                "badDiv badKind badMask badWindow badDevice badDtype badKV badQK badV badGroups"
                " badTHD badOffsets badCap missing unavailable"
            ),
            lambda f: admission(env, cls, tensor, f),
        ),
        (
            "cacheResult",
            "Change",
            "Cache",
            "invalidate recipe noise evalMode queryGrad valueGrad noGrad replay",
            lambda f: cache(env, cls, tensor, f),
        ),
        (
            "eagerRequired",
            "Compile",
            "Bool",
            (
                "fp8 dpa mha cp replay policies thd missingQ missingKV declared strided shared"
                " tracker dropout"
            ),
            lambda f: fallback(env, f),
        ),
        (
            "publicRoute",
            "Distributed",
            "Local",
            "hierarchical cp gather a2a thd left cap scale third",
            lambda f: distributed(env, cls, tensor, f),
        ),
        (
            "fusedEager",
            "Fused",
            "Bool",
            "missing offload fp8 cp fa2 score",
            lambda f: fused_fallback(env, f),
        ),
    ]:
        keys = cases.split()
        terms, count = explore(keys, run)
        value = ", ".join(render(t, lambda x: str(x).lower()) for t in terms)
        lines.append(
            f"\ndef {name} (c : {kind}) : {output} := "
            + (f"⟨{value}⟩" if len(terms) > 1 else value)
        )
        print("DPA", name, count, "paths")
    return "\n".join(lines)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    Path("ExtractedDPAAdmission.lean").write_text(
        "import DPAAdmissionSpec\n\nnamespace DPAPublic\n"
        + emit_public(environment(), Tensor)
        + "\n\nend DPAPublic\n"
    )
