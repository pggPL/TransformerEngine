# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute MultiheadAttention on symbolic projections with tagged head channels."""

import collections
import inspect
import itertools
from dataclasses import dataclass
from functools import cache
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import Unsupported, discard, load
from symbolic import explore, render

FLAGS = (
    "cross",
    "preNorm",
    "returnNorm",
    "returnBias",
    "qkNorm",
    "rotary",
    "normFirst",
    "checkpoint",
)
DEFAULT_INIT = """
attention_dropout layernorm_epsilon init_method output_layer_init_method layer_number
window_size bottom_right_diagonal softcap tp_group tp_size fuse_wgrad_accumulation
get_rng_state_tracker sequence_parallel set_parallel_mode zero_centered_gamma
rotary_pos_interleaved ub_overlap_ag ub_overlap_rs ub_overlap_rs_dgrad ub_bulk_dgrad ub_bulk_wgrad
bias normalization device name qk_norm_eps seq_length micro_batch_size softmax_type
"""
DEFAULT_FORWARD = """
attention_mask attn_mask_type window_size bottom_right_diagonal is_first_microbatch
inference_params core_attention_bias_type core_attention_bias alibi_slopes
cu_seqlens_q_padded cu_seqlens_kv_padded max_seqlen_q max_seqlen_kv fast_zero_fill
pad_between_seqs thd_attention_policies thd_attention_policy_dispatch softcap
"""
HEADS, DIM, HIDDEN = 6, 8, 128


@dataclass
class View:
    leading: tuple
    tail: tuple
    lanes: list

    @property
    def shape(self):
        return self.leading + self.tail

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def dim(self):
        return len(self.shape)

    def stride(self, dim):
        assert dim == -1
        return 1

    def view(self, *shape):
        assert shape[: len(self.leading)] == self.leading
        tail = shape[len(self.leading) :]
        assert prod(tail) == len(self.lanes)
        return View(self.leading, tail, self.lanes)

    def reshape(self, *shape):
        assert shape.count(-1) == 1
        width = -prod(self.shape) // prod(shape)
        return self.view(*(width if n == -1 else n for n in shape))

    def squeeze(self, dim):
        dim = len(self.shape) + dim if dim < 0 else dim
        assert self.shape[dim] == 1
        return self.view(*self.shape[:dim], *self.shape[dim + 1 :])

    def split(self, dim, sizes):
        assert -len(self.tail) <= dim < 0
        n = self.tail[dim]
        if isinstance(sizes, int):
            sizes = [sizes] * (n // sizes)
        assert sum(sizes) == n
        block = prod(self.tail[len(self.tail) + dim + 1 :])
        start = 0
        parts = []
        for size in sizes:
            tail = list(self.tail)
            tail[dim] = size
            lanes = [
                lane
                for i, lane in enumerate(self.lanes)
                if start <= (i // block) % n < start + size
            ]
            parts.append(View(self.leading, tuple(tail), lanes))
            start += size
        return parts

    def term(self):
        name = self.lanes[0][0]
        assert self.tail == (len(self.lanes) // DIM, DIM)
        assert self.lanes == [(name, i) for i in range(len(self.lanes))]
        return name

    def transform(self, op, extra=""):
        name = f"({op} {self.term()}{extra})"
        return View(self.leading, self.tail, [(name, i) for _, i in self.lanes])


env = dict(
    collections=collections,
    torch=NS(nn=NS(Module=object), compiler=NS(is_compiling=lambda: False)),
    te_device_type=discard,
    get_default_init_method=discard,
    divide=lambda a, b: a // b,
    CPLoadBalancingStrategy=NS(DUAL_CHUNK_SWAP=None),
    TransformerEngineBaseModule=NS(_validate_name=discard),
    AttnTypes=("self", "cross"),
    AttnBiasTypes=("no_bias",),
    FP8GlobalStateManager=NS(is_fp8_enabled=lambda: False),
    _dpa_fp8_recipe="DelayedScaling",
    _dpa_fp8_recipe_dpa=False,
    _dpa_fp8_recipe_mha=False,
    SplitAlongDim=NS(apply=View.split),
    QuantizedTensorStorage=Unsupported,
    Float8Tensor=Unsupported,
    start_offload=discard,
)
env["dpa_utils"] = NS(
    **load(env, "attention/dot_product_attention/utils.py", ["check_set_window_size"])
)
load(env, "attention/multi_head_attention.py", ["MultiheadAttention"])
load(env, "attention/dot_product_attention/dot_product_attention.py", ["_unpack_packed_qkv"])


@cache
def check_arguments(fn, defaults, positional, keys):
    signature = inspect.signature(fn)
    supplied = signature.bind(*([None] * positional), **dict.fromkeys(keys)).arguments
    diff = (signature.parameters.keys() - supplied.keys()) ^ set(defaults.split())
    assert not diff, f"{fn.__qualname__}: exercise or classify changed arguments {sorted(diff)}"


def trace(flags, fmt, groups, interleaved, offload):
    c = NS(**flags)
    dpa = []
    thd = fmt == "thd"
    q_lengths, kv_lengths = ("q_lengths", "kv_lengths") if thd else (None, None)
    mask = "padding_causal" if thd else "causal"

    def leading(src):
        length = {"a.hidden": 5, "a.encoder": 7}[src]
        return {"sbhd": (length, 2), "bshd": (2, length), "thd": (2 * length,)}[fmt]

    def linear(width, out, *, norm=False, return_bias=False, return_layernorm_output=False, **kw):
        def call(src, **kwargs):
            if out == HIDDEN:
                assert width == HEADS * DIM and not norm
                if return_bias:
                    return f"(m.projectWithBias {src}).1", f"(m.projectWithBias {src}).2"
                return f"(m.project {src})"

            assert width == HIDDEN and not return_bias
            if out == HEADS * DIM:
                name = f"(m.normQuery {src})" if norm else f"(m.query {src})"
                fields = [(name + ".1" if norm else name, HEADS)]
            elif out == 2 * groups * DIM:
                assert not norm
                name = f"(m.kv {src})"
                fields = [(name + ".1", groups), (name + ".2", groups)]
            else:
                assert out == (HEADS + 2 * groups) * DIM
                name = f"(m.normQKV {src})" if norm else f"(m.qkv {src})"
                base = name + ".1" if norm else name
                fields = [(base + ".1", HEADS), (base + ".2.1", groups), (base + ".2.2", groups)]

            chunks = groups if interleaved else 1
            lanes = [
                (field, i)
                for g in range(chunks)
                for field, heads in fields
                for i in range(g * heads * DIM // chunks, (g + 1) * heads * DIM // chunks)
            ]
            projection = View(leading(src), (out,), lanes)
            return (projection, name + ".2") if return_layernorm_output else projection

        call.name = None
        return call

    def attention(q, k, v, **kw):
        assert kw["checkpoint_core_attention"] is c.checkpoint
        assert kw["qkv_format"] == fmt
        assert kw["attn_mask_type"] == mask and kw["window_size"] == (-1, 0)
        assert kw["cu_seqlens_q"] == q_lengths and kw["cu_seqlens_kv"] == kv_lengths
        q, k, v, _ = env["_unpack_packed_qkv"](
            kw["qkv_layer"],
            kw["kv_layer"],
            q,
            k,
            v,
            fmt,
            kw["qkv_interleave_dim"],
            kw["inference_params"],
        )
        assert q.tail == (HEADS, DIM) and k.tail == v.tail == (groups, DIM)
        dpa.extend([q.term(), k.term(), v.term()])
        return "ctx"

    attention.name = None
    norms = iter(["m.qNorm", "m.kNorm"])

    def make_norm(**kw):
        op = next(norms)
        return lambda x: x.transform(op)

    def rotate(x, pos, layout, **kw):
        assert layout == fmt and kw["fused"]
        assert kw["cu_seqlens"] == {"a.qPos": q_lengths, "a.kPos": kv_lengths}[pos]
        return x.transform("m.rope", " " + pos)

    env.update(
        is_cpu_offload_enabled=lambda: offload,
        apply_rotary_pos_emb=rotate,
        LayerNorm=make_norm,
        Linear=linear,
        LayerNormLinear=lambda *args, **kw: linear(*args, norm=True, **kw),
        DotProductAttention=lambda *args, **kw: attention,
    )
    init = dict(
        kv_channels=DIM,
        num_gqa_groups=groups,
        params_dtype="bf16",
        attention_type="cross" if c.cross else "self",
        input_layernorm=c.preNorm,
        return_layernorm_output=c.returnNorm,
        return_bias=c.returnBias,
        qk_norm_type="LayerNorm" if c.qkNorm else None,
        qk_norm_before_rope=c.normFirst,
        qkv_format=fmt,
        attn_mask_type=mask,
        fuse_qkv_params=interleaved is not None,
        qkv_weight_interleaved=interleaved is not False,
    )
    runtime = dict(
        checkpoint_core_attention=c.checkpoint,
        encoder_output="a.encoder",
        cu_seqlens_q=q_lengths,
        cu_seqlens_kv=kv_lengths,
        rotary_pos_emb=("a.qPos", "a.kPos") if c.rotary else None,
    )
    cls = env["MultiheadAttention"]
    check_arguments(cls.__init__, DEFAULT_INIT, 3, tuple(init))
    check_arguments(cls.forward, DEFAULT_FORWARD, 2, tuple(runtime))
    module = cls(HIDDEN, HEADS, **init)
    out = module.forward("a.hidden", **runtime)
    result = f".tuple [{', '.join(out)}]" if isinstance(out, tuple) else f".single {out}"
    return (*dpa, result)


def main():
    terms = None
    for layout in itertools.product(
        ("sbhd", "bshd", "thd"), (1, 2, HEADS), (None, False, True), (False, True)
    ):
        row, _ = explore(FLAGS, lambda flags: trace(flags, *layout))
        assert terms is None or terms == row, layout
        terms = row
    q, k, v, out = map(render, terms)
    Path("ExtractedMHA.lean").write_text(
        f"""import MHASpec

namespace MHA

variable {{T : Type}} (m : Modules T) (c : Config) (a : Inputs T)

def extractedOperands : T × T × T :=
  ({q}, {k}, {v})

def extractedOutput (ctx : T) : Output T :=
  {out}

def extracted : Output T :=
  let (q, k, v) := extractedOperands m c a
  extractedOutput m c a (m.attend q k v)

end MHA
"""
    )


if __name__ == "__main__":
    main()
