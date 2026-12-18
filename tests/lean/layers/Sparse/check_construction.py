# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Run all sparse constructors with symbolic dimensions and tagged options."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Dim:
    def __init__(self, value):
        self.text = value

    def __str__(self):
        return self.text

    def __mul__(self, other):
        return Dim(f"({self} * {other})")

    def __rmul__(self, other):
        return Dim(f"({other} * {self})")

    def __add__(self, other):
        return Dim(f"({self} + {other})")

    def __radd__(self, other):
        return Dim(f"({other} + {self})")

    def __rfloordiv__(self, other):
        return Dim(f"({other} / {self})")

    def __le__(self, value):
        assert value == 0
        return False

    def __gt__(self, value):
        assert self.text == "c.rope" and value == 128
        return False

    def __eq__(self, value):
        assert self.text == "c.indexHeads" and value == 32
        return True

    def __rmod__(self, value):
        assert self.text == "c.groups" and value == 64 * 512
        return 0


def linear(src, dst, *, bias, device, params_dtype):
    assert (bias, device, params_dtype) == (False, "device", "dtype")
    return f"({src}, {dst})"


def norm(width, *, eps, device, dtype):
    assert (eps, device, dtype) == ("eps", "device", "dtype")
    return width


def zeros(*sizes, device, dtype):
    assert (device, dtype) == ("device", "dtype")
    return "[" + ", ".join(map(str, sizes)) + "]"


def init(cls, file):
    path = f"attention/sparse_attention/{file}.py"
    return load(env, path, ["__init__"], cls)["__init__"]


def compressor(hidden, width, ratio, overlap, eps, device, dtype, *, weight_width=0):
    m = NS()
    comp_init(m, hidden, width, ratio, overlap, eps, device, dtype, weight_width=weight_width)
    return (
        f"⟨{m.fused_proj}, {m.ape}, {m.kv_norm}, {m.projected}, {m.weight_width}, "
        f"{m.ratio}, {str(m.overlap).lower()}⟩"
    )


def indexer(hidden, rank, width, heads, top_k, ratio, eps, device, dtype):
    m = NS()
    idx_init(m, hidden, rank, width, heads, top_k, ratio, eps, device, dtype)
    return f"⟨{m.compressor}, {m.q_proj}, {m.head_dim}, {m.n_heads}, {m.top_k}, {m.ratio}⟩"


def rotate(ratio, width, theta, device, length):
    state = {}

    def register(name, value, *, persistent):
        assert not persistent
        state[name] = value

    assert (theta, device) == ("theta", "device")
    m = NS(register_buffer=register)
    rope_init(m, ratio, width, theta, device, length)
    assert m.theta == theta
    if length is None:
        assert state == dict(cos=None, sin=None)
        warm = "none"
    else:
        for name in ("cos", "sin"):
            assert state[name] == (name, "initial", str(m.ratio), str(m.width), theta, device)
        warm = "some initial"
    return f"some ({m.ratio}, {m.width}, {warm})"


def tables(*args):
    return tuple((name, *map(str, args)) for name in ("cos", "sin")), None


env = dict(
    super=lambda: object(),
    torch=NS(nn=NS(Parameter=lambda x: x), zeros=zeros, float32="f32"),
    RMSNorm=norm,
    Linear=linear,
    Compressor=compressor,
    Indexer=indexer,
    DSv4RotaryEmbedding=rotate,
    _validate_dsa_rope_width=lambda *args: None,
    build_dsv4_rope_tables=tables,
)
comp_init = init("Compressor", "compressor")
idx_init = init("Indexer", "indexer")
attn_init = init("DSv4Attention", "dsv4_attention")
rope_init = load(env, "attention/rope.py", ["__init__"], "DSv4RotaryEmbedding")["__init__"]


def run(csa, custom, initial, layout):
    m = NS()
    attn_init(
        m,
        Dim("c.hidden"),
        Dim("c.qRank"),
        layer_type="compressed_sparse_attention" if csa else "heavily_compressed_attention",
        head_dim=512,
        rope_head_dim=Dim("c.rope"),
        sliding_window=Dim("c.window"),
        compression_ratio=Dim("c.ratio"),
        o_groups=Dim("c.groups"),
        o_lora_rank=Dim("c.outRank"),
        index_n_heads=Dim("c.indexHeads"),
        index_topk=Dim("c.topK"),
        rope_theta="theta",
        rope="none" if custom else None,
        rms_norm_eps="eps",
        max_seqlen=initial,
        device="device",
        params_dtype="dtype",
        qkv_format=layout,
    )
    assert m.rope_theta == (None if custom else "theta")
    assert m.rms_norm_eps == "eps" and m.qkv_format == layout
    idx = f"some {m.indexer}" if hasattr(m, "indexer") else "none"
    return (
        f"⟨{m.q_a_kv_proj}, {m.q_b_proj}, {m.q_a_norm}, {m.kv_norm}, {m.compressor}, "
        f"{idx}, {m.o_a_proj}, {m.o_b_proj}, {m.sinks}, {m.sliding_window}, "
        f"{m.rope}, {m.hidden_size}, {m.q_lora_rank}, {m.head_dim}, {m.rope_head_dim}, "
        f"{m.compression_ratio}, {m.o_groups}, {m.o_lora_rank}, {str(m.is_csa).lower()}, c.layout⟩"
    )


def plan(csa, custom, initial):
    results = {run(csa, custom, initial, layout) for layout in ("thd", "bshd", "sbhd")}
    assert len(results) == 1
    return results.pop()


def compression(overlap):
    return compressor(
        Dim("h"), Dim("w"), Dim("r"), overlap, "eps", "device", "dtype", weight_width=Dim("weights")
    )


def selection():
    return indexer(*(Dim(k) for k in ("h", "q", "w", "n", "topK", "r")), "eps", "device", "dtype")


def branch(csa):
    return f"""if custom then {plan(csa,True,None)}
    else match initial with
      | none => {plan(csa,False,None)}
      | some initial => {plan(csa,False,"initial")}"""


Path("ExtractedSparseConstruction.lean").write_text(
    f"""import SparseConstructionSpec

namespace Sparse.Construction
open Sparse.Admission

def pyComp (h w r weights : Nat) (overlap : Bool) : Compressor :=
  if overlap then {compression(True)} else {compression(False)}

def pyIndex (h q w n topK r : Nat) : Indexer :=
  {selection()}

def pyPlan (c : Request) (custom : Bool) (initial : Option Nat) : Attention :=
  if c.kind == "compressed_sparse_attention" then
    {branch(True)}
  else
    {branch(False)}

end Sparse.Construction
"""
)
