# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the three sparse forwards on symbolic tensors and dimensions."""

import builtins
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load


def render(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, tuple):
        return "[" + ", ".join(map(render, value)) + "]"
    return str(value)


class Dim(str):
    def __floordiv__(self, other):
        return Dim(f"({self} / {other})")

    def __mul__(self, other):
        return Dim(f"({self} * {other})")

    def __rmul__(self, other):
        return Dim(f"({other} * {self})")

    def __add__(self, other):
        return Dim(f"({self} + {other})")

    def __sub__(self, other):
        if self == "(c.batch + 1)" and other == 1:
            return Dim("c.batch")
        return Dim(f"({self} - {other})")

    def __pow__(self, exponent):
        assert exponent == -0.5
        return ("rsqrt", self)

    def cumsum(self, dim, dtype):
        assert dim == 0 and dtype == "int32"
        return ("cumsum", self)

    def __lt__(self, other):
        assert (str(self), other) in (("(c.batch + 1)", 2), ("c.seq", "c.ratio"), ("c.seq", "r"))
        return False

    def __bool__(self):
        assert str(self) in {
            "c.heads",
            "(c.seq / c.ratio)",
            "(c.tokens / c.ratio)",
            "(lengths.sum / r)",
        }
        return True

    def __ne__(self, other):
        if str(self) == "c.batch" and other == 1:
            return False  # DSv4 context guard, restricted to a single sequence.
        return super().__ne__(other)


class Tensor(str):
    device = "gpu"
    shape = ()

    @property
    def ndim(self):
        return len(self.shape)

    def split(self, widths, dim):
        assert dim == -1
        return tuple(op("split", self, widths, i) for i in range(len(widths)))

    def contiguous(self):
        return self

    def reshape(self, *shape):
        return op("view", self, tuple(f"({d} : Nat)" if isinstance(d, Dim) else d for d in shape))

    def transpose(self, a, b):
        assert (a, b) == (0, 1)
        result = op("transpose", self)
        if self.shape:
            result.shape = (self.shape[1], self.shape[0], self.shape[2])
        return result

    def unsqueeze(self, dim):
        assert dim == -2
        return self.reshape(*self.shape[:-1], 1, self.shape[-1])

    def detach(self):
        result = op("stop", self)
        result.shape = self.shape
        return result

    def float(self):
        return op("float", self)

    def __neg__(self):
        return op("neg", self)

    def __getitem__(self, key):
        assert key == -1
        return ("last", self)

    def masked_fill(self, mask, value):
        assert value == 0 and mask[0] == "tail"
        return op("zeroTail", self, *mask[1:])


class Range:
    def __init__(self, n, *, device, dtype=None):
        assert device == "gpu"
        self.n = n
        self.dtype = dtype

    def __mul__(self, step):
        assert self.dtype == "int32" and self.n == "(c.batch + 1)"
        return op("uniform", "c.batch", step)

    def __lt__(self, bound):
        assert bound[0] == "last"
        self.prefixes = bound[1]
        return self

    def __getitem__(self, key):
        assert key == (slice(None), None)
        return self

    def __invert__(self):
        return ("tail", self.n, self.prefixes)


def op(name, *args):
    v = Tensor(f"v{len(bindings)}")
    bindings.append(f"    let {v} := o.{name} " + " ".join(map(render, args)))
    return v


def param(name):
    return Tensor(f'(o.param "{name}")')


def optional(arg):
    return "none" if arg is None else f"(some {arg})"


def compress(kv, gate, ape, cu, cc, *, ratio, overlap, total_comp):
    return op("compress", kv, gate, ape, cu, cc, ratio, overlap, total_comp)


def select(q, k, w, cu, cc, *, top_k, ratio, max_seqlen, max_compressed_seqlen, scale):
    assert scale[0] == "rsqrt"
    return op("select", q, k, w, cu, cc, top_k, ratio, max_seqlen, max_compressed_seqlen, scale[1])


def attend(q, kv, k, sink, cu, cc, *, window_size, ratio, indices, max_compressed_seqlen):
    return op(
        "attend",
        q,
        kv,
        k,
        sink,
        cu,
        cc,
        window_size,
        ratio,
        optional(indices),
        optional(max_compressed_seqlen),
    )


def rope(seq, device):
    assert device == "gpu"
    return tuple(
        tuple(op("rope", seq, compressed, sin) for sin in (False, True))
        for compressed in (False, True)
    )


def grouped(equation, x, weight):
    assert equation == "...gd,grd->...gr"

    def flatten(dim):
        assert dim == -2
        return op("grouped", x, weight)

    return NS(flatten=flatten)


class Prefix(Tensor):
    dtype = "int32"
    shape = (Dim("(c.batch + 1)"),)

    def numel(self):
        return self.shape[0]

    def is_contiguous(self):
        return True

    def new_zeros(self, size):
        assert size == 1
        return ("start", self)

    def __getitem__(self, key):
        class Shift:
            def __sub__(_, prev):
                assert key == slice(1, None) and prev == ("prev", self)
                return Dim("n")

        if key == slice(None, -1):
            return ("prev", self)
        return Shift()


def prefixes(parts):
    (start, cu), (kind, formula) = parts
    assert start == "start" and kind == "cumsum"
    result = Tensor(f"(o.packed {cu} (fun n => {formula}))")
    result.formula = formula
    return result


packed_env = dict(torch=NS(Tensor=Tensor, int32="int32", cat=prefixes), int=(int, Dim))
packed_prefixes = load(
    packed_env, "attention/sparse_attention/dsv4_attention.py", ["_packed_prefixes"]
)["_packed_prefixes"]


def import_quantization(name, _globals, _locals, fromlist, level):
    if name == "__future__":
        return builtins.__import__(name, _globals, _locals, fromlist, level)
    assert name == "transformer_engine.pytorch.quantization"
    assert fromlist == ("FP8GlobalStateManager",) and level == 0
    return NS(FP8GlobalStateManager=NS(is_fp8_enabled=lambda: False))


def head_norm(q, eps):
    assert eps == "eps"
    return op("norm", '"head"', q)


def forward(file, owner):
    env = dict(
        __builtins__={**vars(builtins), "__import__": import_quantization},
        torch=NS(arange=Range, int32="int32", einsum=grouped),
        min=lambda a, b: Dim(f"(min {a} {b})"),
        compress=compress,
        select_indices=select,
        _sparse_attention=attend,
        _packed_prefixes=packed_prefixes,
        _compiled_q_rms_norm=head_norm,
        apply_dsa_rope=lambda x, cos, sin, cu, **kw: op("rotate", x, cos, sin, cu),
    )
    return load(env, ROOT / "attention/sparse_attention" / file, ["forward"], owner)["forward"]


def compressor(tag, width, overlap, weighted):
    module = NS(
        projected=width,
        weight_width=Dim("c.heads") if weighted else 0,
        fused_proj=partial(op, "project", f'"{tag}"'),
        ape=param(tag),
        ratio=Dim("c.ratio"),
        overlap=overlap,
        kv_norm=partial(op, "norm", f'"{tag}"'),
    )
    return partial(compressor_forward, module)


def indexer():
    module = NS(
        n_heads=Dim("c.heads"),
        head_dim=128,
        top_k=Dim("c.topK"),
        ratio=Dim("c.ratio"),
        compressor=compressor("index", 256, True, True),
        q_proj=partial(op, "project", '"indexQ"'),
    )
    return partial(indexer_forward, module)


def hidden(layout):
    x = Tensor("x")
    batch, seq = Dim("c.batch"), Dim("c.seq")
    x.shape = {
        "bshd": (batch, seq, Dim("hidden")),
        "sbhd": (seq, batch, Dim("hidden")),
        "thd": (Dim("c.tokens"), Dim("hidden")),
    }[layout]
    return x


def attention(layout, mode):
    csa = mode != "hca"

    def kv_norm(x):
        result = op("norm", '"kv"', x)
        result.shape = (*hidden("thd" if layout == "thd" else "bshd").shape[:-1], 512)
        return result

    module = NS(
        qkv_format=layout,
        hidden_size=Dim("hidden"),
        compression_ratio=Dim("c.ratio"),
        head_dim=512,
        num_heads=64,
        q_lora_rank=Dim("c.qRank"),
        rms_norm_eps="eps",
        o_groups=Dim("c.groups"),
        o_lora_rank=Dim("c.oRank"),
        sliding_window=Dim("c.window"),
        is_csa=csa,
        rope=rope,
        sinks=param("sink"),
        q_a_kv_proj=partial(op, "project", '"qkv"'),
        q_a_norm=partial(op, "norm", '"down"'),
        q_b_proj=partial(op, "project", '"up"'),
        kv_norm=kv_norm,
        compressor=compressor("main", 1024 if csa else 512, csa, False),
        indexer=indexer(),
        o_a_proj=NS(weight=param("out")),
        o_b_proj=partial(op, "project", '"out"'),
    )
    kwargs = dict(cu_seqlens_q=Prefix("cu"), max_seqlen_q=Dim("c.seq")) if layout == "thd" else {}
    result = attention_forward(
        module, hidden(layout), return_indexer_context=mode == "aux", **kwargs
    )
    if mode != "aux":
        return f"({result}, none)"
    y, ctx = result
    fields = "index_q index_k index_w indices attn_q uncompressed_kv compressed_kv sink".split()
    assert set(fields) == set(ctx)
    return f"({y}, some ⟨{', '.join(ctx[k] for k in fields)}⟩)"


def branch(pattern, result):
    lines.extend([f"  | {pattern} =>", *bindings, "    " + result])
    bindings.clear()


compressor_forward = forward("compressor.py", "Compressor")
indexer_forward = forward("indexer.py", "Indexer")
attention_forward = forward("dsv4_attention.py", "DSv4Attention")
bindings = []
lines = [
    """import SparseSpec

namespace Sparse

variable {T : Type} (o : Ops T) (c : Config)

def pyCompression (packed weighted overlap : Bool) (width : Nat) (x cu cc : T)
    (total : Nat) : T × Option T :=
  match packed, weighted with"""
]
cu, cc, total = Tensor("cu"), Tensor("cc"), Dim("total")
for packed in (False, True):
    x = hidden("thd" if packed else "bshd")
    for weighted in (False, True):
        layer = compressor("index" if weighted else "main", Dim("width"), "overlap", weighted)
        out = layer(x, cu, cc, total_comp=total)
        kv, weight = out if weighted else (out, None)
        branch(f"{render(packed)}, {render(weighted)}", f"({kv}, {optional(weight)})")

lines.append(
    """
def pyIndex (packed ctx : Bool) (x residual cu cc : T) (total : Nat) :
    T × Option (T × T × T) :=
  match packed, ctx with"""
)
for packed in (False, True):
    x = hidden("thd" if packed else "bshd")
    for ctx in (False, True):
        out = indexer()(
            x,
            Tensor("residual"),
            cu,
            cc,
            *rope(Dim("c.seq"), "gpu"),
            total_comp=total,
            max_seqlen=Dim("c.seq"),
            return_context=ctx,
        )
        result = f"({out[0]}, some ({out[1]}, {out[2]}, {out[3]}))" if ctx else f"({out}, none)"
        branch(f"{render(packed)}, {render(ctx)}", result)

lines.append(
    """
def pyAttention (layout : Layout) (mode : Mode) (x cu : T) : T × Option (Context T) :=
  match layout, mode with"""
)
for fmt in ("bshd", "sbhd", "thd"):
    for kind in ("hca", "csa", "aux"):
        branch(f".{fmt}, .{kind}", attention(fmt, kind))

x = hidden("thd")
x.shape = (Dim("lengths.sum"), Dim("hidden"))
cc, total, _ = packed_prefixes(x, Prefix("cu"), Dim("c.seq"), Dim("r"))
lines.append(
    f"""
def pyBudget (lengths : List Nat) (r : Nat) : Nat × Nat :=
  ((lengths.map (fun n => {cc.formula})).sum, {total})"""
)

Path("ExtractedSparse.lean").write_text("\n".join(lines + ["", "end Sparse", ""]))
