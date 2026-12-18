# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the DSv4 host rejections, retaining parent branches."""

import ast
import json
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load


def method(file, name, owner=None):
    nodes = ast.parse((ROOT / "attention" / file).read_text()).body
    if owner:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner)
    return next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)


def condition(n, bindings):
    key = ast.unparse(n)
    if key in bindings:
        return "(" + bindings[key] + ")"
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
        return "¬ " + condition(n.operand, bindings)
    if isinstance(n, ast.BoolOp):
        op = " ∧ " if isinstance(n.op, ast.And) else " ∨ "
        return "(" + op.join(condition(v, bindings) for v in n.values) + ")"
    if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.NotIn):
        value = bindings[ast.unparse(n.left)]
        options = ast.literal_eval(n.comparators[0])
        return "¬ (" + " ∨ ".join(f"{value} = {json.dumps(x)}" for x in options) + ")"
    if isinstance(n, ast.Call) and ast.unparse(n.func) == "any":
        (gen,) = n.args
        (loop,) = gen.generators
        assert ast.unparse(gen.elt) == "v <= 0" and not loop.ifs
        return "(" + " ∨ ".join(f"{bindings[x.id]} ≤ 0" for x in loop.iter.elts) + ")"
    raise ValueError(f"Unknown rejection predicate {key}")


def rejection(name, fn, bindings):
    parents = {x: n for n in ast.walk(fn) for x in ast.iter_child_nodes(n)}
    parts = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Raise):
            continue
        tests = []
        while parents[node] is not fn:
            guard = parents[node]
            assert isinstance(guard, ast.If)
            tests.append(("" if node in guard.body else "¬ ") + condition(guard.test, bindings))
            node = guard
        parts.append("(" + " ∧ ".join(reversed(tests)) + ")")
    assert parts
    lines.append(f"\ndef {name} (c : Request) : Prop :=\n  " + " ∨\n  ".join(parts))


file = "sparse_attention/dsv4_attention.py"
ctor = method(file, "__init__", "DSv4Attention")
fwd = method(file, "forward", "DSv4Attention")
assert [ast.unparse(n) for n in ctor.body if isinstance(n, ast.Assign)][:2] == [
    "self.num_heads = 64",
    "self.index_head_dim = 128",
]
assert "_validate_dsa_rope_width(rope_head_dim, head_dim)" in map(ast.unparse, ctor.body)
assert "packed = self.qkv_format == 'thd'" in map(ast.unparse, fwd.body)
assert "is_csa = layer_type == 'compressed_sparse_attention'" in map(ast.unparse, ctor.body)
lines = ["import SparseAdmissionSpec", "", "namespace Sparse.Admission"]
rejection(
    "ctorRejects",
    ctor,
    {
        "layer_type": "c.kind",
        "qkv_format": "c.layout",
        "head_dim != 512": "c.head ≠ 512",
        "hidden_size": "c.hidden",
        "q_lora_rank": "c.qRank",
        "sliding_window": "c.window",
        "compression_ratio": "c.ratio",
        "o_groups": "c.groups",
        "o_lora_rank": "c.outRank",
        "self.num_heads * head_dim % o_groups": "64 * c.head % c.groups ≠ 0",
        "is_csa": "c.csa",
        "index_n_heads": "c.indexHeads",
        "index_topk <= 0": "c.topK ≤ 0",
        "rope_head_dim > self.index_head_dim": "128 < c.rope",
    },
)
rejection(
    "ropeRejects",
    method("rope.py", "_validate_dsa_rope_width"),
    {
        "width < 4": "c.rope < 4",
        "width & width - 1": "(c.rope &&& (c.rope - 1)) ≠ 0",
        "head_dim is not None": "True",
        "width > head_dim": "c.head < c.rope",
    },
)
rejection(
    "packedRejects",
    method(file, "_packed_prefixes"),
    {
        "isinstance(cu_seqlens, torch.Tensor)": "c.hasCu ∧ c.cuTensor",
        "cu_seqlens.dtype != torch.int32": "¬ c.cuInt32",
        "cu_seqlens.ndim != 1": "c.cuRank ≠ 1",
        "cu_seqlens.numel() < 2": "c.batch + 1 < 2",
        "cu_seqlens.is_contiguous()": "c.cuDense",
        "cu_seqlens.device != hidden_states.device": "¬ c.cuDevice",
        "isinstance(max_seqlen, int)": "c.hasMax ∧ c.maxInt",
        "max_seqlen < ratio": "c.seq < c.ratio",
        "total_comp": "c.tokens / c.ratio ≠ 0",
    },
)
rejection(
    "forwardRejects",
    fwd,
    {
        "hidden_states.ndim != (2 if packed else 3)": "c.rank ≠ (if c.packed then 2 else 3)",
        "hidden_states.shape[-1] != self.hidden_size": "c.last ≠ c.hidden",
        "FP8GlobalStateManager.is_fp8_enabled()": "c.fp8",
        "return_indexer_context": "c.context",
        "self.is_csa": "c.csa",
        "packed": "c.packed",
        "cu_seqlens_q is not None": "c.hasCu",
        "max_seqlen_q is not None": "c.hasMax",
        "n_comp": "c.seq / c.ratio ≠ 0",
        "batch != 1": "c.batch ≠ 1",
    },
)
assert any(
    isinstance(n, ast.If)
    and ast.unparse(n.test) == "packed"
    and any(
        isinstance(q, ast.Call) and ast.unparse(q.func) == "_packed_prefixes"
        for stmt in n.body
        for q in ast.walk(stmt)
    )
    for n in fwd.body
)


class Offsets(tuple):
    dtype, device, ndim = "i32", "gpu", 1

    def is_contiguous(self):
        return True

    def numel(self):
        return len(self)

    def new_zeros(self, n):
        return (0,) * n

    def __getitem__(self, key):
        return Offsets(super().__getitem__(key))

    def __sub__(self, other):
        return Offsets(a - b for a, b in zip(self, other, strict=True))

    def __floordiv__(self, r):
        return Offsets(a // r for a in self)

    def cumsum(self, dim, dtype):
        assert dim == 0 and dtype == self.dtype
        return tuple(accumulate(self))


torch = NS(Tensor=Offsets, int32="i32", cat=lambda parts: parts[0] + parts[1])
packed = load(dict(torch=torch), "attention/" + file, ["_packed_prefixes"])["_packed_prefixes"]
assert packed(NS(shape=(3, 512), device="gpu"), Offsets((0, 1, 3)), 2, 2) == ((0, 0, 1), 1, 2)
Path("ExtractedSparseAdmission.lean").write_text(
    "\n".join(lines + ["", "end Sparse.Admission", ""])
)
