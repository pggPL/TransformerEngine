# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract sparse layer phase order and the device storage saved by autograd."""

import ast
from pathlib import Path

from abstract import ROOT


def function(file, owner, name="forward"):
    path = ROOT / "attention" / file
    body = ast.parse(path.read_text()).body
    if owner:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
    return next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)


def calls(node, key):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and ast.unparse(n.func) == key]


def order(name, body, markers):
    positions = {}
    for symbol, phase in markers.items():
        (site,) = calls(body, symbol)
        positions[phase] = site.lineno
    order = ", ".join(sorted(positions, key=positions.get))
    lines.append(f"def {name} (a b c : Step) : List Step := [{order}]")


def saved(name, body, bindings):
    (save,) = calls(body, "ctx.save_for_backward")
    terms = [bindings[tensor] for tensor in dict.fromkeys(map(ast.unparse, save.args))]
    params = " ".join(dict.fromkeys(filter(None, bindings.values())))
    expr = " + ".join(filter(None, terms)) or "0"
    lines.append(f"def {name} ({params} : Nat) := {expr}")


def sparse(file, owner, name="forward"):
    return function("sparse_attention/" + file + ".py", owner, name)


lines = ["import LayerMemory", "", "namespace SparseMemory", "open LayerMemory", ""]
comp = sparse("compressor", "Compressor")
index = sparse("indexer", "Indexer")
dsv4 = sparse("dsv4_attention", "DSv4Attention")
order("compOrder", comp, {"self.fused_proj": "a", "compress": "b", "self.kv_norm": "c"})
order("indexOrder", index, {"self.compressor": "a", "self.q_proj": "b", "select_indices": "c"})
order("dsOrder", dsv4, {"self.q_a_kv_proj": "a", "_sparse_attention": "b", "torch.einsum": "c"})

saved(
    "compSaved",
    sparse("dsa_cudnn", "_Compress"),
    dict(kv="part", score="part", ape=None, cu_seqlens=None, cu_seqlens_comp=None),
)
saved(
    "attnSaved",
    sparse("dsa_cudnn", "_SparseAttention"),
    dict(query=None, kv="both", out="output", lse="lse", sink=None, indices="ids"),
)
saved(
    "ropeSaved",
    function("rope.py", "_RoPEQTriton"),
    dict(cos="table", sin="table", cu_seqlens=None),
)

for owner, expected in (
    ("_Compress", ["grad_kv", "grad_score", "grad_ape"]),
    ("_SparseAttention", ["dq", "dkv", "d_sink"]),
):
    result = sparse("dsa_cudnn", owner, "backward").body[-1].value
    assert [
        ast.literal_eval(x.slice) for x in result.elts if isinstance(x, ast.Subscript)
    ] == expected

(call,) = calls(comp, "compress")
for tensor, operand in zip(("kv", "gate"), call.args[:2], strict=True):
    assert ast.unparse(operand) == f"{tensor}.reshape(-1, self.projected).contiguous()"
assert (
    ast.unparse(comp.body[-1].value)
    == "(compressed, parts[2]) if self.weight_width else compressed"
)
(mask,) = [n for n in comp.body if isinstance(n, ast.If) and calls(n, "compressed_kv.masked_fill")]
assert ast.unparse(mask.test) == "hidden_states.ndim == 2"
assert len(calls(index, "weights.reshape(-1, self.n_heads).contiguous")) == 1
assert (
    ast.unparse(index.body[-1].value)
    == "(indices, query, key, weights) if return_context else indices"
)
assert len(calls(dsv4, "hidden_states.transpose(0, 1).contiguous")) == 1
assert len(calls(dsv4, "result.transpose(0, 1).contiguous")) == 1
assert len(calls(dsv4, "self.indexer")) == 1
assert len(calls(dsv4, "apply_dsa_rope")) == 4
assert len(calls(index, "apply_dsa_rope")) == 2
assert len(calls(function("rope.py", None, "_dsa_triton_rope_table"), "torch.cat")) == 1
(attention,) = calls(sparse("dsa_cudnn", None, "sparse_attention"), "_SparseAttention.apply")
assert ast.unparse(attention.args[1]) == "torch.cat((uncompressed_kv, compressed_kv), dim=0)"
for site in calls(dsv4, "apply_dsa_rope"):
    inplace = any(k.arg == "allow_inplace" and ast.literal_eval(k.value) for k in site.keywords)
    assert inplace == (ast.unparse(site.args[0]) == "q")

Path("ExtractedSparseMemory.lean").write_text("\n".join(lines + ["", "end SparseMemory", ""]))
