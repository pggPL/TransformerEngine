# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower cuDNN wrapper checks on metadata, packed prefixes and projected shapes."""

import ast
from pathlib import Path

from abstract import ROOT


def methods(nodes):
    return {f.name: f for f in nodes if isinstance(f, (ast.FunctionDef, ast.ClassDef))}


source = ROOT / "attention/sparse_attention/dsa_cudnn.py"
functions = methods(ast.parse(source.read_text()).body)
lines = ["import SparseBoundarySpec", "", "namespace Sparse.Boundary"]


def prop(node, lookup):
    source = ast.unparse(node)
    if source in lookup:
        return "(" + lookup[source] + ")"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "¬ " + prop(node.operand, lookup)
    if isinstance(node, ast.BoolOp):
        op = {ast.Or: " ∨ ", ast.And: " ∧ "}[type(node.op)]
        return "(" + op.join(prop(x, lookup) for x in node.values) + ")"
    raise ValueError(f"Unknown condition {source}")


def common():
    hw, all_tensors, bf, fp, offsets, equal = functions["_validate_tensors"].body[1:]
    capability = hw.test.values[1]
    assert ast.unparse(capability.left) == "torch.cuda.get_device_capability(reference.device)"
    assert isinstance(capability.ops[0], ast.NotIn)
    pairs = ast.literal_eval(capability.comparators[0])
    support = " ∨ ".join(f"(c.major = {m} ∧ c.minor = {n})" for m, n in pairs)
    tests = [
        prop(hw.test, {"reference.is_cuda": "c.cuda", ast.unparse(capability): f"¬ ({support})"})
    ]
    assert ast.unparse(all_tensors.iter) == "(reference, *bf16, *fp32, cu_seqlens, cu_seqlens_comp)"
    assert ast.unparse(offsets.iter) == "(cu_seqlens, cu_seqlens_comp)"
    loc = prop(
        all_tensors.body[0].test,
        {
            "tensor.device != reference.device": "t.device ≠ x.device",
            "tensor.is_contiguous()": "t.dense",
        },
    )
    tests.append(f"(∃ t ∈ x :: (bf ++ fp ++ [c.cu,c.cc]), {loc})")
    for guard, values, bind in [(bf, "(reference, *bf16)", "x :: bf"), (fp, "fp32", "fp")]:
        assert ast.unparse(guard.test.func) == "any"
        (gen,) = guard.test.args
        (loop,) = gen.generators
        assert ast.unparse(loop.iter) == values and not loop.ifs
        check = prop(
            gen.elt,
            {
                "t.dtype != torch.bfloat16": "t.dtype ≠ .bf16",
                "t.dtype != torch.float32": "t.dtype ≠ .fp32",
            },
        )
        tests.append(f"(∃ t ∈ {bind}, {check})")
    prefix = prop(
        offsets.body[0].test,
        {
            "offsets.dtype != torch.int32": "t.dtype ≠ .i32",
            "offsets.ndim != 1": "t.shape.length ≠ 1",
            "offsets.numel() < 2": "t.shape.prod < 2",
        },
    )
    tests.append(f"(∃ t ∈ [c.cu,c.cc], {prefix})")
    tests.append(
        prop(equal.test, {"cu_seqlens.shape != cu_seqlens_comp.shape": "c.cu.shape ≠ c.cc.shape"})
    )
    for guard in (hw, all_tensors.body[0], bf, fp, offsets.body[0], equal):
        assert isinstance(guard.body[0], ast.Raise) and not guard.orelse
    lines.append(
        "\ndef rejects (c : Context) (x : Tensor) (bf fp : List Tensor) : Prop :=\n  "
        + " ∨\n  ".join(tests)
    )


def guards(fn, lookup):
    parents = {child: parent for parent in ast.walk(fn) for child in ast.iter_child_nodes(parent)}
    for stmt in ast.walk(fn):
        if not isinstance(stmt, ast.Raise):
            continue
        tests = []
        while parents[stmt] is not fn:
            guard = parents[stmt]
            assert isinstance(guard, ast.If)
            tests.append(("" if stmt in guard.body else "¬ ") + prop(guard.test, lookup))
            stmt = guard
        yield "(" + " ∧ ".join(reversed(tests)) + ")"


def wrapper(name, args, fn, lookup, extra=None):
    calls = [
        node
        for node in fn.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "_validate_tensors"
    ]
    (call,) = calls
    assert (
        ast.unparse(call.value.args[3]) == "cu_seqlens"
        and ast.unparse(call.value.args[4]) == "cu_seqlens_comp"
    )

    def bind(n):
        if isinstance(n, ast.Tuple):
            return "[" + ", ".join(bind(i) for i in n.elts) + "]"
        return lookup[n.id]

    inputs = " ".join(bind(arg) for arg in call.value.args[:3])
    failures = [f"rejects c {inputs}", *guards(fn, lookup)]
    if extra:
        failures.extend(guards(extra, lookup))
    lines.append(f"\ndef {name} (c : Context) {args} : Prop :=\n  " + " ∨\n  ".join(failures))


common()
forward = methods(functions["_Compress"].body)["forward"]
assert "coff = 2 if overlap else 1" in map(ast.unparse, forward.body)
wrapper(
    "compress",
    "(kv score ape : Tensor) (r : Nat) (o : Bool)",
    functions["compress"],
    {
        "kv": "kv",
        "score": "score",
        "ape": "ape",
        "ratio <= 0": "r ≤ 0",
        "total_comp < 0": "False",
        "kv.ndim != 2": "kv.shape.length ≠ 2",
        "score.shape != kv.shape": "score.shape ≠ kv.shape",
        "ape.shape != (ratio, kv.shape[-1])": "ape.shape ≠ [r,kv.last]",
        "kv.shape[-1] % coff": "kv.last % (if o then 2 else 1) ≠ 0",
    },
    forward,
)
wrapper(
    "select",
    "(q key w : Tensor) (r k seq cap : Nat)",
    functions["select_indices"],
    {
        "query": "q",
        "compressed_key": "key",
        "weights": "w",
        "query.ndim != 3": "q.shape.length ≠ 3",
        "query.shape[1] not in (32, 64)": "¬ (q.axis 1 = 32 ∨ q.axis 1 = 64)",
        "query.shape[2] != 128": "q.axis 2 ≠ 128",
        "compressed_key.ndim != 2": "key.shape.length ≠ 2",
        "compressed_key.shape[1] != 128": "key.axis 1 ≠ 128",
        "weights.shape != query.shape[:2]": "w.shape ≠ q.shape.take 2",
        "ratio <= 0": "r ≤ 0",
        "top_k <= 0": "k ≤ 0",
        "max_seqlen <= 0": "seq ≤ 0",
        "max_compressed_seqlen <= 0": "cap ≤ 0",
    },
)
wrapper(
    "attend",
    "(q kv block sink : Tensor) (indices : Option Tensor) (r window : Nat) (bound : Option Int)",
    functions["sparse_attention"],
    {
        "query": "q",
        "uncompressed_kv": "kv",
        "compressed_kv": "block",
        "sink": "sink",
        "query.ndim != 3": "q.shape.length ≠ 3",
        "query.shape[1] != 64": "q.axis 1 ≠ 64",
        "query.shape[-1] not in (512, 576)": "¬ (q.last = 512 ∨ q.last = 576)",
        "uncompressed_kv.ndim != 2": "kv.shape.length ≠ 2",
        "compressed_kv.ndim != 2": "block.shape.length ≠ 2",
        "uncompressed_kv.shape[-1] != query.shape[-1]": "kv.last ≠ q.last",
        "compressed_kv.shape[-1] != query.shape[-1]": "block.last ≠ q.last",
        "uncompressed_kv.shape[0] != query.shape[0]": "kv.rows ≠ q.rows",
        "sink.shape != (query.shape[1],)": "sink.shape ≠ [q.axis 1]",
        "window_size <= 0": "window ≤ 0",
        "ratio <= 0": "r ≤ 0",
        "indices is None": "indices = none",
        "indices is not None": "indices ≠ none",
        "max_compressed_seqlen is None": "bound = none",
        "max_compressed_seqlen < 0": "bound.getD 0 < 0",
        "indices.dtype != torch.int32": "(indices.getD q).dtype ≠ .i32",
        "indices.device != query.device": "(indices.getD q).device ≠ q.device",
        "indices.ndim != 2": "(indices.getD q).shape.length ≠ 2",
        "indices.shape[0] != total_q": "(indices.getD q).rows ≠ q.rows",
    },
    functions["_prepare_sparse_kv_indices"],
)
Path("ExtractedSparseBoundary.lean").write_text("\n".join(lines + ["", "end Sparse.Boundary", ""]))
