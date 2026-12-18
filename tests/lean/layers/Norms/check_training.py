# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract normalization rank guards and check request masks against registered metadata."""

import ast
from itertools import product
from pathlib import Path

from abstract import F
from layers.Norms.check_admission import construction, invoke, public
from layers.Norms.correctness import setup
from layers.Norms.fuser import context
from layers.Norms.fuser_proof import method
from layers.Norms.fuser_proof_ops import Dim, Plain, Packed, observe


def lower(node):
    if isinstance(node, ast.Name):
        return {"input_dims": "x", "weight_dims": "w"}[node.id]
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "len":
        [xs] = node.args
        return lower(xs) + ".length"
    if isinstance(node, ast.Subscript):
        s = node.slice
        assert s.upper is s.step is None and isinstance(s.lower.op, ast.USub)
        return f"(suffix {lower(node.value)} {lower(s.lower.operand)})"
    if isinstance(node, ast.BoolOp):
        op = {ast.Or: " || ", ast.And: " && "}[type(node.op)]
        return op.join(map(lower, node.values))
    if isinstance(node, ast.Compare):
        [op], [right] = node.ops, node.comparators
        token = {ast.Lt: "<", ast.NotEq: "!=", ast.Eq: "==", ast.Gt: ">"}[type(op)]
        return f"({lower(node.left)} {token} {lower(right)})"
    raise ValueError(ast.dump(node))


def shape_guard(name, file):
    fn = method(f"ops/basic/{file}.py", name, "pack_forward_args")
    [guard] = [n for n in fn.body if isinstance(n, ast.If) and "weight_dims" in ast.unparse(n.test)]
    assert isinstance(guard.body[0], ast.Raise) and not guard.orelse
    [w, x] = fn.body[fn.body.index(guard) - 2 : fn.body.index(guard)]
    assert ast.unparse(w) == "weight_dims = tuple(self.weight.size())"
    assert ast.unparse(x) == "input_dims = tuple(input_.size())"
    return lower(guard.test)


def combined(env, cls, shape, hidden, sequence, multi, bits):
    kwargs = {"device": "meta" if bits["metaDevice"] else "cuda"}
    if shape:
        kwargs["normalized_shape"] = (5, 7) if multi else (7,)
    if hidden:
        kwargs["hidden_size"] = 7
    if sequence:
        kwargs["sequence_parallel"] = True
    context(env, False, bits["compile"])
    env.update(payloads=[], fake=False)
    try:
        op = cls(**kwargs)
    except (RuntimeError, TypeError):
        return "constructor"
    if bits["reset"]:
        op.reset_parameters()
        op.params = {k: getattr(op, k) for k in op.params}
    width = 9 if bits["mismatch"] else 7
    dims = (2, 3, 5, width) if multi else (2, 3, width)
    x = (Packed if bits["quantized"] else Plain)(dims, F)
    try:
        y = op.forward(x, *([x] if bits["extra"] else []), **({"kw": 1} if bits["keyword"] else {}))
    except (RuntimeError, ValueError):
        return "forward"
    assert y.shape == dims and y.dtype == F
    for p in op.parameters():
        assert p.shape == dims[2:] and getattr(p, "sequence_parallel", None) == (
            True if sequence else None
        )
    return "accepted"


def admission(name, file):
    env = public(name, file)
    fields = "metaDevice reset extra keyword compile quantized mismatch".split()
    calls = [
        dict(zip(fields, values, strict=True), strided=False)
        for values in product((False, True), repeat=len(fields))
    ]
    for wrapper in (False, True):
        cls = env["wrapper" if wrapper else "basic"]
        allowed = [invoke(env, cls, bits) == "true" for bits in calls]
        for shape, hidden, sequence, multi in product((False, True), repeat=4):
            if hidden and multi:
                continue
            args = dict(
                wrapper=wrapper,
                shape=shape,
                hidden=hidden,
                dtype=False,
                paramsDtype=False,
                sequence=sequence,
            )
            valid = construction(env, args) == "true"
            for bits, ok in zip(calls, allowed, strict=True):
                result = combined(env, cls, shape, hidden, sequence, multi, bits)
                assert result == ("constructor" if not valid else "accepted" if ok else "forward")


def check(name, file):
    admission(name, file)
    env = setup(name, file)
    layer = name == "LayerNorm"
    rows = {}
    for path in ("eager", "real", "fake", "realFwd", "fakeFwd", "realBwd", "fakeBwd", "fallback"):
        for multi, amp, iq, gq, enabled, inp, weight, bias, zero, wrapper in product(
            (False, True), repeat=10
        ):
            if bias and not layer:
                continue
            train = enabled and (inp or weight or bias)
            bits = dict(train=train, amp=amp, inputQ=iq, gradQ=gq)
            inner = (Dim("d.n"), Dim("d.g")) if multi else (Dim("d.n"),)
            shape = (Dim("d.s"), Dim("d.k"), *inner)
            cls = env[name if wrapper else "basic"]
            op = cls(inner, dtype=F, zero_centered_gamma=zero)
            op.weight.requires_grad_(weight)
            if layer:
                op.bias.requires_grad_(bias)
            key = path, multi, amp, iq, gq, train
            if key not in rows:
                rows[key] = observe(env, cls(inner, dtype=F), path, bits, shape, F)
            result = observe(env, op, path, bits, shape, F, (enabled, inp))
            assert rows[key] == result
    return shape_guard(name, file)


if __name__ == "__main__":
    [guard] = {
        check(name, file) for name, file in (("LayerNorm", "layer_norm"), ("RMSNorm", "rmsnorm"))
    }
    Path("ExtractedNormsTraining.lean").write_text(
        f"""-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormTraining

def suffix (xs : List Nat) (k : Nat) :=
  if k == 0 then xs else xs.drop (xs.length - k)

def mismatch (x w : List Nat) : Bool :=
  {guard}

end NormTraining
"""
    )
