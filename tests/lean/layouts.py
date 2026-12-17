# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract only operand order and layout at the three Linear GEMMs."""
import ast
from pathlib import Path


def one(items):
    (result,) = items
    return result


def function(file, name):
    tree = ast.parse((pt / file).read_text())
    return one(f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name)


def calls(f, name):
    return [c for c in ast.walk(f) if isinstance(c, ast.Call) and ast.unparse(c.func) == name]


def keywords(call):
    return {kw.arg: kw.value for kw in call.keywords}


def product(call, operands, layout):
    a, b = [operands[ast.unparse(arg)] for arg in call.args]
    if layout not in ("TN", "NN", "NT"):
        raise ValueError(layout)
    if layout[0] == "T":
        a = f"(tr {a})"
    if layout[1] == "T":
        b = f"(tr {b})"
    return f"mm {b} {a}"


pt = Path(__file__).resolve().parents[2] / "transformer_engine" / "pytorch"
gemm = function("cpp_extensions/gemm.py", "general_gemm")
params = gemm.args.args[-len(gemm.args.defaults) :]
defaults = {arg.arg: value for arg, value in zip(params, gemm.args.defaults, strict=True)}
fwd = function("module/linear.py", "_linear_forward_impl")
bwd = function("module/linear.py", "_linear_backward_impl")
f = one(calls(fwd, "general_gemm"))
dx, dw = sorted(calls(bwd, "general_gemm"), key=lambda c: c.lineno)
opts = one(
    s.value
    for s in ast.walk(bwd)
    if isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == "wgrad_gemm_kwargs"
)
kwargs = {ast.literal_eval(k): v for k, v in zip(opts.keys, opts.values, strict=True)}
inner = one(s for s in ast.walk(bwd) if isinstance(s, ast.FunctionDef) and s.name == "wgrad_gemm")
outer = one(calls(bwd, "wgrad_gemm"))
names = {"weightmat": "w", "weight_for_dgrad": "w", "inputmat_total": "x", "grad_output": "g"}
local = {p.arg: names[ast.unparse(a)] for p, a in zip(inner.args.args, outer.args, strict=True)}
assert ast.unparse(keywords(f)["bias"]) == "bias"
assert ast.unparse(keywords(dw)[None]) == "wgrad_gemm_kwargs"
assert "layout" not in keywords(dw) and dw in calls(inner, "general_gemm")
assert ast.literal_eval(keywords(dx)["grad"]) and ast.literal_eval(kwargs["grad"])
products = (
    product(f, names, ast.literal_eval(keywords(f).get("layout", defaults["layout"]))),
    product(dx, names, ast.literal_eval(keywords(dx)["layout"])),
    product(dw, local, ast.literal_eval(kwargs["layout"])),
)
assert products == ("mm x (tr w)", "mm g w", "mm (tr g) x"), products
