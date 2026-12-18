# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Read the public width calculation and requirements on inferred dimensions."""

import ast
from pathlib import Path

from abstract import ROOT


def value(node):
    if isinstance(node, ast.BinOp):
        op = {ast.Mult: "*", ast.Div: "/"}[type(node.op)]
        return f"({value(node.left)} {op} {value(node.right)})"
    if isinstance(node, ast.Compare):
        op = {ast.Lt: "<", ast.LtE: "≤", ast.Gt: ">"}[type(node.ops[0])]
        (other,) = node.comparators
        return f"{value(node.left)} {op} {value(other)}"
    if isinstance(node, ast.Call):
        assert ast.unparse(node.func) == "int" and len(node.args) == 1
        return f"⌊{value(node.args[0])}⌋₊"
    return {"dim": "(dim : ℝ)", "rotary_percent": "pct", "1.0": "1"}[ast.unparse(node)]


def inferred(nodes):
    tests = []
    for n in nodes:
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute):
            continue
        if n.func.attr in ("view", "reshape") and any(ast.unparse(x) == "-1" for x in n.args):
            assert len(n.args) == 2
            (fixed,) = [x for x in n.args if ast.unparse(x) != "-1"]
            known = {"freqs.shape[0]": "seq", "1": "1"}[ast.unparse(fixed)]
            tests.append("0 < " + known)
    return " ∧ ".join(tests) or "True"


def main():
    root = ast.parse((ROOT / "attention/rope.py").read_text())
    cls = next(
        n for n in root.body if isinstance(n, ast.ClassDef) and n.name == "RotaryPositionEmbedding"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    ctor = methods["__init__"]
    (guard,) = [n for n in ctor.body if isinstance(n, ast.If)]
    (body,) = guard.body
    assert ast.unparse(body.targets[0]) == "dim" and not guard.orelse
    (arange,) = [
        n
        for n in ast.walk(ctor)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.arange"
    ]
    start, stop, step = arange.args
    assert ast.unparse(stop) == "dim" and ast.literal_eval(start) == 0
    stride = ast.literal_eval(step)
    (layout,) = [n for n in methods["forward"].body if isinstance(n, ast.If)]
    assert ast.unparse(layout.test) == "not self.interleaved"
    direct, stack = [
        inferred(ast.walk(ast.Module(nodes, []))) for nodes in (layout.body, layout.orelse)
    ]
    lines = [
        "import RotaryCorrectness",
        "namespace Rotary",
        "noncomputable def effective (dim : Nat) (pct : ℝ) : Nat :=",
        f"  if {value(guard.test)} then {value(body.value)} else dim",
        f"def frequencies (width : Nat) := (width + {stride} - 1) / {stride}",
        "def viewAccepts (seq : Nat) (interleaved : Bool) : Prop :=",
        f"  if interleaved then {stack} else {direct}",
        "end Rotary",
    ]
    Path("ExtractedRotaryAdmission.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
