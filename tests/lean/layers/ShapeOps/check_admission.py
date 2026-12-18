# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Check public single-operation calls and the variadic reshape convention."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load
from extract import classes
from symbolic import explore, render


def arity():
    source = ast.parse((ROOT / "ops/fuser.py").read_text())
    cls = next(n for n in source.body if getattr(n, "name", "") == "OperationFuser")
    method = next(n for n in cls.body if getattr(n, "name", "") == "__call__")
    guard = method.body[0]
    assert isinstance(guard, ast.If) and isinstance(guard.body[0], ast.Raise)
    test = guard.test
    assert isinstance(test, ast.Compare) and len(test.ops) == 1
    operands = {"self.num_extra_inputs": "required", "len(extra_inputs)": "provided"}
    compare = {ast.NotEq: "!=", ast.Eq: "==", ast.Gt: ">", ast.Lt: "<"}
    return (
        f"{operands[ast.unparse(test.left)]} {compare[type(test.ops[0])]} {operands[ast.unparse(test.comparators[0])]}"
    )


def entry(ops):
    def fuser(group):
        (op,) = group

        def apply(x, *extra, basic_op_kwargs):
            assert x == "x" and extra == ("a", "b") and basic_op_kwargs == [{"field": 7}]
            return op

        return apply

    def resolve(name, *args):
        if name == "__future__":
            return __import__(name)
        assert name == "fuser"
        return NS(OperationFuser=fuser)

    env = {"__builtins__": {"__import__": resolve}}
    method = load(env, "ops/op.py", ["forward"], "BasicOperation")["forward"]
    lines = ["def required : Op → Nat"]
    for name, cls in ops.items():
        op = cls([1]) if name == "reshape" else cls()
        assert method(op, "x", "a", "b", field=7) is op
        lines.append(f"| .{name} => {op.num_extra_inputs}")
    return lines


class Tensor:
    def __init__(self, shape):
        self.shape = shape

    def size(self):
        return self.shape

    def reshape(self, *shape):
        if not shape:
            raise TypeError("no reshape argument")
        return Tensor(tuple(shape[0]) if isinstance(shape[0], tuple) else shape)


def reshape(cls, flags):
    source = () if flags["scalarIn"] else (1, 1)
    target = () if flags["scalarOut"] else (1,)
    ctx = NS(requires_grad=bool(flags["grad"]))
    op = cls(iter(target))
    try:
        out = op.op_forward(ctx, Tensor(source), None, None)
        assert out.shape == target
        if ctx.requires_grad:
            dx, params = op.op_backward(ctx, out)
            assert not params and dx.shape == source
    except TypeError as e:
        if e.args != ("no reshape argument",):
            raise
        return ("false",)
    return ("true",)


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    ops = classes()
    (term,), _ = explore(("scalarIn", "scalarOut", "grad"), lambda f: reshape(ops["reshape"], f))
    lines = [
        "import ShapeOps",
        "",
        "namespace ShapePublic",
        "open ShapeOps",
        f"def rejected (provided required : Nat) : Bool := {arity()}",
        *entry(ops),
        "def argsPresent (scalarIn scalarOut grad : Bool) : Bool :=",
        "  " + render(term).replace("c.", ""),
        "",
        "end ShapePublic",
        "",
    ]
    Path("ExtractedShapeOpsAdmission.lean").write_text("\n".join(lines))


if __name__ == "__main__":
    emit()
