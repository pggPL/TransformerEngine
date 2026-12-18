# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe per-group arity checks, keyword routing and reuse after public mutations."""

import ast
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, load


class Module:
    def __init__(self, label=None):
        self._modules = {}
        self.label = label

    def add_module(self, name, child):
        self._modules[name] = child

    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        del self._modules[name]

    def __call__(self, x):
        return [*x, self.label]


class Basic(Module):
    pass


class Group:
    def __init__(self, ops):
        self._basic_ops = ops
        self.num_extra_inputs = 0

    def __call__(self, x, *, basic_op_kwargs):
        kw = basic_op_kwargs or [{} for _ in self._basic_ops]
        return x + [
            (op.label, entry.get("opt", 0)) for op, entry in zip(self._basic_ops, kw, strict=True)
        ]


def edits(cls):
    for name in (
        "update",
        "add",
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "reset",
        "attr",
        "delete",
    ):
        for warm in (False, True):
            m = cls({"a": Module(1)})
            if warm:
                assert m.forward([]) == [1]
            new = Module(2)
            if name == "update":
                m[0] = new
            elif name == "add":
                m.add_module("a", new)
            elif name == "append":
                m.append(new)
            elif name == "extend":
                m.extend([new])
            elif name == "insert":
                m.insert(0, new)
            elif name == "pop":
                m.pop(0)
            elif name == "remove":
                del m[0]
            elif name == "reset":
                m.reset_parameters()
            elif name == "attr":
                m.a = new
            elif name == "delete":
                del m.a
            children = [op.label for op in m]
            cleared = m._module_groups is None
            first = m.forward([])
            assert m.forward([]) == first
            yield f"| .{name}, {str(warm).lower()} => ({children}, {first}, {str(cleared).lower()})"


def keywords(cls):
    for name in (
        "absent",
        "objectKey",
        "index",
        "negative",
        "plain",
        "external",
        "outOfRange",
        "repeat",
        "override",
    ):
        a, b, c = Basic(1), Module(2), Basic(3)
        m = cls(a, b, a if name == "repeat" else c)
        opt = {"opt": 7}
        kw = {
            "absent": None,
            "objectKey": {a: opt},
            "index": {2: opt},
            "negative": {-1: opt},
            "plain": {1: opt},
            "external": {Basic(3): opt},
            "outOfRange": {3: opt},
            "repeat": {2: opt},
            "override": {a: opt, 0: {"opt": 8}},
        }[name]
        try:
            values = m.forward([], op_kwargs=kw)
        except (ValueError, IndexError):
            result = "none"
        else:
            (i, x), j, (k, y) = values
            assert (i, j, k) == (1, 2, 1 if name == "repeat" else 3)
            result = f"some ({x}, {y})"
        yield f"| .{name} => {result}"


def arity():
    source = ast.parse((ROOT / "ops/fuser.py").read_text())
    cls = next(n for n in source.body if getattr(n, "name", "") == "OperationFuser")
    fn = next(n for n in cls.body if getattr(n, "name", "") == "__call__")
    guard = fn.body[0]
    assert isinstance(guard, ast.If) and isinstance(guard.body[0], ast.Raise)
    code = compile(ast.Module([guard], []), "fuser.py", "exec")
    for n in range(4):
        for k in range(4):
            try:
                exec(code, dict(extra_inputs=(None,) * n, self=NS(num_extra_inputs=k)))
            except ValueError:
                assert n != k
            else:
                assert n == k
    test = guard.test
    assert isinstance(test, ast.Compare) and len(test.ops) == 1
    operands = {"len(extra_inputs)": "supplied", "self.num_extra_inputs": "needed"}
    compare = {ast.NotEq: "!=", ast.Eq: "=="}
    return (
        f"{operands[ast.unparse(test.left)]} {compare[type(test.ops[0])]} {operands[ast.unparse(test.comparators[0])]}"
    )


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    env = dict(
        torch=NS(nn=NS(Module=Module)),
        BasicOperation=Basic,
        FusibleOperation=Basic,
        OperationFuser=Group,
    )
    cls = load(env, "ops/sequential.py", ["Sequential"])["Sequential"]
    lines = [
        "import SequentialAdmissionSpec",
        "",
        "namespace TESequential",
        f"def rejected (supplied needed : Nat) : Bool := {arity()}",
        "def mutation : Edit → Bool → List Nat × List Nat × Bool",
        *edits(cls),
        "def keywords : Key → Option (Nat × Nat)",
        *keywords(cls),
        "",
        "end TESequential",
        "",
    ]
    Path("ExtractedSequentialAdmission.lean").write_text("\n".join(lines))


if __name__ == "__main__":
    emit()
