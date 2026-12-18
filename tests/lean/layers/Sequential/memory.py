# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe which primary outputs Sequential still references around each group call."""

import ast
from itertools import product
from pathlib import Path

from abstract import ROOT
from layers.Sequential.extract import body_of


def observe(code, linked, fused, extras):
    x, previous, y, side = object(), object(), object(), object()
    previous = x if linked else previous
    names = {previous: "old", x: "x", y: "y"}

    def visit(value):
        if isinstance(value, (tuple, list)):
            return set().union(*(visit(t) for t in value))
        return {names[value]} if value in names else set()

    def reachable():
        return set().union(*(visit(t) for t in scope.values() if not isinstance(t, dict)))

    def call(arg):
        assert arg is x and not seen
        seen.update(reachable())
        return y

    class Fuser:
        num_extra_inputs = 0

        def __call__(self, arg, *, basic_op_kwargs):
            out = call(arg)
            return (out, side) if extras else out

    scope = dict(
        x=x,
        xs=(previous, side) if extras else previous,
        OperationFuser=Fuser,
        group_idx=0,
        module_group=Fuser() if fused else call,
        group_op_kwargs=[None],
        extra_inputs=(),
        extra_outputs=[],
    )
    before, seen = reachable(), set()
    exec(code, scope)
    after = reachable()
    assert scope["x"] is y and seen <= before and after <= seen | {"y"}
    pending = after - {"y"}
    if pending:
        (stale,) = pending
        assert visit(scope["xs"]) == pending
        state = f".plain y {stale}"
    else:
        state = ".fused y" if "y" in visit(scope.get("xs")) else ".plain y 0"

    def size(tokens):
        return " + ".join(sorted(tokens)) or "0"

    return f"({size(before - seen)}, {size(seen - after)}, {state})"


HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace SeqStorage

inductive Pending
  | plain (x stale : Nat)
  | fused (x : Nat)

def transition : Pending → Bool → Nat → Nat × Nat × Pending
"""


def main():
    source = ast.parse((ROOT / "ops/sequential.py").read_text())
    cls = next(
        node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Sequential"
    )
    loop = next(node for node in body_of(cls, "forward") if isinstance(node, ast.For))
    code = compile(ast.Module(loop.body, []), "sequential.py", "exec")
    lean = HEADER
    for linked, fused in product((False, True), repeat=2):
        cases = {observe(code, linked, fused, extras) for extras in (False, True)}
        assert len(cases) == 1
        pattern = ".fused x" if linked else ".plain x old"
        lean += f"  | {pattern}, {str(fused).lower()}, y => {cases.pop()}\n"
    Path("ExtractedSequentialMemory.lean").write_text(lean + "\nend SeqStorage\n")


if __name__ == "__main__":
    main()
