# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Transpose the primary and side port routing observed in Sequential.forward."""

import ast
from pathlib import Path

from abstract import ROOT
from extract import body_of


class Fuser:
    num_extra_inputs = 2

    def __call__(self, *xs, basic_op_kwargs):
        assert xs == ("x", "a", "b") and basic_op_kwargs is None
        return "y", "u", "v"


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    src = ast.parse((ROOT / "ops/sequential.py").read_text())
    cls = next(n for n in src.body if isinstance(n, ast.ClassDef) and n.name == "Sequential")
    loop = next(n for n in body_of(cls, "forward") if isinstance(n, ast.For))
    code = compile(ast.Module(loop.body, []), "sequential.py", "exec")
    scope = dict(
        OperationFuser=Fuser,
        module_group=Fuser(),
        group_idx=0,
        group_op_kwargs=[None],
        x="x",
        extra_inputs=("a", "b", "tail"),
        extra_outputs=["prior"],
    )
    exec(code, scope)
    assert scope["x"] == "y" and scope["extra_inputs"] == ("tail",)
    ys = scope["extra_outputs"]
    assert ys in (["prior", "u", "v"], ["u", "v", "prior"])
    if ys[0] == "prior":
        split, selected, rest = "s.outputs.length - p.arity ops", "drop", "take"
    else:
        split, selected, rest = "p.arity ops", "take", "drop"
    Path("ExtractedSequentialCorrectness.lean").write_text(
        f"""import Sequential

namespace TESequential

def pullStep {{A B T : Type}} (p : Children A B T) (s : State T) : Group A B → State T
  | .inr b => ⟨p.plain b s.x, s.inputs, s.outputs⟩
  | .inl ops =>
    let k := {split}
    let r := p.fused ops s.x (s.outputs.{selected} k)
    ⟨r.1, r.2 ++ s.inputs, s.outputs.{rest} k⟩

end TESequential
"""
    )


if __name__ == "__main__":
    emit()
