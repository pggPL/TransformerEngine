# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the eager fuser operations to calls on metadata primitives."""

import ast
from pathlib import Path

from abstract import ROOT, load
from extract import classes, trace
from symbolic import explore, render


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    ops = classes()
    register = load({}, "ops/op.py", ["_register_compile_ops"], "FusibleOperation")
    defaults = {}
    for cls in ast.parse((ROOT / "ops/op.py").read_text()).body:
        if isinstance(cls, ast.ClassDef) and cls.name in ("FusibleOperation", "BasicOperation"):
            for stmt in cls.body:
                if isinstance(stmt, ast.AnnAssign) and ast.unparse(stmt.target) in (
                    "fwd_args_type",
                    "bwd_args_type",
                ):
                    defaults[ast.unparse(stmt.target)] = ast.literal_eval(stmt.value)
    assert len(defaults) == 2
    lines = [
        "import ShapeOpsCorrectnessSpec",
        "",
        "namespace ShapeMeta",
        "open ShapeOps",
        "",
        "def extracted (o : Primitives) (c : Config) (a : Arguments) : Op → Observation",
    ]
    for op, cls in ops.items():
        for field, value in defaults.items():
            setattr(cls.__base__, field, value)
        register["_register_compile_ops"].__get__(None, cls)()
        assert cls.compile_ops == (None, None)
        terms, count = explore(("grad", "inPlace", "consumed"), lambda flags: trace(ops, op, flags))
        print("Metadata", cls.__name__, count, "paths")
        lines.append(f"| .{op} => ⟨" + ",\n    ".join(map(render, terms)) + "⟩")
    Path("ExtractedShapeOpsCorrectness.lean").write_text("\n".join(lines) + "\n\nend ShapeMeta\n")


if __name__ == "__main__":
    emit()
