# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace first-use recipe selection and the cached alignment in both wrappers."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, load


def recipe(kind, custom):
    return NS(
        custom=lambda: kind == "custom",
        quantization_alignment=custom,
        mxfp8=lambda: kind == "mx",
        nvfp4=lambda: kind == "nv",
    )


def guard(name, file):
    node = next(
        n
        for n in ast.parse((ROOT / file).read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )
    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    (test,) = [n.test for n in ast.walk(method) if isinstance(n, ast.Assert)]
    assert isinstance(test, ast.Compare) and len(test.ops) == 1
    env = {"len(m_splits)": "xs.length", "self.num_gemms": "count"}
    op = {ast.Eq: "=", ast.NotEq: "≠"}[type(test.ops[0])]
    return f"{env[ast.unparse(test.left)]} {op} {env[ast.unparse(test.comparators[0])]}"


def emit():
    env = dict(
        torch=NS(nn=NS(Module=object), autograd=NS(Function=object)),
        no_torch_dynamo=lambda: lambda f: f,
        FP8GlobalStateManager=NS(),
    )
    load(env, "quantization.py", ["get_align_size_for_quantization"])
    lines = [
        "import Padding",
        "namespace RowLayout",
        "inductive Recipe where | ordinary | mx | nv | custom",
    ]
    kinds = ("ordinary", "mx", "nv", "custom")
    symbols = {7: "given", 11: "a", 13: "b"}
    for mode, name, file in [
        ("pad", "Fp8Padding", "module/fp8_padding.py"),
        ("trim", "Fp8Unpadding", "module/fp8_unpadding.py"),
    ]:
        load(env, file, [name])
        lines.append(
            f"def {mode}Accepts (count : Nat) (xs : List Nat) : Prop := {guard(name,file)}"
        )
        lines.append(f"def {mode}Align (a _b given : Nat) : Bool → Recipe → Recipe → Nat × Nat")
        for supplied, first, second in product((False, True), kinds, kinds):
            for count in (0, 1, 7):
                layer = env[name](count, 7 if supplied else None)
                x = Tensor((0, 8), "bf16")
                choices = []
                for kind, n in [(first, 11), (second, 13)]:
                    env["FP8GlobalStateManager"].get_fp8_recipe = lambda: recipe(kind, n)
                    result = layer.forward(x, [0] * count)
                    assert (result[0] if mode == "pad" else result) is x
                    choices.append(symbols.get(layer.align_size, str(layer.align_size)))
                if count == 0:
                    canonical = choices
                assert choices == canonical
            lines.append(
                f"  | {str(supplied).lower()}, .{first}, .{second} => ({', '.join(choices)})"
            )
    lines.append("end RowLayout")
    Path("ExtractedPaddingAdmission.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()
