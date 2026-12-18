# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract row alignment, autograd routing and row-kernel calls."""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT, Tensor, load


class Rows(Tensor):
    def view(self, rows, width):
        assert rows == -1 and self.shape[1] == width
        return self


def size_expr(node):
    if isinstance(node, ast.BinOp):
        op = {ast.Add: "+", ast.Sub: "-", ast.FloorDiv: "/", ast.Mult: "*"}[type(node.op)]
        return f"({size_expr(node.left)} {op} {size_expr(node.right)})"
    return {"m": "m", "self.align_size": "a", "1": "1"}[ast.unparse(node)]


def alignment(file, owner):
    tree = ast.parse((ROOT / file).read_text())
    (cls,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    (fn,) = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    (values,) = (n for n in ast.walk(fn) if isinstance(n, ast.ListComp))
    (loop,) = values.generators
    assert ast.unparse(loop.target) == "m" and ast.unparse(loop.iter) == "m_splits"
    assert not loop.ifs and not loop.is_async
    return size_expr(values.elt)


def run(env, name, aligned, grad, dx, explicit):
    torch = env["torch"]
    torch.is_grad_enabled = lambda: grad
    ctx = NS()
    inputs = [0, 4, 8] if aligned else [3, 0, 5]
    sizes = [0, 4, 8] if aligned else [4, 0, 8]
    pad = name == "Fp8Padding"
    source, dest = (inputs, sizes) if pad else (sizes, inputs)
    calls = []

    def record(op, x, out, before, after):
        assert (before, after) == ((source, dest) if not calls else (dest, source))
        assert x.shape == (sum(before), 7) and out.shape == (sum(after), 7)
        assert (x.device, x.dtype) == (out.device, out.dtype)
        calls.append((op, x, out))

    env["tex"] = NS(
        fused_multi_row_padding=lambda *args: record("pad", *args),
        fused_multi_row_unpadding=lambda *args: record("trim", *args),
    )
    op = env["_" + name]
    op.apply = lambda *args: op.forward(ctx, *args)
    layer = env[name](3, 4 if explicit else None)
    inp = Rows((sum(source), 7), "bf16")
    inp.requires_grad = dx
    result = layer.forward(inp, inputs)
    assert layer.align_size == 4
    if pad:
        result, layout = result
        assert layout == sizes
    if result is inp:
        assert not calls
        return "identity", "identity" if dx and grad else "skip"
    ((fwd, original, out),) = calls
    assert original is inp and result is out
    if not grad:
        return fwd, "skip"
    delta = Rows(result.shape, "bf16")
    back, other = op.backward(ctx, delta)
    assert other is None
    if back is None:
        assert len(calls) == 1
        return fwd, "skip"
    _, (bwd, received, computed) = calls
    assert received is delta and computed is back
    return fwd, bwd


def emit():
    env = dict(
        torch=NS(
            nn=NS(Module=object),
            autograd=NS(Function=object),
            empty=lambda shape, **kw: Rows(tuple(shape), **kw),
        ),
        no_torch_dynamo=lambda: lambda f: f,
        FP8GlobalStateManager=NS(
            get_fp8_recipe=lambda: NS(custom=lambda: True, quantization_alignment=4)
        ),
    )
    load(env, "quantization.py", ["get_align_size_for_quantization"])
    lines = [
        "namespace RowLayout",
        "inductive Op where",
        "  | identity | pad | trim | skip",
        "  deriving DecidableEq",
    ]
    for file, owner, tag in [
        ("module/fp8_padding.py", "Fp8Padding", "pad"),
        ("module/fp8_unpadding.py", "Fp8Unpadding", "trim"),
    ]:
        load(env, file, [owner, "_" + owner])
        lines.append(f"def {tag}Size (a m : Nat) := {alignment(file, owner)}")
        lines.append(f"def {tag}Plan : Bool → Bool → Bool → Op × Op")
        for flags in itertools.product((False, True), repeat=3):
            fwd, bwd = run(env, owner, *flags, False)
            assert run(env, owner, *flags, True) == (fwd, bwd)
            args = ", ".join(str(x).lower() for x in flags)
            lines.append(f"  | {args} => (.{fwd}, .{bwd})")
    lines.append("end RowLayout")
    Path("ExtractedPadding.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    emit()
