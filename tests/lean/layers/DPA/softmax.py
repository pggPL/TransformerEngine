# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace the four softmax op registrations, saved output and overwrite guard."""

from __future__ import annotations

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import ROOT
from metadata import compress

SOURCE = "attention/dot_product_attention/softmax.py"
KINDS = {
    "plain": "scaled_softmax",
    "masked": "scaled_masked_softmax",
    "upper": "scaled_upper_triang_masked_softmax",
    "aligned": "scaled_aligned_causal_masked_softmax",
}


class Tensor(str):
    pass


class Subclass(Tensor):
    pass


def register(namespace, *, mutates_args):
    domain, name = namespace.split("::")
    assert domain == "te_softmax" and not mutates_args

    def decorate(fn):
        setattr(ops, name, fn)
        fn.register_fake = lambda fake: setattr(fn, "fake", fake)

        def autograd(back, setup_context):
            fn.back = back
            fn.setup = setup_context

        fn.register_autograd = autograd
        return fn

    return decorate


def native(kind, backward):
    if backward:

        def run(g, y, scale, *, overwrite_output_grads):
            return f"p.bwd .{kind} {g} ({y}) {scale} {str(overwrite_output_grads).lower()}"

    else:

        def run(x, *args):
            *mask, scale = args
            assert len(mask) <= 1
            return f"p.fwd .{kind} {x} " + (f"(some {mask[0]})" if mask else "none") + f" {scale}"

    return run


def empty_like(t, *, memory_format="preserve"):
    assert memory_format in ("preserve", "dense")
    return f"p.emptyLike {t} {str(memory_format == 'dense').lower()}"


ops = NS()
tex = NS()
torch = NS(
    library=NS(custom_op=register),
    ops=NS(te_softmax=ops),
    compiler=NS(),
    Tensor=Tensor,
    empty_like=empty_like,
    contiguous_format="dense",
)


def load():
    for kind, prefix in KINDS.items():
        setattr(tex, prefix + "_forward", native(kind, False))
        setattr(tex, prefix + "_backward", native(kind, True))
    tree = ast.parse((ROOT / SOURCE).read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and (n.name == "_softmax_backward" or n.name.startswith(("_scaled_", "scaled_")))
        or isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func).endswith(".register_autograd")
    ]
    exec(compile(ast.Module(nodes, []), SOURCE, "exec"), globals().copy())
    assert set(vars(ops)) == {f"{p}_{side}" for p in KINDS.values() for side in ("fwd", "bwd")}


def trace(kind, overwrite, compiled, grad, dy_base, y_base):
    torch.compiler.is_compiling = lambda: compiled
    torch.is_grad_enabled = lambda: grad
    fwd = getattr(ops, KINDS[kind] + "_fwd")
    bwd = getattr(ops, KINDS[kind] + "_bwd")
    args = ("x", *(["mask"] if kind == "masked" else []), "scale", overwrite)
    y = (Tensor if y_base else Subclass)(fwd(*args))
    dy = (Tensor if dy_base else Subclass)("dy")
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved_tensors", xs)
    fwd.setup(ctx, args, y)
    dx, *other = fwd.back(ctx, dy)
    assert other == [None] * (len(args) - 1)
    fake = fwd.fake(*args)
    return f"({y}, {dx})", f"({fake}, {bwd.fake(dy, fake, 'scale')})"


def main():
    load()
    axes = [(k, (False, True)) for k in ("overwrite", "compiled", "grad", "dyBase", "yBase")]
    rows = [[], []]
    for kind in KINDS:
        pairs = [trace(kind, *bits) for bits in product((False, True), repeat=5)]
        for column, terms in zip(rows, zip(*pairs, strict=True), strict=True):
            column.append(f"  | .{kind} => {compress(terms, axes)}")
    text = "import SoftmaxSpec\nnamespace Softmax\n"
    for name, lines in zip(("real", "fake"), rows, strict=True):
        args = (
            "(x mask scale dy : T) (c : Flags)"
            if name == "real"
            else "(x _mask _scale dy : T) (_c : Flags)"
        )
        text += f"def {name} {{T : Type}} (p : Ops T) {args} : Kind → T × T\n"
        text += "\n".join(lines) + "\n"
    Path("ExtractedSoftmax.lean").write_text(text + "end Softmax\n")


if __name__ == "__main__":
    main()
