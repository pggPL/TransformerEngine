# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower row allocation, view, kernel and context calls to metadata expressions."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Tensor:
    device = "gpu"
    dtype = "bf16"

    def __init__(self, rows, expr):
        self.shape = (rows, 7)
        self.expr = expr

    def view(self, rows, width):
        assert (rows, width) == (-1, 7)
        return Tensor(self.shape[0], f"(k.view {self.expr})")

    def contiguous(self):
        return Tensor(self.shape[0], f"(k.contiguous {self.expr})")


def empty(shape, dtype, device):
    rows, width = shape
    assert (width, dtype, device) == (7, "bf16", "gpu")
    count = {8: "raw", 12: "rounded"}[rows]
    return Tensor(rows, f"(k.alloc {count} width dtype dev)")


def kernel(op, x, out, before, after):
    assert x.shape[0] == sum(before) and out.shape[0] == sum(after)
    out.expr = f"(k.{op} {x.expr} {out.expr})"


def run(env, name, same, grad, dx):
    sizes = [4, 0, 8] if same else [3, 0, 5]
    pad = name == "Fp8Padding"
    x = Tensor(sum(sizes) if pad else 12, "src")
    x.requires_grad = dx
    ctx = NS()
    fn = env["_" + name]
    fn.apply = lambda *a: fn.forward(ctx, *a)
    env["torch"].is_grad_enabled = lambda: grad
    y = env[name](3, 4).forward(x, sizes)
    if pad:
        y, padded = y
        assert padded == [4, 0, 8]
    saved = "none"
    back = ".absent"
    if vars(ctx):
        assert vars(ctx) == dict(m_splits=sizes, padded_m_splits=[4, 0, 8], requires_dgrad=dx)
        saved = "some (sizes, pads, " + str(ctx.requires_dgrad).lower() + ")"
        delta, other = fn.backward(ctx, Tensor(y.shape[0], "dy"))
        assert other is None
        if delta is not None:
            back = delta.expr
    elif y is x and grad and dx:
        back = "dy"
    return f"⟨{y.expr}, {saved}, {back}⟩"


def main():
    env = dict(
        torch=NS(nn=NS(Module=object), autograd=NS(Function=object), empty=empty),
        tex=NS(
            fused_multi_row_padding=lambda *args: kernel("pad", *args),
            fused_multi_row_unpadding=lambda *args: kernel("trim", *args),
        ),
        no_torch_dynamo=lambda: lambda f: f,
    )
    lines = ["import PaddingCorrectnessSpec", "namespace RowMetadata", "open LinearMeta"]
    for owner, tag, file in [
        ("Fp8Padding", "pad", "module/fp8_padding.py"),
        ("Fp8Unpadding", "trim", "module/fp8_unpadding.py"),
    ]:
        load(env, file, [owner, "_" + owner])
        lines.append(f"def {tag} (k : Children) (sizes pads : List Nat) (width dev : Nat)")
        lines.append("    (dtype : DType) (src dy : Slot) : Bool → Bool → Bool → Report :=")
        lines.append("  let raw := sizes.sum")
        lines.append("  let rounded := pads.sum")
        lines.append("  fun same grad dx => match same, grad, dx with")
        for flags in product([False, True], repeat=3):
            args = ", ".join(str(x).lower() for x in flags)
            lines.append(f"  | {args} => {run(env, owner, *flags)}")
    lines.append("end RowMetadata")
    Path("ExtractedPaddingCorrectness.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
