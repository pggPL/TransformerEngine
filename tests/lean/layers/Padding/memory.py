# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract unique row allocations, views and contiguous copies."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from extract import Rows, alignment


class Gradient(Rows):
    def contiguous(self):
        if not self.strided:
            return self
        self.events.append(f"⟨{self.size_tag}, 0, 0⟩")
        return Rows(self.shape, self.dtype)


def run(env, name, same, grad, dx, strided):
    pad = name == "Fp8Padding"
    source, target = ("x", "y") if pad else ("y", "x")
    sizes = [4, 0, 8] if same else [3, 0, 5]
    rows = {sum(sizes): "x", 12: "y"}
    events = []
    calls = []

    def allocate(shape, **kwargs):
        assert not same and shape[1] == 7
        events.append(f"⟨{rows[shape[0]]}, 0, 0⟩")
        return Rows(tuple(shape), **kwargs)

    def kernel(scratch, x, out, before, after):
        assert (x.shape, out.shape) == ((sum(before), 7), (sum(after), 7))
        events.append(f"⟨0, {scratch}, 0⟩")
        calls.append((x, out))

    env["torch"].empty = allocate
    env["torch"].is_grad_enabled = lambda: grad
    env["tex"] = NS(
        fused_multi_row_padding=lambda *args: kernel("padTmp", *args),
        fused_multi_row_unpadding=lambda *args: kernel("trimTmp", *args),
    )
    ctx = NS()
    op = env["_" + name]
    op.apply = lambda *args: op.forward(ctx, *args)
    x = Rows((sum(sizes) if pad else 12, 7), "bf16")
    x.requires_grad = dx
    out = env[name](3, 4).forward(x, sizes)
    if pad:
        out, _ = out
    assert (out is x) == same
    assert not calls if same else calls == [(x, out)]
    assert set(vars(ctx)) <= {"m_splits", "padded_m_splits", "requires_dgrad"}
    forward = events[:]
    events.clear()
    if grad and not same:
        dy = Gradient(out.shape, "bf16")
        dy.strided, dy.size_tag, dy.events = strided, target, events
        back, other = op.backward(ctx, dy)
        assert other is None and (back is None) == (not dx)
        if dx:
            arg, result = calls[-1]
            assert back is result and rows[result.shape[0]] == source
            if arg is not dy:
                events.append(f"⟨0, 0, {target}⟩")
    return tuple("[" + ", ".join(xs) + "]" for xs in (forward, events))


def main():
    env = dict(
        torch=NS(nn=NS(Module=object), autograd=NS(Function=object)),
        no_torch_dynamo=lambda: lambda f: f,
    )
    lines = ["import LayerMemory", "open LayerMemory", "namespace PaddingStorage"]
    for pad, owner, tag in [
        (True, "Fp8Padding", "pad"),
        (False, "Fp8Unpadding", "trim"),
    ]:
        file = f"module/fp8_{'padding' if pad else 'unpadding'}.py"
        load(env, file, [owner, "_" + owner])
        lines.append(f"def {tag}Rows (a m : Nat) := {alignment(file, owner)}")
        lines.append(f"def {tag}Trace (x y padTmp trimTmp : Nat) :")
        lines.append("    Bool → Bool → Bool → List Step × List Step")
        for same, active, strided in product([False, True], repeat=3):
            fwd, bwd = run(env, owner, same, True, active, strided)
            if not active:
                for dx in (False, True):
                    assert run(env, owner, same, False, dx, strided) == (fwd, bwd)
            args = ", ".join(str(x).lower() for x in (same, active, strided))
            lines.append(f"  | {args} => ({fwd}, {bwd})")
    lines.append("end PaddingStorage")
    Path("ExtractedPaddingMemory.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
