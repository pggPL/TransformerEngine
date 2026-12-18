# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace live FP32 storages across the eager frequency-table calculation."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from weakref import ref

from abstract import load


class Base:
    def register_buffer(self, name, tensor):
        setattr(self, name, tensor)


class InitVector:
    dtype = "fp32"
    device = "gpu"
    requires_grad = False

    def __init__(self, bounds):
        self.shape = (len(range(*bounds)),)

    def __truediv__(self, width):
        assert width == 128
        return self

    def __rpow__(self, base):
        assert base == 10000.0
        return self

    def __rtruediv__(self, numerator):
        assert numerator == 1
        return self


def run(interleaved, limit, factor):
    live, steps = [], []

    def release():
        freed = [size for size, obj in live if obj() is None]
        if freed:
            steps[-1][2] = " + ".join(freed)
            live[:] = [(size, obj) for size, obj in live if obj() is not None]

    class Array:
        device = "gpu"
        dtype = "fp32"
        requires_grad = False

        def __init__(self, size, shape, kernel):
            release()
            self.shape = shape
            steps.append([size, kernel, "0"])
            live.append((size, ref(self)))

        def __add__(self, offset):
            assert self.shape == (32,) and isinstance(offset, int)
            return Array("seq", self.shape, "shiftTmp")

        def __imul__(self, scale):
            assert isinstance(scale, float)
            release()
            steps.append(["0", "scaleTmp", "0"])
            return self

        def view(self, *shape):
            assert shape in ((-1, 1), (32, -1))
            return self

        def size(self, axis):
            return self.shape[axis]

        def reshape(self, *shape):
            assert shape == (32, 1, 1, 128)
            return self

    def arange(*bounds, device, dtype):
        assert device == "gpu" and dtype == "fp32"
        if bounds == (0, 128, 2):
            return InitVector(bounds)
        assert bounds == (32,)
        return Array("seq", bounds, "rangeTmp")

    def outer(eq, seq, inv):
        assert eq.replace(" ", "") == "i,j->ij" and inv is layer.inv_freq
        return Array("freq", seq.shape + inv.shape, "outerTmp")

    def join(xs, dim, tmp):
        assert len(xs) == 2 and xs[0] is xs[1] and xs[0].shape == (32, 64) and dim == -1
        return Array("(2 * freq)", (32, 128), tmp)

    torch = NS(
        nn=NS(Module=Base),
        float32="fp32",
        cuda=NS(current_device=lambda: "gpu"),
        arange=arange,
        einsum=outer,
        stack=lambda xs, dim: join(xs, dim, "stackTmp"),
        cat=lambda xs, dim: join(xs, dim, "catTmp"),
        autocast=lambda **kwargs: nullcontext(),
    )
    env = dict(torch=torch, te_device_type=lambda: "cuda")
    load(env, "attention/rope.py", ["RotaryPositionEmbedding"])
    layer = env["RotaryPositionEmbedding"](
        128,
        interleaved=interleaved,
        pretrained_max_position_embeddings=limit,
        seq_len_interpolation_factor=factor,
    )
    assert layer.inv_freq.shape == (64,) and not layer.inv_freq.requires_grad
    out = layer.forward(32, 3)
    release()
    assert len(live) == 1 and live[0][1]() is out and not out.requires_grad
    return "[" + ", ".join("⟨" + ", ".join(s) + "⟩" for s in steps) + "]"


def main():
    lines = [
        "import LayerMemory",
        "open LayerMemory",
        "namespace RotaryStorage",
        "def forward (seq freq rangeTmp shiftTmp scaleTmp outerTmp catTmp stackTmp : Nat) :",
        "    Bool → Bool → List Step",
    ]
    for interleaved, scale in product([False, True], repeat=2):
        limit, factor = (32, 2) if scale else (None, None)
        trace = run(interleaved, limit, factor)
        others = [(8, 2)] if scale else [(None, 2), (32, None)]
        for limit, factor in others:
            assert run(interleaved, limit, factor) == trace
        lines.append(f"  | {str(interleaved).lower()}, {str(scale).lower()} => {trace}")
    lines.append("end RotaryStorage")
    Path("ExtractedRotaryMemory.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
