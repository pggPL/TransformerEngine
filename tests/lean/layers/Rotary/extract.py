# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace an arbitrary position and frequency in both rotary layouts."""

from contextlib import nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Scalar(str):
    def __add__(self, x):
        return Scalar(f"({self} + {x})")

    def __mul__(self, x):
        return Scalar(f"({self} * {x})")

    def __truediv__(self, x):
        return Scalar(f"({self} / {x})")

    def __rtruediv__(self, x):
        assert x == 1
        return Scalar(f"(1 / {self})")

    def __pow__(self, x):
        return Scalar(f"({self} ^ {x})")

    def __gt__(self, x):
        trace.comparison = f"{self} > {x}"
        return trace.dynamic

    dtype = "fp32"
    device = "gpu"
    shape = ("seq", "width")

    def view(self, *shape):
        assert shape == (-1, 1)
        return self


class Layout:
    def __init__(self, freqs, interleaved, dim):
        assert dim == -1 and len(freqs) == 2 and freqs[0] == freqs[1]
        self.angle = freqs[0]
        self.interleaved = interleaved

    def view(self, *shape):
        assert self.interleaved and shape == ("seq", -1)
        return self

    def size(self, axis):
        return ("seq", "twice")[axis]

    def reshape(self, *shape):
        assert shape == ("seq", 1, 1, "twice")
        return self


def arange(*bounds, dtype, device):
    assert dtype == "fp32" and device == "gpu"
    if bounds == ("length",):
        return Scalar("pos")
    assert bounds == (0, "width", 2)
    return Scalar("(2 * j)")


def outer(eq, pos, freq):
    assert eq.replace(" ", "") == "i,j->ij"
    return pos * freq


def autocast(enabled, device_type):
    assert not enabled and device_type == "cuda"
    return nullcontext()


class Base:
    def register_buffer(self, name, value):
        setattr(self, name, value)


trace = NS()
torch = NS(
    nn=NS(Module=Base),
    cuda=NS(current_device=lambda: "gpu"),
    float32="fp32",
    arange=arange,
    einsum=outer,
    autocast=autocast,
    cat=lambda xs, dim: Layout(xs, False, dim),
    stack=lambda xs, dim: Layout(xs, True, dim),
)
env = dict(torch=torch, te_device_type=lambda: "cuda")
load(env, "attention/rope.py", ["RotaryPositionEmbedding"])
lines = [
    "import Mathlib.Analysis.SpecialFunctions.Pow.Real",
    "namespace Rotary",
    "noncomputable def angle (length limit factor pos offset width base j : ℝ) : Bool → Bool → ℝ",
]
layouts = {}
for pretrained, scale in product([False, True], repeat=2):
    branches = []
    for dynamic, interleave in product([False, True], repeat=2):
        trace.dynamic = dynamic
        trace.comparison = None
        layer = env["RotaryPositionEmbedding"](
            Scalar("width"),
            rotary_base=Scalar("base"),
            interleaved=interleave,
            seq_len_interpolation_factor=Scalar("factor") if scale else None,
            pretrained_max_position_embeddings=Scalar("limit") if pretrained else None,
        )
        out = layer.forward(Scalar("length"), Scalar("offset"))
        index = "i / 2" if out.interleaved else "i % k"
        assert layouts.setdefault(interleave, index) == index
        branches.append((trace.comparison, out.angle))
    assert branches[0] == branches[1] and branches[2] == branches[3]
    cond, static = branches[0]
    assert cond == branches[2][0]
    term = f"if {cond} then {branches[2][1]} else {static}" if cond else static
    lines.append(f"  | {str(pretrained).lower()}, {str(scale).lower()} => {term}")
lines.extend(
    [
        "def channel (k i : Nat) (interleaved : Bool) : Nat :=",
        f"  if interleaved then {layouts[True]} else {layouts[False]}",
        "end Rotary",
    ]
)
Path("ExtractedRotary.lean").write_text("\n".join(lines) + "\n")
