# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Lower the constructor and forward to calls on child metadata."""

from contextlib import nullcontext
from itertools import product
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load


class Buffer:
    dtype = "fp32"
    device = "gpu"

    def __init__(self, shape, term):
        self.shape = shape
        self.term = term

    def scalar(self, other):
        assert isinstance(other, (int, float))
        return Buffer(self.shape, f"(k.scalar {self.term})")

    __add__ = __rpow__ = __truediv__ = __rtruediv__ = __imul__ = scalar

    def size(self, axis):
        return self.shape[axis]

    def view(self, *shape):
        if -1 not in shape:
            assert prod(shape) == prod(self.shape)
            dims = ", ".join({1: "1", 32: "n", 128: "2 * h"}[s] for s in shape)
            return Buffer(shape, f"(k.view {self.term} [{dims}])")
        actual, term = {
            ((32, 64), (-1, 1)): ((2048, 1), "[n * h, 1]"),
            ((2048, 1, 2), (32, -1)): ((32, 128), "[n, 2 * h]"),
        }[self.shape, shape]
        return Buffer(actual, f"(k.view {self.term} {term})")

    reshape = view


def arange(*bounds, dtype, device):
    assert (dtype, device) == ("fp32", "gpu")
    var = {(0, 128, 2): "h", (32,): "n"}[bounds]
    return Buffer((len(range(*bounds)),), f"(k.range {var} d)")


def outer(eq, x, f):
    assert eq.replace(" ", "") == "i,j->ij" and x.shape == (32,) and f.shape == (64,)
    return Buffer(x.shape + f.shape, f"(k.outer {x.term} {f.term})")


def join(op, xs, dim):
    a, b = xs
    assert a.term == b.term and dim == -1
    shape = a.shape + (2,) if op == "stack" else (*a.shape[:-1], 2 * a.shape[-1])
    return Buffer(shape, f"(k.{op} {a.term} {b.term})")


class Base:
    def register_buffer(self, name, value):
        assert name == "inv_freq" and value.shape == (64,)
        self.init_term = value.term
        self.inv_freq = Buffer(value.shape, "inv")


def main():
    env = dict(
        te_device_type=lambda: "cuda",
        torch=NS(
            nn=NS(Module=Base),
            cuda=NS(current_device=lambda: "gpu"),
            float32="fp32",
            arange=arange,
            einsum=outer,
            cat=lambda xs, dim: join("cat", xs, dim),
            stack=lambda xs, dim: join("stack", xs, dim),
            autocast=lambda **kwargs: nullcontext(),
        ),
    )
    load(env, "attention/rope.py", ["RotaryPositionEmbedding"])
    terms = {}
    for interleaved, limit, factor in product([False, True], [None, 8, 32], [None, 2]):
        layer = env["RotaryPositionEmbedding"](
            128,
            interleaved=interleaved,
            pretrained_max_position_embeddings=limit,
            seq_len_interpolation_factor=factor,
        )
        out = layer.forward(32, 7)
        key = (interleaved, limit is not None and factor is not None)
        assert terms.setdefault(key, out.term) == out.term
    lines = [
        "import RotaryCorrectnessSpec",
        "namespace RotaryMetadata",
        "def python (k : Children) (n h d : Nat) (interleaved scaled : Bool) : Tensor × Tensor :=",
        f"  let inv := {layer.init_term}",
        "  (inv, match interleaved, scaled with",
    ]
    for (interleaved, scaled), term in terms.items():
        flags = f"{str(interleaved).lower()}, {str(scaled).lower()}"
        lines.append(f"  | {flags} => {term}")
    lines[-1] += ")"
    lines.append("end RotaryMetadata")
    Path("ExtractedRotaryCorrectness.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
