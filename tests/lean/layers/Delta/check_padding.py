# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""GDN CP zero extension, state cropping and output layout."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from layers.Delta import extract as src
from layers.Delta.check_admission import Decisions, checkout
from layers.Delta.check_cache import CP, call

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Delta
import Mathlib.Data.Nat.Size

namespace Delta.Padding

structure Plan where
  query : Nat
  key : Nat
  value : Nat
  state : Option (Nat × Nat)

structure Dims where
  batch : Nat
  length : Nat
  tokens : Nat
  heads : Nat
  key : Nat
  value : Nat

structure Crop where
  value : Nat
  state : Option (Nat × Nat)
  shape : List Nat
  swap : Bool
"""


class Width:
    def __init__(self, name, decide=None):
        self.name, self.decide = name, decide

    def __bool__(self):
        return self.decide("0 < " + self.name)

    def __sub__(self, x):
        arg = str(x) if isinstance(x, int) else x.name
        return Width(f"({self.name} - {arg})", self.decide)

    def bit_length(self):
        return Width(f"(Nat.size {self.name})", self.decide)

    def __rlshift__(self, n):
        assert n == 1
        return Width(f"(2 ^ {self.name})", self.decide)

    def __rmul__(self, h):
        return Width(f"({h.name} * {self.name})")


def maximum(a, b):
    return Width(f"(max {a} {b.name})", b.decide)


def pad(t, pads):
    assert all(n == 0 for n in pads[::2])
    amounts = tuple(n.name for n in reversed(pads[1::2]))
    assert len(amounts) == len(t.amounts)
    return NS(name=t.name, amounts=amounts)


def prepare(adapter, decide):
    def item(name):
        return NS(name=name, shape=(Width(name, decide),), amounts=("0",))

    initial = NS(name="s", amounts=("0", "0")) if decide("state") else None
    data = [item(i) for i in "qkvgb"]
    result, after = adapter._prepare_cp_inputs(data, initial)
    assert [t.name for t in result] == list("qkvgb") and result[-2:] == tuple(data[-2:])
    widths = ", ".join(t.amounts[0] for t in result[:3])
    if after is None:
        state = "none"
    else:
        assert after.name == "s"
        state = f"some ({after.amounts[0]}, {after.amounts[1]})"
    return f"⟨{widths}, {state}⟩"


class Output:
    swap = False

    def __getitem__(self, slices):
        assert slices[0] is Ellipsis
        assert all(i.start is None and i.step is None for i in slices[1:])
        self.cuts = tuple(i.stop.name for i in slices[1:])
        self.dense = False
        return self

    def contiguous(self):
        self.dense = True
        return self

    def reshape(self, *shape):
        assert self.dense
        self.shape = [d.name for d in shape]
        return self

    def transpose(self, a, b):
        assert (a, b) == (0, 1)
        self.dense = False
        self.shape[0], self.shape[1] = self.shape[1], self.shape[0]
        self.swap = not self.swap
        return self


def crop(env, layout, final):
    y, s = Output(), Output()
    kernel = NS(widths=[Width("r." + n) for n in ("query", "key", "value")], output=(y, s))
    mode = lambda flag: flag == "c.initial" or (flag == "c.final" and final)
    out = call(env, layout, True, mode=mode, kernel=kernel)
    state = "none"
    if final:
        out, tail = out
        assert tail is s and s.dense
        value, key = s.cuts
        state = f"some ({value}, {key})"
    assert out is y and y.dense
    (width,) = y.cuts
    return f"⟨{width}, {state}, {src.array(y.shape)}, {str(y.swap).lower()}⟩"


def main():
    env = checkout()
    env["torch"].cuda.is_available = lambda: True
    env.update(F=NS(pad=pad), max=maximum, _ensure_aligned=lambda t: t)
    adapter = env[src.PUBLIC["gdn"]](8, 64).gdn_attention
    term = Decisions().render(lambda d: prepare(adapter, d))
    env = {}
    load(env, CP, ["context_parallel_attention"])
    lines = [
        HEADER,
        "def plan (k v : Nat) (state : Bool) : Plan :=",
        term,
        "def crop (r : Dims) : Layout → Bool → Crop",
    ]
    for layout, final in product(src.LAYOUTS, src.BOOL):
        lines.append(f"  | .{layout}, {str(final).lower()} => {crop(env,layout,final)}")
    Path("ExtractedDeltaPadding.lean").write_text("\n".join([*lines, "end Delta.Padding", ""]))


if __name__ == "__main__":
    main()
