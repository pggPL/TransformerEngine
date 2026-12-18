# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace one active Triton lane at a time through the MLA rotary call."""

from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from layers.MLA import extract as mla


class Index(int):
    def __getitem__(self, _):
        return int(self)

    def __radd__(self, k):
        return Index(k + int(self))


class Expr(str):
    def expand_dims(self, _):
        return self

    def broadcast_to(self, *shape):
        return self

    def __mul__(self, other):
        return Expr(f"({self} * {other})")

    def __neg__(self):
        return Expr(f"(-{self})")

    def __sub__(self, other):
        return Expr(f"({self} - {other})")

    def __add__(self, other):
        return Expr(f"({self} + {other})")


class Pointer:
    def __init__(self, offset, keys):
        self.offset = offset
        self.keys = keys

    def __add__(self, i):
        return Pointer(self.offset + i, self.keys)


class Lane:
    def program_id(self, axis):
        return (self.token, self.head)[axis]

    def arange(self, start, stop):
        assert start == 0 and stop in (1, self.half)
        return Index(0 if stop == 1 else self.j)

    def load(self, p, mask=True):
        assert mask and not self.synced
        return Expr(p.keys[p.offset])

    def debug_barrier(self):
        self.synced = True

    def store(self, p, x, mask):
        assert mask and self.synced and p.keys is self.incoming
        self.stores.append((p.offset, x))

    def trace(self, dims, args, kw, backward):
        tokens, nh, width = dims
        nope, rot = args[:2]
        assert width == rot + nope and args[2] == nh
        self.half = rot // 2
        terms = set()
        fn = kernels["_rotary_bwd_q_kernel" if backward else "_rotary_fwd_q_kernel"]
        for self.token in (0, tokens - 1):
            for self.head in (0, nh - 1):
                for self.j in range(self.half):
                    start = (self.token * nh + self.head) * width + nope
                    split = (start + self.j, start + self.j + self.half)
                    inter = (start + 2 * self.j, start + 2 * self.j + 1)
                    src, dst = (split, inter) if backward else (inter, split)
                    self.incoming = {src[0]: "x.1", src[1]: "x.2"}

                    def table(name):
                        idx = self.token * rot + self.j
                        return Pointer(0, {idx: name + ".1", idx + self.half: name + ".2"})

                    self.stores = []
                    self.synced = False
                    fn(Pointer(0, self.incoming), table("c"), table("s"), *args, **kw, BLOCK_H=1)
                    (i, a), (j, b) = self.stores
                    assert (i, j) == dst
                    terms.add(f"({a}, {b})")
        (term,) = terms
        return term


lane = Lane()
kernels = load(
    dict(tl=lane, triton=NS(jit=lambda f: f)),
    "../common/triton/dsa_mla_rope.py",
    ["_rotary_fwd_q_kernel", "_rotary_bwd_q_kernel"],
)


class Done(Exception):
    pass


class Dense(mla.Value):
    def reshape(self, *shape):
        return Dense(self.term, super().reshape(*shape).shape)


class Launch:
    def __getitem__(self, grid):
        def capture(x, c, s, *args, **kw):
            assert isinstance(x, Dense) and x.term == "dq" and c.term == "cos" and s.term == "sin"
            assert kw == dict(INVERSE=False, REMOVE_INTERLEAVING=False)
            self.results = tuple(lane.trace(x.shape, args, kw, b) for b in (False, True))
            raise Done

        return capture


def trace(length, batch, heads, width, rot):
    env = mla.env
    env["rotary_bwd_q_kernel"] = call = Launch()
    tables = tuple(mla.Value(n, (length * batch, rot)) for n in ("cos", "sin"))
    ctx = NS(
        saved_tensors=(None,) * 5 + tables,
        act_dtype="bf16",
        dims=(heads, width, width - rot, rot, length, batch),
    )
    try:
        mla.op.backward(ctx, Dense("dq", (length, batch, heads, width)))
    except Done:
        return call.results
    raise AssertionError("Rotary kernel not called")


if __name__ == "__main__":
    forward, pull = trace(64, 3, 3, 128, 32)
    assert (forward, pull) == trace(256, 1, 128, 192, 64)
    Path("ExtractedMLARotary.lean").write_text(
        f"""namespace MLA.Rotary
def forward {{T : Type}} [Mul T] [Sub T] [Add T] (x c s : T × T) : T × T := {forward}
def pull {{T : Type}} [Mul T] [Neg T] [Add T] (x c s : T × T) : T × T := {pull}
end MLA.Rotary
"""
    )
