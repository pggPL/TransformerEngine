# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe individual queue operations and backward_dw's two destinations."""

from itertools import product
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import correctness as checked
from abstract import load


class Order(Queue):
    def __init__(self):
        super().__init__()
        self.sequence = []
        self.producing = True

    def qsize(self):
        assert not self.producing
        return super().qsize()

    def empty(self):
        assert not self.producing
        return super().empty()

    def get(self):
        assert not self.producing
        return super().get()

    def put(self, job):
        ((x, dy), fn) = job
        assert self.producing and callable(fn) and x.shape[0] == dy.shape[0]
        side = {("m", "h"): ".fc2", ("m", "k"): ".fc1"}[x.shape]
        self.sequence.append(side)
        return super().put(job)


def producer(env):
    cls = env["Layer"]
    cls.need_backward_dw = env["need_backward_dw"]
    cls.backward_dw = env["backward_dw"]
    rows = {}
    original = env["_layernorm_mlp_backward_impl"]

    def observe(*args):
        result = original(*args)
        q.producing = False
        return result

    for dw1, dw2, bias in product(checked.BITS, repeat=3):
        mode = "applied" if bias else "off"
        base = checked.layer.run(env, False, mode, True, dw1, dw2, "relu", False, False, False)
        for fuse, first, one, two in product(checked.BITS, repeat=4):
            q = Order()
            with patch.dict(env, queue=NS(Queue=lambda: q), _layernorm_mlp_backward_impl=observe):
                result = checked.trace_writes(
                    env,
                    (dw1, dw2, fuse, True, first, one, two, False),
                    base,
                    "relu",
                    False,
                    mode,
                    False,
                )
            assert result[1] == str(len(q.sequence))
            assert result[5:7] == (".keep", ".keep")
            row = ("[" + ", ".join(q.sequence) + "]", *result[7:9])
            key = (dw1, dw2, fuse, first, one, two)
            assert rows.setdefault(key, row) == row
    names = ["w1", "w2", "fuse", "first", "force1", "force2"]
    fields = [checked.column(rows, i, names) for i in range(3)]
    return (
        "def push ("
        + " ".join(names)
        + " : Bool) : List Side × Write × Write :=\n  ("
        + ",\n   ".join(fields)
        + ")\n"
    )


class Nonempty:
    def __gt__(self, n):
        assert n == 0
        return True


class Pending(Queue):
    def qsize(self):
        return Nonempty()


class V:
    dtype = "bf16"

    def __init__(self, label):
        self.label = label

    def numel(self):
        return 1

    def to(self, dtype):
        assert dtype == self.dtype
        return self

    def add_(self, delta):
        self.label = f"({self.label} + {delta.label})"
        return self


def consume(env, fuse, bias, wa, wb, ba, bb):
    with patch.dict(env, queue=NS(Queue=Pending)):
        store = env["WeightGradStore"](True, False)
    seen = []

    def task(index):
        def job(x, dy):
            assert (x, dy) == (f"x{index}", f"dy{index}")
            seen.append(index)
            return V(f"v{index}.w"), V(f"v{index}.b") if bias else None

        store.put([f"x{index}", f"dy{index}"], job)

    for i in range(3):
        task(i)
    sources = ("a.w1", "a.w2", "a.b1", "a.b2")
    flags = (wa, wb, ba, bb)
    params = [
        NS(dtype=V.dtype, grad=V(f"({s}.getD 0)") if flag else None)
        for s, flag in zip(sources, flags)
    ]
    hooks = []
    obj = NS(
        wgrad_store=store,
        fuse_wgrad_accumulation=fuse,
        use_bias=bias,
        fc1_weight=params[0],
        fc2_weight=params[1],
        fc1_bias=params[2],
        fc2_bias=params[3],
        _trigger_wgrad_accumulation_and_reduce_hooks=lambda: hooks.append(1),
    )
    obj.need_backward_dw = lambda: env["need_backward_dw"](obj)
    env["backward_dw"](obj)
    assert seen == [0, 1] and hooks == [1]
    return tuple("none" if p.grad is None else f"(some {p.grad.label})" for p in params)


def consumer(env):
    rows = {flags: consume(env, *flags) for flags in product(checked.BITS, repeat=6)}
    names = ["fuse", "bias", "a.w1.isSome", "a.w2.isSome", "a.b1.isSome", "a.b2.isSome"]
    fields = [checked.column(rows, i, names) for i in range(4)]
    return (
        """
structure Grad (W B : Type) where
  w1 : Option W
  w2 : Option W
  b1 : Option B
  b2 : Option B

structure Job (W B : Type) where
  side : Side
  write : Write
  w : W
  b : B

def writeBack {W B : Type} [AddCommMonoid W] [AddCommMonoid B]
    (fuse bias : Bool) (a : Grad W B) (v0 v1 : Job W B) : Grad W B :=
  ⟨"""
        + ",\n   ".join(fields)
        + "⟩\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = checked.layer.setup()
    env["torch"].distributed = NS(is_initialized=lambda: False)
    load(env, checked.layer.FILE, ["backward_dw"], "LayerNormMLP")
    src = (
        "import NormMLPCorrectness\nnamespace NormMLP.Fifo\n\ninductive Side where\n  | fc1 |"
        " fc2\n\n"
    )
    Path("ExtractedNormMLPFifo.lean").write_text(
        src + producer(env) + consumer(env) + "\nend NormMLP.Fifo\n"
    )
    print("LayerNormMLP FIFO: 128 producers, 64 two-pop consumers")
