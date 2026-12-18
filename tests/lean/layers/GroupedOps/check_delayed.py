# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace GroupedLinear's queue, deferred GEMM and physical gradient writes."""

import queue
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import load
from layers.GroupedOps import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedOpsCorrectness

namespace GroupedOps.Delayed

structure Trace (X Y W S : Type) where
  now : Result X Y W S
  pending : Nat
  grad : Option W
  hooks : Nat
  mainAfter : W
  gradAfter : Option W
  hooksAfter : Nat
  remaining : Nat
  secondPop : Nat

def trace {X Y W S : Type} [Add Y] [Add W] (k : Kernels X Y W S)
    (c : Config) (p : Params X Y W S) (prior : Bool) (old : W) : Trace X Y W S where
"""


def legacy(a, b, out, quantization_params, out_dtype, *args, **kw):
    return src.legacy(a, b, out, quantization_params, out_dtype, *args, **kw)


def slots(weights, key):
    ts = [getattr(w, key) for w in weights]
    if len(ts) == 1:
        ts = ts[0].slices if ts[0] is not None else [None] * src.N
    assert len(ts) == src.N
    values = [
        (t.term if key == "main_grad" else src.option(t)).replace(f"p{i}.", "p.")
        for i, t in enumerate(ts)
    ]
    (term,) = set(values)
    return term


class Capture:
    def __init__(self, loader=load, gemm=legacy):
        self.loader, self.gemm = loader, gemm
        self.store = load(dict(queue=queue), "module/_common.py", ["WeightGradStore"])[
            "WeightGradStore"
        ]

    def methods(self, env, file, names, owner=None):
        if owner != "GroupedLinear":
            return self.loader(env, file, names, owner)
        methods = self.loader(
            env,
            file,
            [
                *names,
                "need_backward_dw",
                "backward_dw",
                "_trigger_wgrad_accumulation_and_reduce_hooks",
            ],
            owner,
        )
        env["general_grouped_gemm"] = self.gemm
        original = methods["fuser_backward"]

        def backward(layer, ctx, g, **kw):
            layer.wgrad_store = self.store(True)
            pending = layer.wgrad_store.context
            events = []
            layer.wgrad_accumulation_and_reduce_hooks = [lambda: events.append(True)]
            weights = layer._get_weight_tensors()
            for w in weights:
                w.grad = None
            if self.prior:
                old = [src.Buffer((src.M, src.K), "old") for _ in range(src.N)]
                if layer.single_grouped_weight:
                    layer.weight.grad = src.Stack(old)
                else:
                    for w, t in zip(weights, old):
                        w.grad = t
            result = original(layer, ctx, g, **kw)
            self.main = slots(weights, "main_grad")
            self.before = (pending.qsize(), slots(weights, "grad"), len(events))
            for tensors, _ in pending.queue:
                x = tensors[0]
                if isinstance(x, src.Group):
                    x.columnwise_data = getattr(x, "columnwise_data", None)
                    x.scale_inv = x.columnwise_scale_inv = None
            layer.backward_dw()
            self.after = (slots(weights, "grad"), len(events), pending.qsize())
            main = slots(weights, "main_grad")
            layer.backward_dw()
            assert self.after[0] == slots(weights, "grad") and main == slots(weights, "main_grad")
            self.second = len(events)
            return result

        methods["fuser_backward"] = backward
        return methods

    def trace(self, c, sw, sb):
        self.prior = c.prior
        y, dx, dw, db, ds, main = src.grouped(c, sw, sb)
        return tuple(
            map(str, (y, dx, dw, db, ds, self.main, *self.before, main, *self.after, self.second))
        )


def main():
    cap = Capture()
    store = cap.store(True)
    for i in range(3):
        store.put([i], lambda x, captured=i: (x, captured))
    for i in range(3):
        assert store.pop() == ((i, i), [i])
    assert store.context.empty()
    flags = "bias scaled dw fuse overwrite graph prior".split()
    runs = 0
    cases = []
    with patch.object(src, "load", cap.methods):
        for bits in product(src.BITS, repeat=len(flags)):
            c = NS(**dict(zip(flags, bits)))
            settings = product(
                src.BITS if c.graph else (False,), src.BITS if c.graph and c.bias else (False,)
            )
            values = [cap.trace(c, *p) for p in settings]
            (term,) = set(values)
            cases.append(term)
            runs += len(values)
    lines = [HEADER.rstrip()]
    cols = [src.branch(col, flags).replace("c.prior", "prior") for col in zip(*cases)]
    lines.append("  now := ⟨" + ", ".join(cols[:6]) + "⟩")
    keys = "pending grad hooks mainAfter gradAfter hooksAfter remaining secondPop".split()
    for key, expr in zip(keys, cols[6:], strict=True):
        lines.append(f"  {key} := {expr}")
    Path("ExtractedGroupedOpsDelayed.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Delayed", ""])
    )
    print(f"GroupedLinear: {runs} delayed wgrad paths")


if __name__ == "__main__":
    main()
