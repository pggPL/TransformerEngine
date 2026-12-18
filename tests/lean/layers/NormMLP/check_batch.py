# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract the NT payloads from delayed backward closures sharing a store and weights."""

import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import load
import correctness as checked


def trace(env, gated, adjacent, continuation):
    layer = checked.layer
    cls = env["Layer"]
    call = cls.forward
    backward = env["_LayerNormMLP"].backward
    store = env["WeightGradStore"](True, False)
    active, modules, jobs = [], [], []
    act = "swiglu" if gated else "relu"

    def start(module, x):
        module.fuse_wgrad_accumulation = True
        module.wgrad_store = store
        module._fp8_workspaces = {}
        module._trigger_wgrad_accumulation_and_reduce_hooks = lambda: None
        if modules:
            module.fc1_weight = modules[0].fc1_weight
            module.fc2_weight = modules[0].fc2_weight
        else:
            for w in (module.fc1_weight, module.fc2_weight):
                w.main_grad = layer.Value(w.shape, "old")
                w.overwrite_main_grad = False
        modules.append(module)
        x.term = "a.x" if len(modules) == 1 else "b.x"
        return call(module, x, True if len(modules) == 1 else continuation)

    def grad(ctx, g, *args):
        g.term = "a.g" if len(modules) == 1 else "b.g"
        return backward(ctx, g, *args)

    def generic(*args, **kw):
        args = list(args)
        out = args[4]
        if out is None:
            return layer.gemm(*args, **kw)
        assert args[3] and not args[1] and kw["alpha"] == 1 and kw["C"] is None
        accumulate = args[14]
        assert kw["beta"] == int(accumulate)
        args[4], args[14], kw["beta"] = None, False, 0
        delta, *rest = layer.gemm(*args, **kw)
        assert delta.shape == out.shape
        active.append((out, delta.term, not accumulate))
        return out, *rest

    def collect():
        assert not active
        modules[0].backward_dw()
        (two, v2, reset2), (one, v1, reset1) = active
        assert two is modules[0].fc2_weight.main_grad and one is modules[0].fc1_weight.main_grad
        assert reset1 == reset2
        jobs.append((v1, v2, str(reset1).lower()))
        active.clear()

    with patch.object(cls, "forward", start), patch.object(
        env["_LayerNormMLP"], "backward", grad
    ), patch.object(env["tex"], "generic_gemm", generic), patch.object(
        layer.Value, "is_contiguous", lambda x: True, create=True
    ):
        for _ in range(2):
            layer.run(env, False, "off", True, True, True, act, False, False, False)
            if adjacent:
                collect()
        if not adjacent:
            collect()
            collect()
    assert store.context.empty()
    for i, (v1, v2, reset) in enumerate(jobs):
        key = "a." if i == 0 else "b."
        for term in (v1, v2):
            assert set(re.findall(r"\b[ab]\.[xg]\b", term)) == {key + "x", key + "g"}
        yield (v1.replace(key, "a."), v2.replace(key, "a."), reset)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The extractor requires assertions")
    env = checked.layer.setup()
    cls = env["Layer"]
    cls.need_backward_dw = env["need_backward_dw"]
    cls.backward_dw = load(env, checked.layer.FILE, ["backward_dw"], "LayerNormMLP")["backward_dw"]
    env["torch"].distributed = NS(is_initialized=lambda: False)
    rows = {}
    for gated, adjacent, continuation in product(checked.BITS, checked.BITS, (False, None)):
        for i, row in enumerate(trace(env, gated, adjacent, continuation)):
            assert rows.setdefault((gated, i == 0), row) == row
    code = """import NormMLPJoined
import NormMLPFifo

namespace NormMLP.Accumulation
open Joint TELinear

def plan (gated first : Bool) : Joined.Plan :=
  Joined.run ⟨gated, false, false, true, true, true, true, first, false, false, false⟩

def payload {m k n h : ℕ} (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h)
    (gated first : Bool) (a : Inputs m k n h) : Mat n k × Mat k h × Bool :=
  let c := (plan gated first).cfg
  ("""
    columns = [checked.column(rows, i, ["gated", "first"]) for i in range(3)]
    code += ",\n   ".join(columns) + ")\n\nend NormMLP.Accumulation\n"
    Path("ExtractedNormMLPBatch.lean").write_text(code)
    print("LayerNormMLP: 8 pairs of microbatches with shared buffers")
