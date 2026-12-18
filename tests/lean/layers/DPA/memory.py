# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract DPA routing and eager length-helper allocation schedules."""

import weakref
from pathlib import Path
from types import SimpleNamespace as NS

from abstract import load
from extract import BACKENDS, BASE, setup, trace
from symbolic import explore, render


def routing(env, layer, backend, flags):
    actual, replay, *args = trace(env, layer, backend, flags)
    q, kv = args[-3:-1]
    if q.startswith("(.full"):
        assert kv.startswith("(.full")
        lengths = ".sameKey" if q == kv else ".twoKeys"
    else:
        lengths = {
            (".packedQ", ".packedKV"): ".supplied",
            (".shared", ".shared"): ".sharedMask",
            (".query", ".memory"): ".twoMasks",
        }[(q, kv)]
    return actual, replay, lengths


def from_mask():
    steps = []

    class Tensor:
        def __init__(self, size=None, scratch="0"):
            if size is not None:
                steps.append((size, scratch, []))
                weakref.finalize(self, lambda: steps[-1][2].append(size))

        def squeeze(self, dim):
            assert dim == 1
            return self

        def logical_not(self):
            return Tensor("maskBytes")

        def sum(self, dim):
            assert dim == 1
            return Tensor("8 * m.batch", "m.reduceTemp")

        def cumsum(self, dim):
            assert dim == 0
            return Tensor("8 * m.batch", "m.scanTemp")

        def to(self, dtype):
            assert dtype == "int32"
            return Tensor("4 * m.batch")

    def cat(xs):
        assert len(xs) == 2
        return Tensor("m.offsets")

    def zeros(count, dtype, device):
        assert count == 1 and dtype == "int32"
        return Tensor("4")

    env = dict(te_device_type=lambda: "cuda", torch=NS(cat=cat, zeros=zeros, int32="int32"))
    load(env, BASE + "utils.py", ["get_cu_seqlens"])
    result = env["get_cu_seqlens"](Tensor())
    assert isinstance(result, Tensor)
    return (
        "["
        + ",\n   ".join(
            f"⟨{alloc}, {temp}, {' + '.join(free) or '0'}⟩" for alloc, temp, free in steps
        )
        + "]"
    )


def cached():
    events = []

    def arange(start, stop, step, dtype, device):
        assert start == 0 and stop == (batch + 1) * step and dtype == "int32"
        events.append("⟨m.offsets, 0, 0⟩")
        return object()

    batch = 3
    env = dict(
        is_in_onnx_export_mode=lambda: False,
        torch=NS(
            int32="int32",
            compiler=NS(is_compiling=lambda: False),
            is_inference_mode_enabled=lambda: False,
            arange=arange,
        ),
    )
    load(env, BASE + "utils.py", ["get_full_cu_seqlens"])

    def run(flags):
        c = NS(**flags)
        env["_cu_seqlens_cache"] = {}
        maxima = (17, 23 if c.cross else 17)
        if c.warm:
            for n in maxima:
                env["get_full_cu_seqlens"](batch, n, "cuda")
        events.clear()
        for n in maxima:
            env["get_full_cu_seqlens"](batch, n, "cuda")
        return ("[" + ", ".join(events) + "]",)

    (term,), _ = explore(("warm", "cross"), run)
    return render(term, str).replace("c.cross", "distinct").replace("c.warm", "warm")


def emit():
    if not __debug__:
        raise RuntimeError("The extractor requires Python assertions")
    lines = [
        "import DPAMemorySpec",
        "",
        "namespace DPAMemory",
        "open LayerMemory",
        "",
        "def fromMask (m : Memory) (maskBytes : Nat) : List Step :=",
        "  " + from_mask(),
        "",
        "def cached (m : Memory) (warm distinct : Bool) : List Step :=",
        "  " + cached(),
        "",
        "def dispatch (c : Config) : Backend → Route",
    ]
    env, layer = setup()
    keys = (
        "thd seqFirst cross padding causal bottom arbitrary forceLeft windowed cp checkpoint"
        " training dropout"
    ).split()
    for backend in BACKENDS:
        terms, count = explore(keys, lambda flags: routing(env, layer, backend, flags))
        print("DPA memory", backend, count, "paths")
        lines.append(f"| .{backend} => ⟨" + ", ".join(map(render, terms)) + "⟩")
    Path("ExtractedDPAMemory.lean").write_text("\n".join(lines) + "\n\nend DPAMemory\n")


if __name__ == "__main__":
    emit()
