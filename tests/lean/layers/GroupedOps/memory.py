# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe allocations, saves and GEMM order on the fusible linear value traces."""

from itertools import groupby, product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from layers.GroupedOps import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
namespace GroupedOpsMemory

inductive Mode where | batch | legacy | graph | packed

structure Plan where
  metadata : Bool
  packForward : Bool
  batchAdd : Bool
  scaleAdd : Bool
  offsets : Bool
  packBackward : Bool
  reduce : Bool
  dscale : Bool
  early : Bool
  fresh : Bool
  wgrad : Bool
  batchSum : Bool

def extracted : Mode → Bool → Bool → Bool → Bool → Bool → Plan
"""


def plan(events):
    saved = events.index("save")
    f = events[:saved]
    b = events[saved + 1 :]
    dw = [key for key in b if key in ("fresh", "main")]
    early = bool(dw) and b.index(dw[0]) < b.index("dx")
    assert len(dw) == int("NT" in b)
    assert f == [key for key in ("metadata", "y", "pack", "TN", "add", "scale") if key in f]
    assert b == [
        *[key for key in ("offsets", "pack", "reduce", "scaled") if key in b],
        *(dw if early else []),
        "dx",
        "NN",
        *([] if early else dw),
        *(["NT"] if dw else []),
        *(["sum"] if "sum" in b else []),
    ]
    assert "TN" in f and "y" in f
    return (
        "metadata" in f,
        "pack" in f,
        "add" in f,
        "scale" in f,
        "offsets" in b,
        "pack" in b,
        "reduce" in b or "scaled" in b,
        "scaled" in b,
        early and "fresh" in b,
        "fresh" in b,
        "NT" in b,
        "sum" in b,
    )


class Observer:
    def __init__(self):
        self.events = []
        self.load = src.load

    def observe(self, fn, tag):
        def call(*args, **kw):
            self.events.append(tag if isinstance(tag, str) else tag(*args, **kw))
            return fn(*args, **kw)

        return call

    def saved(self, ctx, *args):
        if "metadata" in self.events:
            assert all(item is not None for item in args[1:5])
        self.events.append("save")
        ctx.saved_tensors = args

    def methods(self, env, file, names, owner=None):
        methods = self.load(env, file, names, owner)
        if owner not in ("BatchedLinear", "GroupedLinear"):
            return methods
        torch = env["torch"]
        env["get_main_grad_from_param"] = self.observe(env["get_main_grad_from_param"], "main")
        if owner == "BatchedLinear":

            def allocation(*args, **kw):
                shape = args[0] if len(args) == 1 else args
                if tuple(shape) == (src.N, src.M, src.K):
                    return "fresh"
                return "dx" if "save" in self.events else "y"

            torch.empty = self.observe(torch.empty, allocation)
        else:
            torch.empty = self.observe(torch.empty, "fresh")
            torch.zeros = self.observe(torch.zeros, "offsets")
            torch.stack = self.observe(torch.stack, "pack")
            tex = env["tex"]
            tex.splits_to_offsets_multi = self.observe(tex.splits_to_offsets_multi, "metadata")
            env["validate_or_alloc_output"] = self.observe(
                env["validate_or_alloc_output"],
                lambda *args: "dx" if "save" in self.events else "y",
            )
            for name, tag in [
                ("compute_grouped_dbias", "reduce"),
                ("compute_grouped_dbias_dscales", "scaled"),
            ]:
                env[name] = self.observe(env[name], tag)
        return methods

    def run(self, mode, c, params):
        self.events.clear()
        if mode == "batch":
            src.batched(c, *params)
        else:
            src.grouped(c, *params)
        events = []
        for key, group in groupby(self.events):
            count = len(list(group))
            if mode != "batch" and key in ("TN", "NN", "NT", "scale"):
                assert count == src.N
            elif key in ("fresh", "main"):
                assert count in (1, src.N)
            else:
                assert count == 1
            events.append(key)
        return plan(events)


def main():
    obs = Observer()
    lines = [HEADER.rstrip()]
    count = 0
    packed_weight = src.Group.make_grouped_tensor_with_shapes
    with (
        patch.object(src, "load", obs.methods),
        patch.object(src, "gemm", obs.observe(src.gemm, lambda layout, *a, **kw: layout)),
        patch.object(src.Context, "save_for_backward", lambda ctx, *a: obs.saved(ctx, *a)),
        patch.object(src.Batch, "__add__", obs.observe(src.Batch.__add__, "add")),
        patch.object(src.Batch, "sum", obs.observe(src.Batch.sum, "sum")),
        patch.object(src.Part, "__mul__", obs.observe(src.Part.__mul__, "scale")),
        patch.object(
            src.Group,
            "make_grouped_tensor_with_shapes",
            staticmethod(obs.observe(packed_weight, "fresh")),
        ),
    ):
        cache = {}
        for mode in ("batch", "legacy", "graph", "packed"):
            graph = mode in ("graph", "packed")
            for bits in product(src.BITS, repeat=5):
                bias, scaled, dw, db, fuse = bits
                key = (
                    "graph" if mode == "packed" and not bias else mode,
                    bias,
                    scaled if mode != "batch" else False,
                    dw,
                    db if mode == "batch" else False,
                    fuse,
                )
                if key not in cache:
                    observed = set()
                    for overwrite in src.BITS:
                        c = NS(
                            bias=bias,
                            scaled=scaled,
                            dw=dw,
                            db=db,
                            fuse=fuse,
                            graph=graph,
                            overwrite=overwrite,
                        )
                        settings = (
                            product((0, -2), ((), (5,), (5, 7)), src.BITS)
                            if mode == "batch"
                            else product(
                                src.BITS if graph else (False,), (bias and mode == "packed",)
                            )
                        )
                        for params in settings:
                            observed.add(obs.run(mode, c, params))
                            count += 1
                    (cache[key],) = observed
                pattern = ", ".join(map(str, bits))
                fields = ", ".join(map(str, cache[key]))
                lines.append(f"  | .{mode}, {pattern} => ⟨{fields}⟩".lower())
    Path("ExtractedGroupedOpsMemory.lean").write_text(
        "\n".join([*lines, "end GroupedOpsMemory", ""])
    )
    print(f"Fusible linear memory: {count} local training traces")


if __name__ == "__main__":
    main()
