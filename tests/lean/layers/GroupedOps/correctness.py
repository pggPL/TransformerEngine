# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract saved tensors, gradient slots and custom-op availability from fusible linear ops."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import B, F, load
from layers.GroupedOps import extract as src
from layers.Norms.fuser import setup

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata
import GroupedOps

namespace GroupedOps.Correctness

inductive Slot where
  | absent
  | bf16 (layout : LinearMeta.Layout)
  | fp32 (layout : LinearMeta.Layout)
  | grouped (layout : LinearMeta.Layout)
  | i32 (n : Nat)
  | i64 (n : Nat)

def bf (ds : List Nat) := Slot.bf16 (LinearMeta.dense ds)
def fp (ds : List Nat) := Slot.fp32 (LinearMeta.dense ds)
def packed (ds : List Nat) := Slot.grouped (LinearMeta.dense ds)

structure Meta where
  y : Slot
  dx : Slot
  saved : List Slot
  params : List Slot
  extras : List Slot
  marked : Bool

structure Flags where
  bias : Bool
  dw : Bool
  fuse : Bool
  db : Bool
  save : Bool
  scaled : Bool
  graph : Bool
  sw : Bool
  sb : Bool
"""


class Reduced(src.Buffer):
    dtype = F

    def to(self, dtype):
        assert dtype == B
        return src.Buffer(self.shape, self.term)


class Packed(src.Stack):
    dtype = F

    def to(self, dtype):
        return src.Stack([row.to(dtype) for row in self.slices])


def reduction_ops():
    def zeros(*shape, dtype, device):
        assert dtype == F and device == "gpu"
        if shape == (src.N, src.M):
            return Packed([Reduced((src.M,)) for _ in range(src.N)])
        assert shape == (sum(src.SIZES),)
        scales = src.Rows()
        scales.dtype = F
        return scales

    def launch(dy, offsets, db, scales=None, bias=None, dscales=None):
        values = src.reductions(dy, offsets, src.N, scales, bias)
        if scales is not None:
            values, grads = values
            dscales.slices = grads.slices
        for dst, value in zip(db.slices, values.slices):
            dst.term = value.term

    env = dict(torch=NS(zeros=zeros, float32=F), _launch_grouped_dbias=launch)
    return load(
        env,
        "triton/grouped_dbias_dscales.py",
        ["compute_grouped_dbias", "compute_grouped_dbias_dscales"],
    )


def slot(t):
    if t is None:
        return ".absent"
    if isinstance(t, tuple):
        return f".i32 {len(t)}" if t == src.offsets(1)[1:] else f".i64 {len(t)}"
    if isinstance(t, NS):
        assert t.dtype == "int64" and t.device == "gpu"
        return f".i64 {t.numel()}"
    assert t.device == "gpu" or t.device.type == "cuda"
    kind = "packed" if isinstance(t, src.Group) else {B: "bf", F: "fp"}[t.dtype]
    return f"{kind} {list(t.shape)}"


def slots(ts):
    return "[" + ", ".join(map(slot, ts)) + "]"


def batch_empty(*shape, dtype, device):
    assert dtype == B and device.type == "cuda"
    return src.Batch(shape[0] if len(shape) == 1 else shape)


class Capture:
    def __init__(self):
        self.reductions = reduction_ops()

    def methods(self, env, file, names, owner=None):
        methods = load(env, file, names, owner)
        if owner not in ("BatchedLinear", "GroupedLinear"):
            return methods
        batch = owner == "BatchedLinear"
        fwd = "op_forward" if batch else "fuser_forward"
        bwd = "op_backward" if batch else "fuser_backward"
        forward, backward = methods[fwd], methods[bwd]
        env.update(self.reductions)
        if batch:
            env["torch"].empty = batch_empty

        def run(layer, ctx, x, **kw):
            self.weights = [layer.weight] if batch else layer._get_weight_tensors()
            for w in self.weights:
                w.grad_added_to_main_grad = False
            value = forward(layer, ctx, x, **kw)
            y = value if batch else value[0]
            self.y = slot(y)
            self.saved = slots((ctx if batch else ctx[0]).saved_tensors)
            return value

        def grad(layer, ctx, g, **kw):
            value = backward(layer, ctx, g, **kw)
            if batch:
                dx, params = value
                extra = []
            else:
                dx, [params], [extra] = value
            (marked,) = {w.grad_added_to_main_grad for w in self.weights}
            self.meta = (
                self.y,
                slot(dx),
                self.saved,
                slots(params),
                slots(extra),
                str(marked).lower(),
            )
            return value

        methods.update({fwd: run, bwd: grad})
        return methods


def registration():
    env = setup()
    lines = ["def registered : Bool → Bool → Bool"]
    for batch, name, file in [
        (True, "BatchedLinear", "batched_linear.py"),
        (False, "GroupedLinear", "grouped_linear.py"),
    ]:
        cls = load(env, src.SRC / file, [name])[name]
        op = cls.__new__(cls)
        for i, mode in enumerate(("forward", "backward")):
            present = cls.compile_ops[i] is not None
            if not present:
                assert op.compile_unsupported_reason(mode)
            lines.append(f"  | {batch}, {bool(i)} => {present}".lower())
    return lines


def main():
    lines = [HEADER, *registration()]
    capture = Capture()
    count = 0
    with patch.object(src, "load", capture.methods):
        for batch, flags in [
            (True, "bias dw fuse db save"),
            (False, "bias dw fuse scaled graph sw sb"),
        ]:
            cases = []
            keys = flags.split()
            for bits in product(src.BITS, repeat=len(keys)):
                c = NS(**dict(zip(keys, bits)))
                observations = set()
                for overwrite in src.BITS:
                    c.overwrite = overwrite
                    if batch:
                        for axis, middle in product((0, -2), ((), (5,), (5, 7))):
                            src.batched(c, axis, middle, c.save)
                            observations.add((axis, middle, capture.meta))
                            count += 1
                    else:
                        src.grouped(c, c.graph and c.sw, c.graph and c.bias and c.sb)
                        observations.add(capture.meta)
                        count += 1
                cases.append(observations)
            axes = list(product((0, -2), ((), (5,), (5, 7)))) if batch else [None]
            if batch:
                lines.append("def batchMeta (c : Flags) : Bool → List Nat → Meta")
            else:
                lines.append("def groupMeta (c : Flags) : Meta :=")
            for dims in axes:
                if batch:
                    axis, middle = dims
                    lines.append(f"  | {str(axis==0).lower()}, {list(middle)} =>")
                    values = []
                    for observed in cases:
                        assert len(observed) == len(axes)
                        (item,) = [meta for a, ds, meta in observed if (a, ds) == dims]
                        values.append(item)
                else:
                    values = []
                    for observed in cases:
                        (item,) = observed
                        values.append(item)
                terms = [src.branch(col, keys) for col in zip(*values)]
                lines.append("    ⟨" + ",\n     ".join(terms) + "⟩")
            if batch:
                lines.append("  | _, _ => ⟨.absent, .absent, [], [], [], false⟩")
    Path("ExtractedGroupedOpsCorrectness.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Correctness", ""])
    )
    print(f"Fusible linear eager metadata: {count} local training traces")


if __name__ == "__main__":
    main()
