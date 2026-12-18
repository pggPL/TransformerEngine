# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Observe the public and autograd boundaries, retained operands and delayed writes."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import extract
from abstract import F
from extract import B, K, M, N, SIZES, branch, items

FLAGS = "bias ret grouped sw sb dx dw delay fuse save".split()
SHAPES = {
    (0,): "[0]",
    (M,): "[d.n]",
    (M, K): "[d.n, d.k]",
    (N, M): "[3, d.n]",
    (N, M, K): "[3, d.n, d.k]",
    (sum(SIZES), K): "[d.rows, d.k]",
    (sum(SIZES), M): "[d.rows, d.n]",
}


def slot(t):
    if t is None:
        return ".absent"
    assert t.dtype == B and t.device == "gpu"
    for i, size in enumerate(SIZES):
        if t.term == f"(cut p p.x {i})":
            assert t.shape == (size, K)
            return f"(k.split (d.sizes {i}) d.k d.dev)"
    op = "group" if isinstance(t, extract.Group) else "plain"
    return f"(k.{op} {SHAPES[t.shape]} d.dev)"


def slots(ts):
    return items(map(slot, ts))


class Accumulator:
    dtype = F

    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return Accumulator(self.value[index])

    def to(self, dtype):
        assert dtype == B
        return self.value


def observe(env):
    report = {}
    module = env["GroupedLinear"]
    fn = env["_GroupedLinear"]
    forward, backward, drain = module.forward, fn.backward, module.backward_dw

    def start(layer, *args):
        report.clear()
        out = forward(layer, *args)
        if isinstance(out, tuple):
            y, biases = out
            returned = biases if isinstance(biases, list) else [biases]
        else:
            y, returned = out, []
        report.update(out=slot(y), returned=slots(returned))
        return out

    def back(ctx, *args):
        grouped = ctx.use_grouped_tensor_path
        state = ctx.backward_objects
        total = len(ctx.saved)
        ret = backward(ctx, *args)
        assert ctx.backward_objects is None
        if grouped:
            sizes = state.m_splits_tensor
            offsets = [
                state.base_split_offsets,
                state.input_tensor_offsets,
                state.output_tensor_offsets,
            ]
            assert sizes == SIZES and all(len(o) == N + 1 for o in offsets)
            indices = [f"(k.indices {len(t)} d.dev)" for t in (sizes, *offsets)]
            x, orig, biases = [state.inputmat], [], []
        else:
            assert state.m_splits == SIZES
            x, orig, biases = state.inputmats, state.saved_weights, state.biases
            indices = []
        w = state.weights_fp8
        assert total == len(x) + len(w) + len(orig) + len(biases) + len(indices)
        dx, other, *params = ret
        assert other is None
        report.update(
            inputs=slots(x),
            weights=slots(w),
            originals=slots(orig),
            biases=slots(biases),
            indices=items(indices),
            dx=slot(dx),
            dw=slots(params[: len(w)]),
            db=slots(params[len(w) :]),
        )
        return ret

    def flush(layer):
        drain(layer)
        report["stored"] = slots(w.grad for w in layer._get_weight_tensors())

    module.forward, fn.backward, module.backward_dw = start, back, flush
    return report


def main():
    env = extract.setup()
    env["compute_grouped_dbias"] = lambda *a: Accumulator(extract.grouped_dbias(*a))
    report = observe(env)
    records = []
    for bits in product([False, True], repeat=len(FLAGS)):
        c = NS(**dict(zip(FLAGS, bits)), prior=False, overwrite=False)
        extract.run(env, c, True, c.grouped and c.sw, c.grouped and c.bias and c.sb)
        records.append(dict(report))
    lines = [
        "import GroupedCorrectnessSpec",
        "namespace GroupedMetadata",
        "def python (k : Children) (d : Dims) (c : Flags) : Report where",
    ]
    for field in records[0]:
        expr = branch([r[field] for r in records], FLAGS)
        lines.append(f"  {field} := {expr}")
    lines.append("end GroupedMetadata")
    Path("ExtractedGroupedCorrectness.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
