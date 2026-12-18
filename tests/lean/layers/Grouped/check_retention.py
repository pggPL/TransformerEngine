# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Record logical quantized storage and the direction requested from each child."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import check_quantized as q
from correctness import slot, slots
from extract import K, M, N, SIZES, B, Group, branch, items

FLAGS = "grouped packed dx dw bias high dequant save cache delay fuse".split()


def tensor(t, i, raw):
    if t is None:
        return ".absent"
    if t is raw:
        return f"(.raw {slot(t)})"
    grouped = isinstance(t, Group)
    if grouped:
        role = t.quantizer.role
        row, col = t.rowwise_data, t.columnwise_data
        pieces = t.quantized_tensors
        assert len(pieces) == N
        expected = [(m, K) for m in SIZES] if role == "x" else [(M, K)] * N
        assert [x.shape for x in pieces] == expected
        shape = "[d.rows, d.k]" if role == "x" else "[d.e, d.n, d.k]"
    else:
        assert isinstance(t, q.Storage) and t.dtype == B and t.device == "gpu"
        role = t._quantizer.role
        row, col = t._rowwise_data, t._columnwise_data
        expected = (SIZES[i], K) if role == "x" else (M, K)
        assert t.shape == expected
        shape = "[d.sizes i, d.k]" if role == "x" else "[d.n, d.k]"
    name = {"x": "input", "w": "weight"}[role]
    directions = " ".join(str(x).lower() for x in [grouped, row is not None, col is not None])
    return f"(k.quant f .{name} {directions} {shape} d.dev)"


def describe(ts, raw):
    values = [tensor(t, i, raw) for i, t in enumerate(ts)]
    if len(ts) != N:
        assert len(ts) <= 1
        return items(values)
    if ts[0] is raw:
        assert values[1:] == [".absent"] * (N - 1)
        return f"({values[0]} :: List.replicate (d.e-1) .absent)"
    assert len(set(values)) == 1
    if "d.sizes i" in values[0]:
        return f"(List.ofFn fun i : Fin d.e => {values[0]})"
    return f"(List.replicate d.e {values[0]})"


def observe(c, packed):
    def collect(state, x, y, dx, params, weights, cache, saved):
        if c.grouped:
            inputs, originals, biases = [state.inputmat], [], []
            assert state.base_split_offsets is not None and state.m_splits_tensor == SIZES
        else:
            inputs, originals, biases = state.inputmats, state.saved_weights, state.biases
            assert not c.high or not c.dx or list(originals) == weights
        w = state.weights_fp8
        assert len(w) == len(weights)
        assert len(saved) == len(inputs) + len(originals) + len(biases) + len(w) + (
            4 if c.grouped else 0
        )
        workspaces = (
            [cache[k] for k in (["weight"] if packed else [f"weight{i}" for i in range(N)])]
            if cache
            else []
        )
        report.update(
            out=slot(y),
            inputs=describe(inputs, x),
            weights=describe(w, x),
            originals=slots(originals),
            cache=describe(workspaces, x),
            biases=slots(biases),
            dx=slot(dx),
            dw=slots(params[: len(w)]),
            db=slots(params[len(w) :]),
            stored=slots(t.grad for t in weights),
        )

    report = {}
    return report, collect


def main():
    env = q.configure()
    rows = []
    count = 0
    for bits in product((False, True), repeat=len(FLAGS)):
        c = NS(**dict(zip(FLAGS, bits)), first=True, present=False)
        c.grouped = c.grouped and not (c.high or c.dequant)
        packed = c.grouped and c.packed
        expected = None
        for kind, native, single in q.profiles(c):
            if (native, single) != (c.grouped, packed):
                continue
            report, collect = observe(c, packed)
            q.run(env, c, kind, packed, observe=collect)
            assert report
            if expected is None:
                expected = report
            assert expected == report, (c, kind, expected, report)
            count += 1
        assert expected
        rows.append(expected)
    lines = [
        "import GroupedRetentionSpec",
        "namespace GroupedRetention",
        "open GroupedMetadata",
        "def python (k : Children) (f : Family) (d : Dims) (c : Flags) : Report where",
    ]
    for field in rows[0]:
        term = branch([r[field] for r in rows], FLAGS)
        lines.append(f"  {field} := {term}")
    lines.append("end GroupedRetention")
    print(f"Quantized storage: {count} runs, {len(rows)} normalized profiles")
    Path("ExtractedGroupedRetention.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
