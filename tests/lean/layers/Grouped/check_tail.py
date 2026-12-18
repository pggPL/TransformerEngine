# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Extract buffer extents and trace padded forward and backward calls."""

import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import extract
from check_admission import fn
from extract import B, K, M, N, SIZES, Buffer, Group


def extent(name):
    (call,) = [
        n
        for n in ast.walk(fn(name))
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "_GroupedLinear._validate_or_alloc_output"
    ]
    return {"sum(m_splits)": "sizes.sum", "x.size(0)": "rows", "dy_2d.size(0)": "rows"}[
        ast.unparse(call.args[1])
    ]


class Padded(Group):
    def __init__(self, *, shape, dtype, num_tensors, quantizer, data, first_dims, tensor_offsets):
        assert shape == data.shape and shape[0] >= sum(first_dims)
        self.storage = data
        active = Buffer((sum(first_dims), shape[1]), data.term)
        super().__init__(
            active.shape, dtype, num_tensors, quantizer, active, first_dims, tensor_offsets
        )


def trial(env, extra, dx, out_given, dgrad_given):
    rows = sum(SIZES) + extra
    layer = env["GroupedLinear"](N, K, M, bias=False, use_grouped_tensor=True, params_dtype=B)
    ctx = NS()
    ctx.save_for_backward = lambda *xs: setattr(ctx, "saved", xs)
    op = env["_GroupedLinear"]
    op.apply = lambda *args: op.forward(ctx, *args)
    x = Buffer((rows, K), "p.x")
    x.requires_grad = dx
    sizes = Buffer((N,))
    sizes.device = NS(type="gpu")
    sizes.dtype = "int64"
    sizes.tolist = lambda: list(SIZES)
    out = Buffer((rows, M), "oldY") if out_given else None
    dgrad = Buffer((rows, K), "oldX") if dgrad_given else None
    y = layer.forward(x, sizes, out=out, dgrad_out=dgrad)
    assert y.shape == (rows, M) and (out is None or y is out)
    grad, _, *weights = op.backward(ctx, Buffer((rows, M), "p.g"), None)
    assert (grad is not None) == dx
    if dx:
        assert grad.shape == (rows, K) and (dgrad is None or grad is dgrad)
    elif dgrad is not None:
        assert dgrad.term == "oldX"
    return y.term, extract.option(grad), extract.items(map(extract.option, weights))


def native(a, b, out, layout, **kwargs):
    extract.grouped_gemm(a, b, out, layout, **kwargs)
    if layout != "NT":
        assert isinstance(out, Padded)
        out.storage.term = out.rowwise_data.term


def main():
    env = extract.setup()
    env.update(GroupedTensorStorage=Padded, general_grouped_gemm_for_grouped_tensor=native)
    runs = []
    for dx in (False, True):
        expected = trial(env, 0, dx, False, False)
        runs.append(
            [extract.normalize(k, v) for k, v in zip(("y", "dx", "dw"), expected, strict=True)]
        )
        for extra, y, g in product((0, 1, 29), (False, True), (False, True)):
            assert trial(env, extra, dx, y, g) == expected
    lines = ["import Grouped", "namespace GroupedTail"]
    for field in ("forward", "backward"):
        grouped = extent("_grouped_linear_graph_safe_" + field)
        split = extent("_grouped_linear_" + field + "_impl")
        lines += [
            f"def {field} (native : Bool) (sizes : List Nat) (rows : Nat) : Nat :=",
            f"  if native then {grouped} else {split}",
        ]
    y, dx, dw = [lo if lo == hi else f"(if want then {hi} else {lo})" for lo, hi in zip(*runs)]
    lines += [
        "open TEGrouped",
        "def active {e : Nat} {X Y W : Type} (k : Kernels X Y W) (want : Bool)",
        "    (p : Packed e X Y W) : List Y × Option (List X) × List (Option W) :=",
        f"  ({y}, {dx}, {dw})",
        "end GroupedTail",
    ]
    Path("ExtractedGroupedTail.lean").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
