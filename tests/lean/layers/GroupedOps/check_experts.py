# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Effective products in split and graph-safe grouped quantization."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Sequence, cast
from unittest.mock import patch

from abstract import B, Unsupported, load
from layers.GroupedOps import extract as src
from layers.GroupedOps.check_quantized import Quantized

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedOpsQuantized

namespace GroupedOps.Experts

def extracted {X Y W S : Type} [Add Y] [Add W] (k : Kernels X Y W S)
    (q : Quantized.Ops X Y W) (c : Config)
    (p : Params X Y W S) : Result X Y W S where
"""


class Single(Quantized):
    def update_usage(self, *, rowwise_usage, columnwise_usage):
        assert not rowwise_usage and columnwise_usage and self.col
        self.row = False


class Quantizer:
    def __init__(self, key, index):
        self.key = key
        self.index = index
        self.row, self.col = True, True

    def set_usage(self, *, rowwise, columnwise):
        self.row, self.col = rowwise, columnwise

    def __call__(self, t):
        assert t.term.startswith(f"p{self.index}.")
        return Single(t, self.key, self.row, self.col)


class MX(Quantizer):
    pass


class Packed(src.Group):
    def __init__(self, data, quantizer):
        self.rowwise_data = data
        self.columnwise_data = data if quantizer.col else None
        self.quantizer = quantizer
        self.shape = data.shape

    def copy(self):
        return Packed(self.rowwise_data, self.quantizer)

    def dim(self):
        return len(self.shape)

    def read(self, column):
        storage = self.columnwise_data if column else self.rowwise_data
        assert storage is not None
        q = self.quantizer
        return [Single(t, q.key, q.row, q.col).effective(column) for t in storage.slices]


def pack(t, q, num, splits, *, tensor_offsets=None):
    assert num == src.N
    assert [s.term for s in t.slices] == [
        f"p{i}." + ("g" if q.key == "dy" else q.key) for i in range(num)
    ]
    if isinstance(t, src.Stack):
        assert splits is None and tensor_offsets is None
    else:
        assert splits == src.SIZES and tensor_offsets == src.offsets(t.shape[-1])
        assert q.optimize_for_gemm
    return Packed(t, q)


def requantize(t, q, num, splits, dtype, *, tensor_offsets, return_dequantized=False):
    x = t.rowwise_data
    assert dtype == B
    new = pack(x, q, num, splits, tensor_offsets=tensor_offsets)
    t.quantizer, t.columnwise_data = new.quantizer, new.columnwise_data
    return x if return_dequantized else None


def bgrad(t, *a, **kw):
    return pack(t, *a, **kw), src.reductions(t, src.offsets(1), src.N)


def operand(t, column):
    if isinstance(t, Packed):
        return t.read(column)
    return [x.effective(column) for x in t]


def grouped(a, b, *args, layout, **kw):
    src.grouped_gemm(
        operand(a, layout[0] == "N"), operand(b, layout[1] == "T"), *args, layout=layout, **kw
    )


def split(a, b, *args, layout="TN", **kw):
    src.legacy(
        operand(a, layout[0] == "N"), operand(b, layout[1] == "T"), *args, layout=layout, **kw
    )


def native_split(x, sizes, quantizers, *, disable_bulk_allocation):
    assert not disable_bulk_allocation
    return [q(t) for q, t in zip(quantizers, src.split(x, sizes), strict=True)]


class Capture:
    def __init__(self):
        env = dict(
            tex=NS(split_quantize=native_split),
            DebugQuantizer=Unsupported,
            HybridQuantizer=Unsupported,
            Quantizer=Quantizer,
            Sequence=Sequence,
            cast=cast,
            _supports_native_split_quantize=lambda _: True,
        )
        self.split = load(
            env, "module/_split_quantization.py", ["_split_quantize", "_split_quantize_non_hybrid"]
        )["_split_quantize"]

    def methods(self, env, file, names, owner=None):
        methods = load(env, file, names, owner)
        if owner != "GroupedLinear":
            return methods
        env.update(
            FP8GlobalStateManager=NS(is_fp8_enabled=lambda: True, get_fp8_recipe=lambda: self.kind),
            MXFP8Quantizer=MX,
            Float8BlockQuantizer=Unsupported,
            general_grouped_gemm_for_grouped_tensor=grouped,
            general_grouped_gemm=split,
            _split_quantize=self.split,
            TE_DType={B: B},
        )
        env["tex"].group_quantize = pack
        env["tex"].bgrad_group_quantize = bgrad
        env["tex"].group_requantize_inplace = requantize
        alignment = 128 if self.kind == "mx" else 1
        offsets = env["tex"].splits_to_offsets_multi

        def metadata(*args, split_alignment, **kw):
            assert split_alignment == alignment and all(n % alignment == 0 for n in src.SIZES)
            return offsets(*args, split_alignment=split_alignment, **kw)

        env["tex"].splits_to_offsets_multi = metadata
        fwd, bwd = methods["fuser_forward"], methods["fuser_backward"]

        def quantizer(mode, i):
            q = MX if self.kind == "mx" else Quantizer
            return q("dy", i) if mode == "backward" else q(("x", "w")[i % 2], i // 2)

        def forward(layer, ctx, x, **kw):
            layer.get_quantizer = quantizer
            layer._resolve_split_alignment = lambda recipe, device: alignment
            if layer.single_grouped_weight:
                layer.weight.logical_shape = (src.N * src.M, src.K)

                def flatten(shape):
                    assert shape == (src.N * src.M, src.K)
                    data = src.Stack(layer.weight.rowwise_data.slices)
                    data.shape = shape
                    return data

                layer.weight.rowwise_data.view = flatten
            if self.pre_x:
                x = Packed(x, Quantizer("x", 0))
            return fwd(layer, ctx, x, **kw)

        def backward(layer, ctx, g, **kw):
            if self.pre_g:
                g = Packed(g, Quantizer("dy", 0))
            return bwd(layer, ctx, g, **kw)

        methods.update(fuser_forward=forward, fuser_backward=backward)
        return methods


def profiles(c):
    if not c.graph:
        yield ("split", False, False, False, False)
        return
    for sw in src.BITS:
        for sb in src.BITS if c.bias else (False,):
            yield ("mx", sw, sb, False, False)
            yield ("current", sw, sb, False, False)
    for x, g in product(src.BITS, repeat=2):
        if x or g:
            yield ("mx", True, c.bias, x, g)


def main():
    cap = Capture()
    flags = "bias scaled dw fuse overwrite graph".split()
    runs = 0
    cases = []
    with patch.object(src, "load", cap.methods):
        for bits in product(src.BITS, repeat=len(flags)):
            c = NS(**dict(zip(flags, bits)))
            results = set()
            for cap.kind, sw, sb, cap.pre_x, cap.pre_g in profiles(c):
                results.add(src.grouped(c, sw, sb))
                runs += 1
            (result,) = results
            cases.append(result)
    lines = [HEADER.rstrip()]
    for key, col in zip(("y", "dx", "dw", "db", "ds", "main"), zip(*cases), strict=True):
        lines.append(f"  {key} := {src.branch(col,flags)}")
    Path("ExtractedGroupedOpsExperts.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Experts", ""])
    )
    print(f"Quantized GroupedLinear: {runs} training profiles")


if __name__ == "__main__":
    main()
