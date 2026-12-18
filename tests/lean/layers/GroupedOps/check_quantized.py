# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Trace quantized BatchedLinear through the strided GEMM Python wrapper."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from abstract import B, discard, load
from layers.GroupedOps import extract as src

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedOps

namespace GroupedOps.Quantized

structure Ops (X Y W : Type) where
  xRow : List X → List X
  xColumn : List X → List X
  replayRow : List X → List X
  replayColumn : List X → List X
  wRow : W → W
  wColumn : W → W
  dyRow : List Y → List Y
  dyColumn : List Y → List Y

def extracted {X Y W S : Type} [Add Y] [Add W] (k : Kernels X Y W S)
    (q : Ops X Y W) (mx save : Bool) (c : Config)
    (p : Params X Y W S) : Result X Y W S where
"""


class Quantized:
    def __init__(self, x, key, row, col):
        self.shape = x.shape
        self.key = key
        self.term = x.term
        self.row, self.col = row, col

    def effective(self, column):
        assert self.col if column else self.row
        fn = self.key + ("Column" if column else "Row")
        return src.Batch(self.shape, f"(q.{fn} {self.term})")

    def dequantize(self, dtype):
        assert dtype == B
        return self.effective(False)


class MX(Quantized):
    _with_gemm_swizzled_scales = False


class Quantizer:
    def __init__(self, key):
        self.key = key

    def set_usage(self, *, rowwise, columnwise):
        self.row, self.col = rowwise, columnwise

    def __call__(self, x):
        assert self.internal and not self.optimize_for_gemm
        kind = MX if isinstance(self, MXQuantizer) else Quantized
        return kind(x, self.key, self.row, self.col)


class MXQuantizer(Quantizer):
    pass


class Capture:
    def __init__(self):
        self.env = dict(
            torch=NS(float32="fp32", float16="fp16", bfloat16=B),
            tex=NS(strided_batched_gemm=self.native),
            get_cublas_workspace=discard,
            get_sm_count=lambda: 1,
            os=NS(getenv=lambda name, default: default),
            warnings=NS(warn=discard),
            QuantizedTensorStorage=Quantized,
            MXFP8TensorStorage=MX,
        )
        load(self.env, "cpp_extensions/gemm.py", ["validate_gemm_scale", "strided_batched_gemm"])

    def native(self, a, ta, da, b, tb, db, out, do, workspace, accumulate, sm_count, alpha, beta):
        assert (alpha, beta) == (1.0, float(accumulate))
        assert isinstance(a, MX) == isinstance(b, MX) == self.mx

        def read(x, axis, column):
            if not self.mx:
                assert isinstance(x, src.Batch)
                return x
            data = x.effective(column)
            if axis == -2 and x.col:
                assert len(data.shape) == 2 and data.shape[1] % src.N == 0
                data = data.view((data.shape[0], src.N, data.shape[1] // src.N))
            return data

        self.gemm(
            read(a, da, not ta),
            read(b, db, tb),
            out,
            batch_dim_a=da,
            batch_dim_b=db,
            batch_dim_out=do,
            layout=("T" if ta else "N") + ("T" if tb else "N"),
            accumulate=accumulate,
        )
        return out

    def methods(self, env, file, names, owner=None):
        if owner != "BatchedLinear":
            return load(env, file, names, owner)
        self.gemm = env["strided_batched_gemm"]
        env.update(
            FP8GlobalStateManager=NS(
                is_fp8_enabled=lambda: True, get_fp8_recipe=lambda: NS(mxfp8=lambda: self.mx)
            ),
            strided_batched_gemm=self.env["strided_batched_gemm"],
            MXFP8TensorStorage=MX,
            MXFP8Quantizer=MXQuantizer,
        )
        methods = load(
            env, file, [*names, "_quantize_for_batched_gemm", "_validate_mxfp8_dimensions"], owner
        )
        forward, back = methods["op_forward"], methods["op_backward"]
        quant = MXQuantizer if self.mx else Quantizer
        x, w, dy = quant("x"), quant("w"), quant("dy")

        def run(layer, *args, **kw):
            layer.get_quantizer = lambda mode, i: dy if mode == "backward" else (x, w)[i]
            return forward(layer, *args, **kw)

        def backward(layer, *args, **kw):
            x.key = "replay"
            return back(layer, *args, **kw)

        methods.update(op_forward=run, op_backward=backward)
        return methods


def main():
    cap = Capture()
    flags = "mx save bias db dw fuse overwrite".split()
    view = src.Batch.view

    def reshape(self, shape, *rest):
        return view(self, (shape, *rest) if rest else shape)

    cases = []
    with patch.object(src.Batch, "view", reshape), patch.object(
        src.Batch.device, "index", 0, create=True
    ), patch.object(src, "load", cap.methods):
        for bits in product(src.BITS, repeat=len(flags)):
            c = NS(**dict(zip(flags, bits)))
            cap.mx = c.mx
            (result,) = {src.batched(c, axis, (4, 8), c.save) for axis in (0, -2)}
            cases.append(result)
    lines = [HEADER.rstrip()]
    for name, col in zip(("y", "dx", "dw", "db", "ds", "main"), zip(*cases), strict=True):
        expr = src.branch(col, flags).replace("c.mx", "mx").replace("c.save", "save")
        lines.append(f"  {name} := {expr}")
    Path("ExtractedGroupedOpsQuantized.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Quantized", ""])
    )
    print(f"Quantized BatchedLinear: {len(cases)*2} traces")


if __name__ == "__main__":
    main()
