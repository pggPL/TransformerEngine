# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Quantized operands retained by a deferred GroupedLinear GEMM."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from layers.GroupedOps import extract as src
from layers.GroupedOps import check_delayed as delayed
from layers.GroupedOps import check_experts as experts

HEADER = """-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedOpsExperts
import GroupedOpsDelayed

namespace GroupedOps.Postponed

def extracted {X Y W S : Type} [Add Y] [Add W] (k : Kernels X Y W S)
    (q : Quantized.Ops X Y W) (c : Config) (p : Params X Y W S)
    (prior : Bool) (old : W) : Delayed.Trace X Y W S where
"""


def split(a, b, out, quantization_params, out_dtype, *args, **kw):
    return experts.split(a, b, out, quantization_params, out_dtype, *args, **kw)


def main():
    cap = experts.Capture()
    jobs = delayed.Capture(cap.methods, split)
    flags = "bias scaled dw fuse overwrite graph prior".split()
    runs = 0
    cases = []
    with patch.object(src, "load", jobs.methods):
        for bits in product(src.BITS, repeat=len(flags)):
            c = NS(**dict(zip(flags, bits)))
            results = set()
            for cap.kind, sw, sb, cap.pre_x, cap.pre_g in experts.profiles(c):
                results.add(jobs.trace(c, sw, sb))
                runs += 1
            (result,) = results
            cases.append(result)
    lines = [HEADER.rstrip()]
    cols = [src.branch(col, flags).replace("c.prior", "prior") for col in zip(*cases)]
    lines.append("  now := ⟨" + ", ".join(cols[:6]) + "⟩")
    keys = "pending grad hooks mainAfter gradAfter hooksAfter remaining secondPop".split()
    for key, expr in zip(keys, cols[6:], strict=True):
        lines.append(f"  {key} := {expr}")
    Path("ExtractedGroupedOpsPostponed.lean").write_text(
        "\n".join([*lines, "end GroupedOps.Postponed", ""])
    )
    print(f"Quantized delayed GroupedLinear: {runs} training profiles")


if __name__ == "__main__":
    main()
