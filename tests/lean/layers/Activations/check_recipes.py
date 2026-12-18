# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute activation metadata paths between block-quantized GEMM stages."""

from pathlib import Path

import blocks
from layers.Activations.correctness import run, setup
from layers.Activations.ops_meta import BITS, profile


def main():
    env, ops = setup()

    def trace(c, fake):
        c.activation = "bf16"
        c.grad = c.nonTN = c.qdx = c.qout = True
        return run(env, c, fake)

    axes = dict(
        source=("native", "fp32", "quantized"),
        cache=BITS,
        qdy=BITS,
        blocks=BITS,
        op=ops,
        format=blocks.RECIPES,
    )
    body = profile("ActivationBlocks", axes, ("out", "aux", "saved", "dx"), trace)
    Path("ExtractedActivationsRecipes.lean").write_text("import Metadata\n\n" + body + "\n")


if __name__ == "__main__":
    main()
