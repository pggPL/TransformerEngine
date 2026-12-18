# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute Bias at a block quantizer boundary."""

from pathlib import Path

import blocks
from layers.Activations.ops_meta import BITS, DTYPES, profile
from layers.Elementwise.correctness import run, setup


def main():
    env = setup()

    def trace(c, fake):
        c.nonTN = c.fp8 = c.quantize = True
        return run(env, c, fake)

    axes = dict(activation=DTYPES, bias=DTYPES, vector=BITS, override=BITS, format=blocks.RECIPES)
    body = profile("BiasBlocks", axes, ("out", "dx", "db"), trace)
    Path("ExtractedElementwiseRecipes.lean").write_text("import Metadata\n\n" + body + "\n")


if __name__ == "__main__":
    main()
