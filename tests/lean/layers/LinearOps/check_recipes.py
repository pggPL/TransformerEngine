# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Execute both metadata paths with block-quantized GEMM operands."""

from pathlib import Path

import blocks
from layers.Activations.ops_meta import BITS, profile
from layers.LinearOps.correctness import run, setup


def main():
    env = setup()

    def trace(c, fake):
        c.nonTN = True
        c.activation = "bf16"
        return run(env, c, fake)

    axes = dict(
        grad=("disabled", "bias", "input", "weight", "both"),
        recipe=("normal", "high", "restore"),
        mode=("local", "column", "row", "colSP", "rowSP"),
        route=("basic", "linear", "separate", "fusion"),
        amp=BITS,
        format=blocks.RECIPES,
    )
    body = profile(
        "LinearOpsBlocks", axes, "out auxX auxW savedX savedW qdy db dx dw".split(), trace
    )
    Path("ExtractedLinearOpsRecipes.lean").write_text("import Metadata\n\n" + body + "\n")


if __name__ == "__main__":
    main()
