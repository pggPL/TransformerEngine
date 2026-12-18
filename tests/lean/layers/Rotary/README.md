<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# RotaryPositionEmbedding

The extractor runs the constructor at the effective rotary width and traces
`forward` on symbolic position and frequency coordinates. `frequency` proves
the angle formula with offset, disabled interpolation, fixed interpolation
and dynamic scaling beyond the configured threshold. `pairing` proves that
each channel below the half-width shares its angle with the right partner
in both output layouts.

The profiles use a full positive even rotary width. They assume the arange,
outer product, concatenation and stacking contracts, positive base, lengths
and factors, and exact real arithmetic. They exclude truncation of fractional
rotary widths, subsequent rotation kernels and floating-point rounding.
