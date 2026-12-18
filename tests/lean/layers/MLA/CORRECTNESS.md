<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fused MLA query up-projection

`backward_adjoint` proves that the Python backward of
`FusedMLAQUpProjFunction` with `FusedMLAQUpProjRopeQuant` gives the adjoint
of the local differential in [MLACorrectness.lean](MLACorrectness.lean).
The directions vary input, gamma and weight together. RoPE tables are
fixed. The proof composes three local adjoint laws with
[projection_correct](MLA.lean). Encoding and output quantization use
straight-through derivatives. The projection uses the encoded activation.
This idealization excludes rounding and the derivative of discrete codes.
For fused or delayed weights the theorem requires the committed increment
after draining to be the child's logical gradient. The trace checks the
queue pop and destination of the GEMM. It does not prove a native write.

## Metadata boundary

Neither wrapper registers a separate fake function. [correctness.py](correctness.py)
executes both Python wrappers twice per [profile](README.md). One run enters
the actual Linear backward implementation at the delegated call, the
other substitutes Linear's actual fake helper on tensor specs. The proof
covers these helper interfaces. It makes no claim that Dynamo admits MLA.
The abstract native contracts supply contiguous normalization buffers,
FP32 statistics, MXFP8 storage, projection outputs, rotary and GEMM
metadata. `query_and_saves` independently specifies both query payloads,
both scale layouts and all seven saved slots. `real_gradients` checks
the three output slots of interest, including the absent weight gradient.
Python checks the other 15 entries are absent.

`fake_matches_real` holds with delay off for both settings of fused
accumulation. `delayed_unfused` proves a boundary case. With delayed
computation and no fusion, the implementation queues a GEMM and returns
no weight gradient. The helper fake reports a weight-shaped tensor.
Linear's own compilation guard excludes a nonempty weight store and fused
accumulation. MLA directly calls the real helper.
