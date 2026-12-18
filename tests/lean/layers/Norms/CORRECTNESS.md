<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNorm and RMSNorm registration

[correctness.py](correctness.py) runs each public class and its
`ops.basic` parent through the [single-operation fuser](FUSER.md),
including argument packing, both registered implementations, context
setup, saved tensors, autograd backward and parameter routing. It
compares both gamma conventions. The eight schedules cover eager,
compiled fallback, and real and fake dispatch with forward, backward
or both registered. Missing registrations are injected independently.

`NormChecks.dispatch` proves that every extracted schedule meets
`expected` over symbolic dimensions. `same_metadata` compares the two
registered implementations directly. Training saves an input alias
or converted copy, a row statistic for RMSNorm or two for LayerNorm,
and the effective dtype. The proof checks output, input gradient and
parameter gradients including absence of an RMSNorm bias. It distinguishes
the number of saved tensors cleared in eager mode from the compiled count.
The proxy records `clear_tensor_data` requests and protects inputs,
parameters, upstream gradient and output. It does not model allocator reuse.

The profiles have two leading dimensions, one or two normalized dimensions,
FP32 input and parameters, optional BF16 autocast, training or inference,
and independently dense or quantized input and cotangent. The assumed
kernel metadata is dense, with FP32 statistics and gradients at compute
precision before autograd accumulation. `admission` checks the priority
of keyword, compiled noncontiguity and incompatible-shape errors at
`pack_forward_args` using short-rank and mismatched-suffix witnesses.
Successful packing alone says nothing about a strided kernel invocation.

`quantized_output` covers an additional forward profile at
`fuser_forward` with a downstream internal current-scaling FP8 quantizer,
BF16 autocast, rowwise usage and optional columnwise usage.
[correctness_fp8.py](correctness_fp8.py) follows the kernel result through
the storage's `view` and `_view_transpose`, and the fake through the
quantizer's `inner_tensor_specs` and allocation. It checks matching
data, optional transpose and scale buffers, the following saved slots,
and isolation of the caller's quantizer from usage updates. Dimensions
are positive. A two-axis normalized suffix uses the singleton branch
when its first axis equals one and the symbolic branch for `d.n > 1`.
The kernel contract supplies a separate transpose exactly for columnwise
usage without non-TN support. The storage constructor and flattening
protocol are fixtures.

`registered_derivative` uses gradient presence in the fake trace and
the normalized dimensions to specialize the [value proof](README.md)
to the active training path. The value trace and registration trace are
separate. Their connection relies on the checked preservation of arguments
and results and the same compute implementation. The derivative applies
to effective real operands for positive epsilon under the native contracts.
The trusted boundary includes symbolic execution, tensor operations,
dequantization and casts. CPU offload, other output formats, ONNX,
multi-operation fusion, Dynamo compilation and finite precision are outside
this theorem.

## Admission and gradient requests

`NormPublic.valid_iff_python` uses separate projections of the public
constructor and `forward`. [check_admission.py](check_admission.py)
replays all 64 constructor combinations and all 256 invocation combinations
in the projected domain. It checks both public class names and the
`ops.basic` classes, including deprecated arguments, flag presence,
meta-device reset, extra arguments, shape and compile guards. The forward
profile fixes a seven-element normalized axis. Additional setup checks
cover scalar and dictionary SM margins, both gamma initializations, FP16,
BF16, FP32 and the legacy sequence-parallel attribute on parameters.
This attribute requests no collective in either class. The model assumes
successful allocation and PyTorch parameter replacement on reset.

`tape_correct` proves the fuser's actual context activity, number saved
and returned gradients for all 32 layer and gradient request masks.
Eager and registered real and fake traces must agree. Either a trainable
bias or a trainable weight suffices to activate backward with a frozen
input. The function can return additional gradients. Under PyTorch's
masking of unrequested slots, `delivery` and `delivered_derivative` give
the gradients paired with directions restricted to requested operands.
`public_correct` combines the projected admission result with the value
proof under its kernel contracts. The projections assume that the other
profile axes do not change the extracted branch logic. They do not execute
the full product of arbitrary Python arguments.

## Mixed precision

[check_precision.py](check_precision.py) executes 5,184 training
profiles over both operations and both entry points. FP16, BF16 and
FP32 parameter, input and cotangent dtypes vary independently, with
autocast off, FP16 or BF16. Input and cotangent storage vary independently.
It runs contiguous inputs with eager and both registered paths and adds
a strided eager profile. The cotangent has a noncontiguous source.
Each projected observation must agree for all remaining choices.

`NormPrecision.computation` proves that output, saved input, context,
raw input gradient and parameter gradients use the effective autocast
or parameter dtype. `alias_iff` and `release` distinguish original
inputs from fresh casts, contiguous copies and decoded tensors. These
are logical metadata results under the primitive contracts for supported
dtype conversions. They make no assertion about hardware support for
every quantized logical dtype or the eventual PyTorch leaf dtype.

`NormPublic.accumulated` gives the final ordinary parameter-gradient
buffers from arbitrary prior contents under a single additive write
per delivered gradient. `accumulated_derivative` starts with zeros
and proves that the paired final buffers give the parameter derivative
of the summed loss for any finite list of microbatches with fixed
parameter values, request mask and normalization convention. This
assumes exact addition by PyTorch without hooks or reordered writes.
The modules have no delayed weight-gradient queue, fused main-gradient
write or quantized weight cache.

## Downstream block quantizers

[check_blocks.py](check_blocks.py) follows each normalization's output
from `fuser_forward` through eager, registered real and registered fake
paths. It checks 336 profiles for the two operations and both entry
points, varying training, columnwise usage and seven downstream
quantizers. The input is a symbolic matrix with FP32 parameters and
BF16 autocast. The registered paths check flattened payload identity
and position before the saved tensors.

`NormBlocks.layout_correct` proves the ordered dense buffer shapes,
strides, dtypes and device against explicit padding formulas. The
profiles include 1D and 2D float8 blocks, MXFP8 and three NVFP4 amax
layouts. The MXFP4 probe yields a plain output at this boundary. The
native side assumes the [Linear block layout contract](../../blocks.py),
with positive sizes divisible by 128 and no transpose of the outer
matrix. The fake side runs the quantizers' Python tensor specifications.
Storage flattening and quantizer metadata construction are fixtures.
This check excludes numerical values, native support for each profile
and a downstream consumer's own conversions.

## Combined training result

[check_training.py](check_training.py) translates both rank and suffix
guards from `pack_forward_args`. `NormTraining.shape_iff` proves that
this test accepts exactly suffix matches for arbitrary shapes with
nonempty weight rank. On 6,144 constructor and invocation combinations
it compares the public call to the two admission projections, including
the failing stage. These probes use FP32 defaults, two leading axes,
one or two normalized axes and shape-mismatch witnesses. `Config.legacy`
restricts the deprecated integer `hidden_size` to a single axis.
The extractor also runs 12,288 combinations of
registration schedules, gradient masks, layer and entry point, gamma
mode, autocast, normalized rank and quantized input and cotangent.
For each it compares the mask-sensitive observations with the
registration trace at the effective activity level.

`NormTraining.training_iff` combines the constructor and invocation
guards, two leading dimensions, nonempty gradient demand, tensor
element count, metadata, saved count, values and delivered derivative.
It specializes the above projection assumptions to contiguous logical
inputs, default FP32 parameters, optional BF16 autocast and positive
dimensions with one or two normalized axes. Input matrices
contain effective real operands. The eight paths use the same
numerical compute contracts.

ONNX export is outside this result. In a separate CPU check of
`te.export.onnx_export(True)`, both public classes matched PyTorch for
shape `(1,2)` with normalized shape `(2,)`. With input `[0,2]` reshaped
to `(1,2,1)`, normalized shape `(2,1)` and epsilon one, LayerNorm raised
a weight-shape error. RMSNorm produced 0.894427 at the second element
versus 1.154701 from `torch.nn.functional.rms_norm`. Both export paths
select just the last axis. This checks Python export mode only.

## Multi-axis block output discrepancy

[check_reshape.py](check_reshape.py) uses the same block contract but
also executes the storage's own `view`. For an input shaped
`(m,p,n)` normalized over `(p,n)`, the native call sees a matrix
of shape `(m,p*n)`. `NormReshape.storage_iff` characterizes the
extracted inner-axis restrictions on restoring the original shape.
For positive `n`, the blocked storage requires `p=1`. Two-dimensional
float8 block storage additionally requires `m=1`. The unquantized
MXFP4 fallback bypasses those restrictions.

`agreement_iff` compares the actual Python dispatches over 336
profiles with rowwise-only usage, `m=n=128` and `p` one or two.
The real and eager calls agree. The fake returns a packed result
even where the real path raises at `view`. For example with an
internal MXFP8 quantizer and `p=2`, the storage cannot view width
256 as 128. This is a counterexample at the Python boundary assuming
the kernel returns the contracted matrix storage. These tests run
without an actual GPU kernel, hardware checks, downstream GEMM or
graph lowering. The storage constructors use buffer fixtures.

A CPU control with matching installed Python sources called both
classes' actual `forward_compute_fake` and independently constructed
an `MXFP8TensorStorage` with byte buffers of the indicated shapes.
The fake accepted both `p` values. Storage `view` succeeded for one and
raised the inner-dimension error for two.

## CPU offload markers

[check_offload.py](check_offload.py) executes the offload selectors
and marker helpers from both CPU offload implementations. Its 192
profiles cover LayerNorm, RMSNorm and L2Normalization with dense or
quantized operands. `NormOffload.dispatch` proves that active offload
selects fallback for both passes. When legacy offload is active,
debug mode rejects marking during training. With debugging disabled
it marks every saved tensor. The current implementation does no work
in this helper.
The checks model the debug flag only at this guard and exclude actual
offload transfers, synchronization and PyTorch saved tensor hooks.
