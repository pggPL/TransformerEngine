<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Attention layout and cache operators

`kv.py` executes the real and fake registrations from `attention/custom_ops.py`
and `attention/dot_product_attention/utils.py` separately on symbolic tensors.
For the real calls a restricted reader interprets the size expressions, shape
vectors, scalar types and ATen allocations in `csrc/extensions/attention.cpp`.
`AttentionKV.real_metadata` and `fake_metadata` check both results against the
independent `expected` specification. Shapes, strides, offsets in elements,
dtype, device, saved state and optional gradient slots are compared.

| Namespace | Operators | Checked behavior |
|---|---|---|
| `te_kv_cache` | `copy_to_kv_cache` | No tensor result. The declared mutation slots and native destinations are K and V at zero-based positions 2 and 3. |
| `te_kv_cache` | `convert_bshd_to_thd`, `convert_thd_to_bshd` | Dense outputs of shape `[T,H,D]` and `[B,S,H,D]`. These three cache operators have no registered backward. |
| `te_attention` | `convert_thd_to_bshd`, `convert_bshd_to_thd` | Both `.apply` wrappers, setup and backward for dense and strided inputs and cotangents. |
| `te_attention` | `fa_prepare_fwd`, `fa_prepare_bwd` | Packed buffers and the forward and backward views returned by `_PrepareQKVForFA` in `backends.py`. |

The training conversions save the same int32 cumulative lengths of shape
`[B+1]` and either `T` or `B,S`. The real path requires contiguous tensors
at the native boundary. `inverse_gradient` checks that the backward metadata
matches the reverse conversion and only the data argument receives a gradient.

FlashAttention preparation uses a Q view into contiguous `sbh3d` storage.
Splitting `[3,B,S,H,D]` and squeezing yields dense views with offsets
`i*B*S*H*D` for `i = 0,1,2`. Given contiguous cotangents, backward splits
`[S,B,H,3D]` into views with strides `[B*H*3D,H*3D,3D,1]` and offsets
`i*D`. The wrapper saves no tensors. Assume the caller's fast path with
`D = 128`, `B*S ≥ 512` and FP16 or BF16.

## Assumptions

`fake_real` proves equality of the complete reports exactly when the modeled
input device equals the current CUDA device at allocation. Fake allocations
inherit the input device. The native `at::CUDA` allocations use the current
device. Establishing this condition in the dispatcher is outside the proof.

Assume supported CUDA dtypes and positive dimensions, valid unpadded cumulative
lengths, no integer overflow, and the usual ATen allocation and view semantics.
The cache trace checks argument forwarding for BSHD, SBHD and THD with both
paging flags, assuming distinct format codes and the native cache write contract.
The registration harness, C++ reader and symbolic tensor operations are trusted.
These checks do not establish CUDA data movement, cache contents, numerical
adjoints, or behavior for invalid inputs.
