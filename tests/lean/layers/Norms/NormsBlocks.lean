-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsBlocks

namespace NormBlocks
open LinearMeta

private def count (n size : Nat) := (n + size - 1) / size
private def pad (n size : Nat) := count n size * size

private def blockShape (m n : Nat) (two : Bool) :=
  if two then [count m 128, pad (count n 128) 4] else [count n 128, pad m 4]

private def mxShape (m n group : Nat) := [pad m 128, pad (count n group) 4]

def reference (d : Dims) (recipe : Recipe) (col : Bool) : Slot :=
  let m := d.s
  let n := d.n
  let buf (name : BufferName) (dims : List Nat) (ty : DType) : Buffer :=
    ⟨name, dense dims, ty, d.device⟩
  let both := fun (xs : List Buffer) => if col then xs else []
  let out := Slot.quantized [m,n] .bf16 d.device
  let block (two : Bool) := out .float8_blockwise .output (
    [buf .rowwise_data [m,n] .u8, buf .rowwise_scale_inv (blockShape m n two) .fp32] ++
    both [buf .columnwise_data [n,m] .u8, buf .columnwise_scale_inv (blockShape n m two) .fp32])
  let fp4 (amax : List Buffer) := out .nvfp4 .output (
    [buf .rowwise_data [m,n / 2] .u8, buf .rowwise_scale_inv (mxShape m n 16) .u8] ++
    both [buf .columnwise_data [n,m / 2] .u8, buf .columnwise_scale_inv (mxShape n m 16) .u8] ++
    amax)
  let maxima (r c : Nat) := [buf .amax_rowwise [r] .fp32] ++ both [buf .amax_columnwise [c] .fp32]
  match recipe with
  | .block1 => block false
  | .block2Input => block true
  | .mx4 => .plain (dense [m,n]) .bf16 d.device
  | .mx8 => out .mxfp8 .output (
      [buf .rowwise_data [m,n] .u8, buf .rowwise_scale_inv (mxShape m n 32) .u8] ++
      both [buf .columnwise_data [m,n] .u8,
        buf .columnwise_scale_inv (mxShape n m 32).reverse .u8])
  | .nv4 => fp4 (maxima 1 1)
  | .nvRow => fp4 (maxima m n)
  | .nvSingle => fp4 []

theorem layout_correct (d : Dims) (r : Recipe) (col : Bool) :
    eager d r col = reference d r col ∧ real d r col = reference d r col ∧
    fake d r col = reference d r col := by
  cases r <;> cases col <;> exact ⟨rfl, rfl, rfl⟩

#print axioms layout_correct

end NormBlocks
