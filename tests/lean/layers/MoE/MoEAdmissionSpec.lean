-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MoE.Admission

inductive Field where
  | top_k | hidden_dim | num_local_experts | max_tokens_per_rank
  | recv_capacity_per_rank | alignment | payload_dtype | zero_copy
  | dispatch_fwd_quant_recipe | combine_bwd_quant_recipe | ep_group | drop_on_overflow

structure Request where
  chunkBool : Bool
  chunkInt : Bool
  chunk : Int
  config : Bool
  zeroCopy : Bool
  buffer : Bool
  agrees : Field → Bool
  dispatchTensor : Bool
  dispatchQuant : Bool
  dispatchBF : Bool
  payloadAgrees : Bool
  dispatchRank : Nat
  hidden : Nat
  last : Nat
  dispatchDevice : Bool
  indexDevice : Bool
  weightDevice : Bool
  weightsFP : Bool
  combineBF : Bool
  combineRank : Nat
  handleU8 : Bool
  handleDevice : Bool
  countsI64 : Bool
  countsDevice : Bool
  train : Bool
  gradTensor : Bool
  gradQuant : Bool
  gradBF : Bool

def ValidConfig (c : Request) : Prop :=
  c.chunkBool = false ∧ c.chunkInt ∧ 0 ≤ c.chunk ∧
  c.config ∧ c.zeroCopy = false ∧ c.buffer ∧ (∀ k, c.agrees k) ∧
  c.dispatchTensor ∧ c.dispatchQuant = false ∧ c.dispatchBF ∧ c.payloadAgrees ∧
  c.dispatchRank = 2 ∧ c.last = c.hidden ∧ c.dispatchDevice ∧
  c.indexDevice ∧ c.weightDevice ∧ c.weightsFP ∧
  c.combineBF ∧ c.combineRank = 2 ∧ c.handleU8 ∧ c.handleDevice ∧
  c.countsI64 ∧ c.countsDevice ∧
  (c.train → c.gradTensor ∧ c.gradQuant = false ∧ c.gradBF)

def ValidAlignment (z : Int) : Prop :=
  0 ≤ z ∧ (z.toNat ≤ 1 ∨ (z.toNat &&& (z.toNat - 1)) = 0)

end MoE.Admission
