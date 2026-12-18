-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedRegistration

namespace Registration

def slots : Op → Nat × Nat
  | .linear => (2, 4)
  | .layernorm_linear => (3, 8)
  | .layernorm_mlp => (4, 14)
  | .fused_attn => (2, 14)

def restored : Op → List String
  | .linear => ["inputmat", "weight_fp8", "saved_weight", "bias"]
  | .layernorm_linear =>
      ["inputmat", "weight_fp8", "saved_weight", "bias", "ln_weight", "ln_out", "mu", "rsigma"]
  | .layernorm_mlp =>
      ["inputmat", "ln_weight", "ln_out", "fc1_weight_fp8", "fc1_weight", "fc1_bias",
       "fc1_out", "fc1_out_without_bias", "act_out", "fc2_weight_fp8", "fc2_weight",
       "fc2_bias", "mu", "rsigma"]
  | .fused_attn =>
      ["q_fp8", "k_fp8", "v_fp8", "out_fp8", "q", "k", "v", "out", "cu_seqlens_q",
       "cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded", "softmax_stats",
       "rng_state", "aux_bias", "aux_softmax_offset", "packed_qkv", "packed_kv"]

def incoming : Op → List String
  | .layernorm_linear | .layernorm_mlp => ["grad_output", "grad_ln_out"]
  | _ => ["grad_output"]

def targets : Op → List String
  | .linear => ["weight", "inp", "bias"]
  | .layernorm_linear => ["inp", "ln_weight", "ln_bias", "weight", "bias"]
  | .layernorm_mlp =>
      ["inp", "ln_weight", "ln_bias", "fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias"]
  | .fused_attn => ["q", "k", "v", "attn_bias", "softmax_offset", "packed_qkv", "packed_kv"]

def bindSlots {α : Type} (route : List (String × Nat)) (values : Nat → α) :=
  route.map fun (name, pos) => (name, values pos)

theorem forward (op : Op) :
    (observed op).outputs = List.range (slots op).1 ∧
    (observed op).setupOutputs = (observed op).outputs ∧
    (observed op).setupSaved = List.range' (slots op).1 (slots op).2 := by
  cases op <;> exact ⟨rfl, rfl, rfl⟩

theorem backward {α β : Type} (op : Op) (savedAndIncoming : Nat → α) (grads : Nat → Option β) :
    let fields := restored op ++ incoming op
    bindSlots (observed op).backwardArgs savedAndIncoming =
      fields.zip ((List.range fields.length).map savedAndIncoming) ∧
    bindSlots (observed op).inputGradients grads =
      (targets op).zip ((List.range (targets op).length).map grads) := by
  cases op <;> exact ⟨rfl, rfl⟩

theorem agree {α : Type} (op : Op) (real fake : Nat → Option α)
    (h : ∀ i < (targets op).length, real i = fake i) :
    bindSlots (observed op).inputGradients real =
      bindSlots (observed op).inputGradients fake := by
  rw [(backward op real real).2, (backward op real fake).2]
  exact congrArg ((targets op).zip) (List.map_congr_left fun i hi => h i (List.mem_range.mp hi))

#print axioms forward
#print axioms backward
#print axioms agree
end Registration
