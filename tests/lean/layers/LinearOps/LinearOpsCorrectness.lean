-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LinearOps
import ExtractedLinearOpsCorrectness

namespace LinearOpsMeta
open LinearMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def present : Slot → Bool
  | .absent => false
  | _ => true

def linearBackward : Grad → Bool
  | .input | .weight | .both => true
  | _ => false

def weightBackward : Grad → Bool
  | .weight | .both => true
  | _ => false

def biasBackward : Route → Bool
  | .separate | .fusion => true
  | _ => false

theorem deliveries (c : Config) (d : Dims) :
    present (fake c d).dx = linearBackward c.grad ∧
    present (fake c d).dw = weightBackward c.grad ∧
    present (fake c d).db = (biasBackward c.route && decide (c.grad ≠ .disabled)) := by
  rcases c with ⟨a,m,r,_,g,h,_⟩
  refine ⟨?_, ?_, ?_⟩
  · cases a <;> cases m <;> cases g <;> rfl
  · cases a <;> cases g <;> rfl
  · cases a <;> cases r <;> cases g <;> cases h <;> rfl

def computeType : Activation → DType
  | .bf16 => .bf16
  | .fp16 => .fp16
  | .fp32 => .fp32

def outputRows (d : Dims) : Mode → Nat
  | .colSP => d.s * d.p
  | .rowSP => d.s / d.p
  | _ => d.s

def restoredRows (d : Dims) : Mode → Nat
  | .colSP => d.s * d.p / d.p
  | .rowSP => d.s / d.p * d.p
  | _ => d.s

theorem output (c : Config) (d : Dims) :
    (fake c d).out = .plain (dense ([outputRows d c.mode] ++ d.mid ++ [d.n]))
      (if c.amp && biasBackward c.route then .fp32 else computeType c.activation) d.device := by
  rcases c with ⟨a,m,r,_,_,h,_⟩
  cases a <;> cases m <;> cases r <;> cases h <;> rfl

theorem bias_layout (c : Config) (d : Dims) :
    (fake c d).db = (if biasBackward c.route && decide (c.grad ≠ .disabled) then
      .plain (dense [d.n]) (if c.amp then .fp32 else computeType c.activation) d.device
      else .absent) := by
  rcases c with ⟨a,_,r,_,g,h,_⟩
  cases a <;> cases r <;> cases g <;> cases h <;> rfl

theorem gradient_layout (c : Config) (d : Dims) (positive : 0 < d.p)
    (divides : c.mode = .rowSP → d.p ∣ d.s) :
    (fake c d).dx = (if linearBackward c.grad then
      .plain (dense ([d.s] ++ d.mid ++ [d.k])) (computeType c.activation) d.device else .absent) ∧
    (fake c d).dw = (if weightBackward c.grad then
      .plain (dense [d.n, d.k]) (computeType c.activation) d.device else .absent) := by
  have rows : restoredRows d c.mode = d.s := by
    cases hm : c.mode
    · rfl
    · rfl
    · rfl
    · exact Nat.mul_div_cancel d.s positive
    · exact Nat.div_mul_cancel (divides hm)
  constructor
  · rw [← rows]
    rcases c with ⟨a,m,_,_,g,_,_⟩
    cases a <;> cases m <;> cases g <;> rfl
  · rcases c with ⟨a,_,_,_,g,_,_⟩
    cases a <;> cases g <;> rfl

#print axioms gradient_layout
#print axioms bias_layout
#print axioms output
#print axioms metadata
#print axioms deliveries
end LinearOpsMeta

namespace LinearOps
open TELinear Joint

theorem accumulation {m n k : ℕ} {t : Tex n k} (ht : TexContracts t)
    (c : Flags) (q : Quantizers m n k) (old : Mat n k) (xs : List (Inputs m n k))
    (dw : c.dw = true) (main : c.main = true) (add : c.overwrite = false) :
    xs.foldl (fun w a => (extracted t c a q w).main) old =
      old + (xs.map (fun a => delta c a q)).sum := by
  induction xs generalizing old with
  | nil => simp
  | cons a xs ih =>
    rw [List.foldl_cons, ih]
    simp [main_write ht, reference, dw, main, add, add_assoc]

#print axioms accumulation
end LinearOps
