-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedElementwiseAdmission
import ElementwiseCorrectness
import Elementwise

namespace ElementwisePublic

theorem partition (c : Shard) :
    constructed c = if c.tp && !c.one && !c.divisible then none else some (c.tp && !c.one) := by
  rcases c with ⟨t, o, d⟩
  cases t <;> cases o <;> cases d <;> rfl

def ValidConfig (s : Shard) (c : Call) : Prop :=
  ¬c.extra ∧ ¬c.kw ∧ (c.kind = .Bias →
    (s.tp → ¬s.one → s.divisible) ∧ ¬c.onMeta ∧ (c.jit → c.xDense ∧ c.bDense))

def PythonAccepts (s : Shard) (c : Call) : Prop :=
  (c.kind = .Bias → (constructed s).isSome) ∧ allowed c

theorem valid_iff_python (s : Shard) (c : Call) :
    ValidConfig s c ↔ PythonAccepts s c := by
  simp only [ValidConfig, PythonAccepts, partition, allowed]
  grind [Kind]

def needsBackward (f : Flags) :=
  f.grad && (f.dx || (decide (f.kind = .Bias) && f.db))

theorem public_gradients (f : Flags) :
    active f = needsBackward f ∧
    aliasesInput f = (decide (f.kind = .Dropout) && !f.train) ∧
    aliasesGrad f = (needsBackward f &&
      (decide (f.kind = .Bias) || (decide (f.kind = .Dropout) && !f.train))) ∧
    hasDB f = (needsBackward f && decide (f.kind = .Bias)) ∧
    saved f = (needsBackward f && decide (f.kind = .Dropout) && f.train) ∧
    packed f = (saved f && f.low && f.aligned) ∧
    compiled f = (f.jit && needsBackward f && decide (f.kind = .Bias)) := by
  cases h : f.kind <;>
    simp [active, aliasesInput, aliasesGrad, hasDB, compiled, saved, packed, needsBackward, h] <;>
    grind

theorem unfused_failure_iff (c : Endpoint) :
    returns c = false ↔ c.train ∧ c.one := by
  simp only [returns]
  grind

open TEElementwise

theorem public_correct {m : ℕ} (x dy : Vec m) (b : ℝ) (s : Shard) (c : Call)
    (valid : ValidConfig s c) (kind : c.kind = .Bias) (d : LinearMeta.Dims) :
    let f : Flags := ⟨c.kind, true, true, true, true, true, true, c.jit⟩
    let a : BiasMeta.Config := ⟨.bf16, .bf16, false, false, false, false, true⟩
    PythonAccepts s c ∧ hasDB f ∧ aliasesGrad f ∧ compiled f = c.jit ∧
    BiasMeta.real a d = BiasMeta.fake a d ∧
    BiasMeta.overrideSlot (BiasMeta.fake a d).dx = none ∧
    bias (fun g q => (∑ i, g i, q g)) id x dy b false false false =
      ((fun i => x i + b), dy, ∑ i, dy i) := by
  refine ⟨(valid_iff_python s c).mp valid, ?_, ?_, ?_, BiasMeta.metadata _ _, rfl, ?_⟩
  · rw [(public_gradients _).2.2.2.1, kind]
    rfl
  · rw [(public_gradients _).2.2.1, kind]
    rfl
  · rw [(public_gradients _).2.2.2.2.2.2, kind]
    simp [needsBackward]
  · rfl

def eagerKind : BiasMeta.Extra → Kind
  | .Dropout => .Dropout
  | .ConstantScale => .ConstantScale

open OpsMeta in
theorem public_eager {T : Type} {p : Ops T} {view : T → Info} (h : Contracts p view)
    (op : BiasMeta.Extra) (c : Call) (valid : ValidConfig ⟨false, true, true⟩ c)
    (kind : c.kind = eagerKind op) (train low aligned : Bool) (x dy : T) :
    let f : Flags := ⟨c.kind, true, true, false, train, low, aligned, c.jit⟩
    allowed c ∧ active f ∧ compiled f = false ∧
    run p view x x dy (BiasMeta.eager op train (low && aligned)) =
      [some (if aliasesInput f then view x else (view x).fresh),
       some (if aliasesGrad f then view dy else (view dy).fresh)] ++
      (if c.kind = .Dropout then
         [if saved f then some (if packed f then ⟨.packed, .u8, (view x).device, .fresh⟩
           else (view x).fresh) else none]
       else []) := by
  refine ⟨((valid_iff_python _ c).mp valid).2, ?_⟩
  rw [BiasMeta.eager_correct h]
  simp only [(public_gradients _).1, (public_gradients _).2.2.2.2.2.2,
    (public_gradients _).2.1, (public_gradients _).2.2.1, (public_gradients _).2.2.2.2.1,
    (public_gradients _).2.2.2.2.2.1, kind]
  cases op <;> cases train <;> simp [eagerKind, needsBackward, BiasMeta.expected]

theorem public_dropout {M : Type} (fwd : ℝ → ℝ → ℝ × M) (bwd : ℝ → M → ℝ → ℝ)
    (draw : ℝ → ℝ) (p x dy : ℝ) (kernel : DropoutContract fwd bwd draw p)
    (train low aligned jit : Bool) :
    let f : Flags := ⟨.Dropout, true, true, false, train, low, aligned, jit⟩
    dropout fwd bwd draw x dy p train low aligned =
      scale x dy (if saved f then gain draw p else 1) := by
  rw [dropout_correct _ _ _ _ _ _ _ kernel]
  simp [(public_gradients _).2.2.2.2.1, needsBackward]

#print axioms public_correct
#print axioms public_eager
#print axioms public_dropout
#print axioms partition
#print axioms valid_iff_python
#print axioms public_gradients
#print axioms unfused_failure_iff
end ElementwisePublic
