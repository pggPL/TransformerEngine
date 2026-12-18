-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ConversionsAdmission
import ConversionsRecipes
import ConversionsCorrectness
import ExtractedConversionsTraining

namespace L2Public
open TEConversions L2Checks LinearMeta

theorem training_iff (ctor : Constructor) (seed : Nat) (c : Call) (dense : c.strided = false)
    (d : Dims) (gradQ bf16 : Bool)
    {k : Ops (Vec d.n) ℝ} (h : Arithmetic k) (decode : Vec d.n → Vec d.n)
    (x u g : Fin (d.s * d.k) → Vec d.n) {eps : ℝ} (he : 0 < eps) :
    let a := (observed c).backward
    let m : L2Checks.Flags := ⟨a,c.quantized,gradQ,bf16⟩
    let flags : TEConversions.Flags := ⟨a,c.quantized,gradQ,false,false,false,false⟩
    (!c.extra && !c.keyword && c.enabled && c.inp) = true ↔
    (observed c).ok = true ∧ a = true ∧ (observed c).saved = 2 ∧
    (warmup seed ctor).finalState = seed ∧
    (∀ fw bw fakeSide, execute c.compile fw bw fakeSide m d = expected c.compile m d) ∧
    real m d = fake m d ∧
    (∀ i, l2 k decode flags (x i) (g i) eps =
      let xi := if c.quantized then decode (x i) else x i
      let gi := if gradQ then decode (g i) else g i
      (normalize xi eps, some (gradient xi gi eps))) ∧
    HasDerivAt (fun t => ∑ i, dot (if gradQ then decode (g i) else g i)
        (normalize (shift (if c.quantized then decode (x i) else x i) (u i) t) eps))
      (∑ i, dot ((l2 k decode flags (x i) (g i) eps).2.getD 0) (u i)) 0 := by
  intro a m flags
  have act : (!c.extra && !c.keyword && c.enabled && c.inp) = a := by
    simp [a, L2Public.admission, ValidConfig, dense]
  rw [act]
  constructor
  · intro ht
    have ok : ValidConfig c = true := by
      simp only [a, L2Public.admission, Bool.and_eq_true] at ht
      exact ht.1.1
    refine ⟨(valid_iff_python ..).mp ok, ht, ?_, ?_, fun _ _ _ => dispatch ..,
      same_metadata .., ?_, matrix_derivative h c ht decode x g u gradQ he⟩
    · simp only [a, L2Public.admission] at ht
      simp only [L2Public.admission, ht, ↓reduceIte]
    · rw [warmup_restores]
    · intro i
      simp [l2_correct h, flags, ht]
  · exact fun obs => obs.2.1

#print axioms training_iff
end L2Public

namespace QuantizeTraining
open QuantizePublic

def demand (c : Call) := !c.extra && !c.keyword && c.enabled && c.inp

def selected (c : Call) : Status :=
  if c.backward && !c.override && !c.gradQ then .quantized else .pass

theorem demand_iff (c : Call) : demand c = true ↔ run c = selected c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _, _, _ | _, _ | _, _, _ | _⟩ <;>
    simp [demand, run, selected]

theorem training_iff {X : Type} (c : Call) (f : Family) (p : Precision) (bw : Bool)
    (precision : c.override = (p != .normal)) (q : Slot → X → X) (x g : X) :
    let settings : TEConversions.Flags :=
      ⟨true,c.inputQ,c.gradQ,true,c.override,c.forward,c.backward⟩
    let actual := extracted f p c.compile bw c.forward c.backward true c.inputQ c.gradQ q x g
    ValidConfig f p c.compile bw ∧ demand c = true ↔
      run c = selected c ∧
      actual = some (TEConversions.quantize settings (q (reference f false))
        (q (reference f true)) x g) := by
  intro settings actual
  rw [demand_iff]
  constructor
  · rintro ⟨valid, active⟩
    refine ⟨active, ?_⟩
    unfold actual
    rw [recipe_values _ _ _ _ _ _ _ _ _ _ _ _ valid]
    have h := TEConversions.quantize_correct settings (q (reference f false))
      (q (reference f true)) x g id (q (reference f false)) (q (reference f true))
      (fun _ => rfl) (fun _ => rfl)
    simp only [id_eq, Option.map_id, Prod.mk.eta] at h
    rw [h]
    simp [settings, precision]
  · rintro ⟨active, h⟩
    refine ⟨(valid_iff_python ..).mpr ?_, active⟩
    cases e : accepted f p c.compile bw
    · simp [actual, extracted, e] at h
    · rfl

#print axioms demand_iff
#print axioms training_iff
end QuantizeTraining
