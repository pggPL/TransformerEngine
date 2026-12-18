-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormsAdmission
import NormsCorrectness
import ExtractedNormsTraining

namespace NormTraining
open TENorm NormPublic NormChecks LinearMeta

theorem shape_iff (x w : List Nat) (hw : w ≠ []) :
    mismatch x w = false ↔ ∃ leading, x = leading ++ w := by
  have hn : w.length ≠ 0 := by simpa using hw
  simp [mismatch, suffix, hn]
  constructor
  · rintro ⟨_, e⟩
    exact ⟨x.take (x.length - w.length),
      by simpa only [e] using (List.take_append_drop (x.length - w.length) x).symm⟩
  · rintro ⟨p, rfl⟩
    simp

structure Config where
  wrapper : Bool
  shape : Bool
  hidden : Bool
  sequence : Bool
  metaDevice : Bool
  reset : Bool
  extra : Bool
  keyword : Bool
  compile : Bool
  quantized : Bool
  gradQ : Bool
  multi : Bool
  amp : Bool
  zero : Bool
  request : Requests
  legacy : hidden = true → multi = false

def ctor (c : Config) : Constructor :=
  ⟨c.wrapper,c.shape,c.hidden,false,false,c.sequence⟩

def axes (c : Config) (d : Dims) := if c.multi then [d.n,d.g] else [d.n]

theorem hidden_axis (c : Config) (d : Dims) (h : c.hidden = true) :
    axes c d = [d.n] := by simp [axes, c.legacy h]

def call (c : Config) (d : Dims) (x : List Nat) : Invocation :=
  ⟨c.metaDevice,c.reset,c.extra,c.keyword,c.compile,c.quantized,false,mismatch x (axes c d)⟩

def mode (c : Config) : NormChecks.Flags :=
  ⟨(tape c.request).active,c.request.layer,c.amp,c.quantized,c.gradQ,c.multi⟩

def ValidTraining (c : Config) (d : Dims) (x : List Nat) : Prop :=
  constructorOK (ctor c) = true ∧
  ((!c.metaDevice || c.reset) && !c.extra && !c.keyword) = true ∧
  x = [d.s,d.k] ++ axes c d ∧ active c.request = true

theorem admission_iff (c : Config) (d : Dims) (x : List Nat) :
    ValidTraining c d x ↔
      constructed (ctor c) = true ∧ accepted (call c d x) = true ∧
      x.take (x.length - (axes c d).length) = [d.s,d.k] ∧ (tape c.request).active = true := by
  have hw : axes c d ≠ [] := by simp [axes]; split <;> simp
  have shape : mismatch x (axes c d) = false ∧
      x.take (x.length - (axes c d).length) = [d.s,d.k] ↔ x = [d.s,d.k] ++ axes c d := by
    rw [shape_iff x _ hw]
    constructor
    · rintro ⟨⟨p,rfl⟩, h⟩
      simp at h
      rw [h]
    · rintro rfl
      exact ⟨⟨_,rfl⟩, by simp only [List.length_append, Nat.add_sub_cancel, List.take_left]⟩
  rw [← and_assoc, ← valid_iff_python, tape_correct]
  simp only [ValidTraining, ValidConfig, call, forwardOK, Bool.and_false, Bool.not_false,
    Bool.and_true, Bool.and_eq_true, Bool.not_eq_true', and_assoc]
  rw [← shape]
  simp only [and_assoc]

noncomputable section

theorem training_iff (c : Config) (d : Dims) (shape : List Nat)
    {k : Native (d.s * d.k) (channels (mode c) d)} (h : Contracts k)
    (x u g : Mat (d.s * d.k) (channels (mode c) d))
    (w b v z : Vec (channels (mode c) d)) {eps : ℝ} (he : 0 < eps) :
    let r := c.request
    let train := (tape r).active
    let result := extracted k r.layer train c.zero x g w b eps
    ValidTraining c d shape ↔
    (constructed (ctor c) = true ∧ accepted (call c d shape) = true ∧
      shape.take (shape.length - (axes c d).length) = [d.s,d.k] ∧ train = true) ∧
    shape.prod = d.s * d.k * channels (mode c) d ∧
    (∀ fw bw fakeSide, execute c.compile fw bw fakeSide (mode c) d = expected c.compile (mode c) d) ∧
    real (mode c) d = fake (mode c) d ∧
    (tape r).saved = 2 + r.layer.toNat ∧
    result = reference r.layer true c.zero x g w b eps ∧
    HasDerivAt (fun t => pair g
        (extracted k r.layer train c.zero (move x (if r.inp then u else 0) t) g
          (shift w (if r.weight then v else 0) t)
          (shift b (if r.layer && r.bias then z else 0) t) eps).1)
      (let grad := result.2.getD (0,0,none)
       pair (if (delivered r).1 then grad.1 else 0) u +
       dot (if (delivered r).2.1 then grad.2.1 else 0) v +
       dot (if (delivered r).2.2 then grad.2.2.getD 0 else 0) z) 0 := by
  intro r train result
  constructor
  · intro ok
    have ht := ok.2.2.2
    refine ⟨(admission_iff ..).mp ok, ?_, fun _ _ _ => dispatch .., same_metadata .., ?_, ?_,
      delivered_derivative h _ _ _ _ _ _ _ _ _ he ht⟩
    · rw [ok.2.2.1]
      cases hm : c.multi <;> simp [axes, channels, mode, hm, Nat.mul_assoc]
    · simp [r, tape_correct, ht]
    · simpa [result, train, r, tape_correct, ht] using
        norms_correct h c.request.layer true c.zero x g w b he
  · exact fun obs => (admission_iff ..).mpr obs.1

end
#print axioms shape_iff
#print axioms hidden_axis
#print axioms admission_iff
#print axioms training_iff

end NormTraining
