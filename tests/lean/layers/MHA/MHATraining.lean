-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHATraining
import MHAAdmission
import MHARounding

namespace TPTraining
open MHAParallel NormMeta

def ranks (c : Profile) := if c.triple then 3 else 2
def groups (c : Profile) := if c.allHeads then 12 else 6
def dims (c : Profile) : Dims := ⟨ranks c, 10 * ranks c, 14 * ranks c, 128⟩

def args (c : Profile) : MHA.Admission.Args :=
  ⟨if c.cross then "cross" else "self", "no_bias", none, 12, some (groups c),
    some (if c.number then 1 else 0), 1, some (ranks c), true, false, false, true, c.mask, true⟩

def ValidConfig (c : Profile) : Prop :=
  MHA.Admission.ValidConfig (args c) ∧ (c.pre → c.validNorm)

theorem admission_iff (c : Profile) : accepted c ↔ ValidConfig c := by
  have g : 0 < groups c ∧ groups c ∣ 12 ∧ ranks c ∣ groups c := by
    cases u : c.triple <;> cases v : c.allHeads <;> simp [groups, ranks, u, v]
  have r : 0 < ranks c := by unfold ranks; split <;> decide
  simp [ValidConfig, MHA.Admission.ValidConfig, MHA.Admission.ModelScope, MHA.Admission.Groups,
    MHA.Admission.Ranks, args, g.1, r, g.2.1, g.2.2, accepted]
  grind

def bf (shape : List Nat) := plain (dense shape) "bf16" "gpu"

def projection (rows total inWidth outWidth : Nat) (pre extra : Bool) : List Slot :=
  let x := bf [rows, inWidth]
  let y := bf [total, outWidth]
  let w := bf [outWidth, inWidth]
  let scale := bf [inWidth]
  let stat := plain (dense [rows]) "fp32" "gpu"
  let state := [ref "inp", ref "weight", ref "weight", none]
  if pre then
    let saved := state ++ [ref "ln_weight", if extra then ref "ln_out" else x, stat, stat]
    [y, if extra then x else none, none] ++ saved ++ saved ++ [x, scale, scale, w, none]
  else [y, none] ++ state ++ state ++ [w, x, none]

def boundary (c : Profile) : List (List Slot) :=
  let p := ranks c
  let localRows (n : Nat) := if c.sp then n else n * p
  let q := 12 * 8 / p
  let kv := 2 * groups c * 8 / p
  let first := projection (localRows 10) (10 * p) 128 (if c.cross then q else q + kv) c.pre c.extra
  let encoder := projection (localRows 14) (14 * p) 128 kv false false
  let row := projection (10 * p) (localRows 10) q 128 false false
  if c.cross then [first, encoder, row] else [first, row]

set_option maxHeartbeats 900000 in
theorem metadata (c : Profile) : impl c = fake c ∧ impl c = boundary c := by
  refine ⟨rfl, ?_⟩
  rcases c with ⟨⟨_ | _, _ | _, _ | _, _ | _⟩, _ | _, _ | _, _, _, _, _⟩ <;>
    simp [impl, boundary, projection, groups, ranks, -List.cons.injEq] <;> rfl

variable {X : Type} [Add X]

def weights (n : Net X) (k : Local X) (v : Pull X) (c : Profile) (a : Inputs X) :
    Gradients X :=
  let g := full n c.toMode a.dy
  let t := k.rowBack g
  let dx := combine n c.toMode (k.firstBack (k.firstGrad t))
  let dn := if c.extra then dx + a.extra else dx
  ⟨v.row g, v.first (k.firstGrad t), used c.cross (v.kv (k.kvGrad t)),
    used c.pre (v.gamma dn), used c.pre (v.beta dn)⟩

def accumulate (old : Option X) (g : X) := some ((old.map (· + g)).getD g)

def commit (s : Directions (Option X)) (w : Gradients X) : Directions (Option X) :=
  let put (prior update : Option X) := update.elim prior (accumulate prior)
  ⟨accumulate s.row w.row, accumulate s.first w.first, put s.kv w.kv,
    put s.gamma w.gamma, put s.beta w.beta⟩

def written (n : Net X) (k : Local X) (v : Pull X) (c : Profile) (a : Inputs X)
    (s : Directions (Option X)) : Directions (Option X) :=
  let g := full n c.toMode a.dy
  let t := k.rowBack g
  let dx := combine n c.toMode (k.firstBack (k.firstGrad t))
  let dn := if c.extra then dx + a.extra else dx
  ⟨accumulate s.row (v.row g), accumulate s.first (v.first (k.firstGrad t)),
    if c.cross then accumulate s.kv (v.kv (k.kvGrad t)) else s.kv,
    if c.pre then accumulate s.gamma (v.gamma dn) else s.gamma,
    if c.pre then accumulate s.beta (v.beta dn) else s.beta⟩

theorem write (n : Net X) (k : Local X) (v : Pull X) (c : Profile) (a : Inputs X)
    (s : Directions (Option X)) :
    commit s (weights n k v c a) = written n k v c a s := by
  cases h : c.cross <;> cases u : c.pre <;> simp [weights, commit, written, used, h, u]

variable {V R : Type} [Add V] [AddCommMonoid R] {c : Profile}
  {pair : V → V → R} {n : Net (Shards (ranks c) V)} {slice : Fin (ranks c) → V → V}
  {k : Local (Shards (ranks c) V)} {v : Pull (Shards (ranks c) V)}
  {d : Directions (Shards (ranks c) V)}

theorem training_iff (h : Collectives pair n slice) (b : Trainable pair k v c.toMode d)
    (r : Fin (ranks c)) (a : Inputs (Shards (ranks c) V))
    (s : Directions (Option (Shards (ranks c) V)))
    (hx : c.sp = false → replicated a.x)
    (he : c.sp = false → replicated a.enc)
    (hy : c.sp = false → replicated a.dy) :
    ValidConfig c ↔
      accepted c ∧
      sizes c (dims c) = expected c.toMode (dims c) ∧
      result n k c a = reference n k c.toMode a ∧
      grads n k v c a = weights n k v c a ∧
      commit s (grads n k v c a) = written n k v c a s ∧
      outputs pair c.toMode r a (result n k c a) =
        inputs pair c.toMode r a (result n k c a) +
          parameters pair c.toMode r d (grads n k v c a) ∧
      impl c = fake c ∧ impl c = boundary c := by
  refine ⟨fun ok => ?_, fun ok => (admission_iff c).mp ok.1⟩
  have wg : grads n k v c a = weights n k v c a := parameter_routes n k v c.toMode a
  refine ⟨(admission_iff c).mpr ok, ?_, routes n k c.toMode a, wg, ?_,
    training_adjoint h b r a hx he hy, metadata c⟩
  · exact shapes c.toMode (dims c) (Nat.dvd_mul_left _ _) (Nat.dvd_mul_left _ _)
  · rw [wg, write]

#print axioms training_iff
#print axioms admission_iff
#print axioms metadata
end TPTraining
