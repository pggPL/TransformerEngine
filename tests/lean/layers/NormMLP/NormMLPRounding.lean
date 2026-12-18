-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPRounding
import NormMLPFifo

namespace NormMLP.Rounded
open Joint TELinear

variable {m n k : ℕ}

theorem coefficients (t : Tex n k) (fc1 delay first force1 force2 : Bool)
    (old : Mat n k) (a : Operands m n k) :
    step t fc1 delay first force1 force2 old a =
      if first || (if fc1 then force1 else force2) then t.nt a.x a.g
      else t.adds.fusedAdd old (t.nt a.x a.g) := by
  cases fc1 <;> cases first <;> rfl

theorem delayed (t : Tex n k) (fc1 first force1 force2 : Bool)
    (old : Mat n k) (a : Operands m n k) :
    let order := Fifo.push true true true first force1 force2
    let write := if fc1 then order.2.1 else order.2.2
    step t fc1 true first force1 force2 old a =
      match write with
      | .assign => t.nt a.x a.g
      | .add => t.adds.fusedAdd old (t.nt a.x a.g)
      | .keep => old := by
  cases fc1 <;> cases first <;> cases force1 <;> cases force2 <;> rfl

def update (t : Tex n k) (fc1 delay reset : Bool) (old : Mat n k)
    (a : Operands m n k) : Mat n k :=
  step t fc1 delay reset false false old a

theorem error (t : Tex n k) (fc1 delay : Bool) (i : Fin n) (j : Fin k)
    (old : Mat n k) (first : Operands m n k) (xs : List (Operands m n k))
    (err : Request n k → ℝ)
    (base : |t.nt first.x first.g i j - dW first.g first.x i j| ≤
      err (NormRounding.pack true first.x first.g))
    (steps : Within i j t err (t.nt first.x first.g)
      (xs.map (fun a => NormRounding.pack false a.x a.g))) :
    |(xs.foldl (update t fc1 delay false) (update t fc1 delay true old first)) i j -
      ((first :: xs).map (fun a => dW a.g a.x)).sum i j| ≤
      err (NormRounding.pack true first.x first.g) +
        (xs.map (fun a => err (NormRounding.pack false a.x a.g))).sum := by
  exact NormRounding.error t Operands.x Operands.g (update t fc1 delay)
    (by intros; simp [update, coefficients]) (by intros; simp [update, coefficients])
    i j old first xs err base steps

#print axioms coefficients
#print axioms delayed
#print axioms error
end NormMLP.Rounded
