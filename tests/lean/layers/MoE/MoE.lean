-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoE

namespace MoE

variable {m n k e : ℕ} {o : Ops m n k e} {q : Conversion m n}

theorem gather_scatter (r : Fin n → Option (Fin m)) (x : Vec m) (g : Vec n) :
    pair g (gather r x) = pair (scatter r g) x := by
  simp only [pair, scatter, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  cases h : r j <;> simp [gather, h]

theorem forward_correct (h : Contract o q) (r : Route m n k e) (quantY : Bool)
    (x : Vec m) (w : Vec k) (y : Vec n) :
    pyForward o r quantY x w y = forward q r quantY x w y := by
  cases quantY <;> simp [pyForward, forward, h.dispatch, h.combine, h.bf16]

theorem training_correct (h : Contract o q) (r : Route m n k e) (quantY quantU : Bool)
    (x : Vec m) (w : Vec k) (y u : Vec n) (v : Option (Vec n)) (g : Vec m) :
    pyTrain o r quantY quantU x w y u v g =
      (forward q r quantY x w y, backward q r quantU u v g) := by
  cases quantY <;> cases quantU <;> cases v <;>
    simp [pyTrain, forward, backward, h.dispatch, h.combine, h.dispatchB, h.combineB,
      h.bf16, h.fp32]

theorem absent_weight_grad (h : Contract o q) (r : Route m n k e) (quantY quantU : Bool)
    (x : Vec m) (w : Vec k) (y u : Vec n) (g : Vec m) :
    (pyTrain o r quantY quantU x w y u none g).2.w = 0 := by
  rw [training_correct h]
  funext i
  simp [backward, scatter]

def exactConversions : Conversion m n := ⟨id, id, id, id⟩

private theorem pair_flip (a b : Vec m) : pair a b = pair b a := by
  simp [pair, mul_comm]

theorem routing_adjoint (h : Contract o exactConversions) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (y u : Vec n) (v : Option (Vec n)) (g : Vec m) :
    let (a, b) := pyTrain o r false false x w y u v g
    pair u a.x + pair (v.getD 0) a.w + pair g a.y =
      pair b.x x + pair b.w w + pair b.y y := by
  rw [training_correct h]
  cases v <;> simp [forward, backward, exactConversions, gather_scatter]
    <;> rw [pair_flip g, pair_flip _ y, gather_scatter]

#print axioms gather_scatter
#print axioms forward_correct
#print axioms training_correct
#print axioms absent_weight_grad
#print axioms routing_adjoint

end MoE
