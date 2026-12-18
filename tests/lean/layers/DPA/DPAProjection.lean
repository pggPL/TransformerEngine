-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAProjection
import DPAPacked

namespace DPAProof.Projection

def profile : Joint.Profile := ⟨false, false, false, false, false, false, false, false⟩

def reference := expected Joint.dimensions (Joint.flags profile) (.bshd, .kvHead)

theorem slots : observed = reference ∧ shadow = reference ∧ compiled = reference :=
  ⟨rfl, rfl, rfl⟩

theorem boundary :
    observed[34]? = some (some (dense [2,128,8,64] .fp16 0)) ∧
    observed[40]? = some (some (dense [2,128,4,2,64] .fp16 0)) ∧
    observed[41]? = some (some (dense [2,128,512] .fp16 0)) :=
  ⟨rfl, rfl, rfl⟩

theorem packed_gradient :
    let c : PackedDPA.Buffers := ⟨false, true, false, false, false, false⟩
    observed[40]? = some (some (⟨[2,128,4,2,64], [65536,512,128,64,1], .fp16, 0⟩ : Meta)) ∧
      PackedDPA.join c 4 64 1 = .view 64 ∧ PackedDPA.Correct c 4 64 1 := by
  dsimp only
  rw [PackedDPA.alias_iff _ _ _ _ (by decide) (by decide)]
  exact ⟨rfl, rfl, Or.inr rfl⟩

variable {T R : Type} [Zero T]

def inputs (x : Args T) : Args T := ⟨x.q, x.k, x.v, 0, 0⟩

theorem ports (o : Native T) (q k v dContext : T) :
    let x : Args T := ⟨q, k, v, 0, 0⟩
    let y := o.run x
    let d := o.pull x y dContext
    run o x dContext = ⟨y, ⟨d.q, d.k, d.v, 0, 0⟩⟩ := rfl

theorem specialization (o : Native T) (x : Args T) (g : T) :
    eager o x g = run o x g ∧
    (Joint.attempt profile .compiled o x g).map Prod.fst = some (run o x g) :=
  ⟨rfl, rfl⟩

variable [Zero R] [Add R]

theorem public_contract {o : Native T} {attention : Args T → T} {jvp : Args T → Args T → T}
    {pair : T → T → R} (h : Contracts o attention jvp pair) (x v : Args T) (g : T) :
    (run o x g).out = attention (inputs x) ∧
    (run o x g).dx = inputs (o.pull (inputs x) (attention (inputs x)) g) ∧
    sumPair pair (run o x g).dx v = pair g (jvp (inputs x) (inputs v)) := by
  have adj := forward_adjoint h .compiled (Joint.flags profile) x v g
  exact ⟨adj.1, by rw [← h.forward]; rfl, adj.2⟩

#print axioms slots
#print axioms boundary
#print axioms packed_gradient
#print axioms ports
#print axioms specialization
#print axioms public_contract

end DPAProof.Projection
