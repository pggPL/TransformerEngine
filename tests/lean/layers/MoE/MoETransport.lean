-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoETransport
import MoEAdmission
import MoECorrectness

namespace MoE.Transport
open MoE.Check

theorem transport (d : Dims) (send receive : Bool) :
    real d send receive = expected d false send receive ∧
    fake d send receive = real d send receive ∧
    eager d send receive = expected d true send receive := by
  cases send <;> cases receive <;> exact ⟨rfl,rfl,rfl⟩

theorem slots_agree (d : Dims) (send receive : Bool) :
    {eager d send receive with dynamicRows := false} = real d send receive := by
  obtain ⟨r, _, e⟩ := transport d send receive
  rw [r,e]
  rfl

#print axioms transport
#print axioms slots_agree

end MoE.Transport

noncomputable section
namespace MoE.Transport
open MoE.Check MoE.Admission

def Domain (c : Request) (d : Dims) : Prop :=
  ValidConfig c ∧ c.train ∧ c.hidden = d.hidden ∧ c.chunk = 0 ∧
  d.tokens = 71 ∧ (d.hidden = 512 ∨ d.hidden = 1536) ∧ d.slots = 384 ∧
  d.experts = 3 ∧ d.topK = 2 ∧ d.alignment = 128

def specimen : Request :=
  ⟨false,true,0,true,false,true,fun _ => true,true,false,true,true,2,512,512,
    true,true,true,true,true,2,true,true,true,true,true,true,false,true⟩

def dimensions : Dims := ⟨71,512,384,3,2,2048,0,128⟩

theorem concrete : Domain specimen dimensions := by
  simp [Domain, specimen, dimensions, ValidConfig]

variable {m n k e p : Nat}

def convert (send receive : Bool) (q r : Vec m → Vec m) : Conversion m n :=
  ⟨if send then q else id, if receive then r else id, id, id⟩

def reference (q : Conversion m n) : Ops m n k e where
  dispatch x w r := ⟨gather r.tokens (q.dispatch x), gather r.weights w, r.counts, r⟩
  combine y r _ := (scatter r.tokens y, r)
  dispatchB r u v := (scatter r.tokens u, scatter r.weights v)
  combineB r g := gather r.tokens (q.combineB g)
  bf16 := q.bf16
  fp32 := q.fp32

theorem consistent (q : Conversion m n) :
    Contract (reference q : Ops m n k e) q := by
  constructor <;> intros <;> rfl

abbrev Operations (d : Dims) := Ops d.tokens d.slots (d.tokens * d.topK) d.experts
abbrev Routing (d : Dims) := Route d.tokens d.slots (d.tokens * d.topK) d.experts

theorem end_to_end (c : Request) (d : Dims) (valid : Domain c d)
    (send receive : Bool) (q r : Vec d.tokens → Vec d.tokens)
    (o : Operations d) (native : Contract o (convert send receive q r))
    (route : Routing d) (a : Expert d.slots p)
    (x dx g : Vec d.tokens) (w dw : Vec (d.tokens * d.topK)) (θ dθ : Vec p)
    (y u : Vec d.slots) (v : Option (Vec d.slots))
    (localGrad : Local a (gather route.tokens ((if send then q else id) x))
      (gather route.weights w) θ) :
    let op : Conversion d.tokens d.slots := convert send receive q r
    let (b,t) := networkGrad o a route x w θ g
    PythonAccepts c ∧ c.train ∧ c.last = d.hidden ∧
    alignmentRejects d.alignment = false ∧ ¬ scaleRejects d.hidden ∧
    fake d send receive = real d send receive ∧ real d send receive = expected d false send receive ∧
    eager d send receive = expected d true send receive ∧
    pyTrain o route false false x w y u v g =
      (forward op route false x w y, backward op route false u v g) ∧
    HasDerivAt (surrogate op a route x dx w dw θ dθ g)
      (pair b.x dx + pair b.w dw + pair t dθ) 0 ∧
    (send = false → receive = false →
      HasDerivAt (fun s => pair g (network o a route (line x dx s) (line w dw s) (line θ dθ s)))
        (pair b.x dx + pair b.w dw + pair t dθ) 0) := by
  obtain ⟨host,training,width,_,_,size,_,_,_,align⟩ := valid
  obtain ⟨graph,fakeEq,eagerEq⟩ := transport d send receive
  refine ⟨(valid_iff_python _).mp host, training, ?_, ?_, ?_, fakeEq, graph, eagerEq,
    training_correct native _ _ _ _ _ _ _ _ _,
    straight_through native rfl a route x dx w dw θ dθ g localGrad, ?_⟩
  · unfold ValidConfig at host
    grind
  · rw [align]
    decide
  · rcases size with size | size <;> rw [size] <;> unfold scaleRejects <;> decide
  · rintro rfl rfl
    exact network_derivative native a route x dx w dw θ dθ g localGrad

theorem inhabited (send receive : Bool) (q r : Vec dimensions.tokens → Vec dimensions.tokens) :
    Domain specimen dimensions ∧
    ∃ (o : Operations dimensions) (a : Expert dimensions.slots p),
      Contract o (convert send receive q r) ∧ ∀ x w θ, Local a x w θ := by
  let a : Expert dimensions.slots p := ⟨fun x _ _ => x, fun _ _ _ g => (g,0,0)⟩
  refine ⟨concrete, reference _, a, consistent _, ?_⟩
  intro x w θ dx dw dθ g
  simp [a, pair, line]
  refine HasDerivAt.fun_sum fun j _ => ?_
  exact HasDerivAt.const_mul _ (by simpa using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (dx j)).const_add (x j)))

#print axioms inhabited
#print axioms concrete
#print axioms consistent
#print axioms end_to_end

end MoE.Transport
