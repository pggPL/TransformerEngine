-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPACorrectness
import DPA

namespace DPAProof

theorem meta_equal (d : Dims) (c : Flags) (l : Layout) :
    real d c l = fake d c l ∧ compiled d c l = fake d c l := by
  rcases l with ⟨fmt, pack⟩
  cases fmt <;> cases pack <;> exact ⟨rfl, rfl⟩

theorem metadata (d : Dims) (c : Flags) (l : Layout) :
    real d c l = expected d c l ∧ fake d c l = expected d c l ∧
      compiled d c l = expected d c l := by
  obtain ⟨r, p⟩ := meta_equal d c l
  rw [r, p]
  simp only [and_self]
  rcases l with ⟨fmt, pack⟩
  cases fmt <;> cases pack <;> rfl

variable {T R : Type} [Zero T]

def active (c : Flags) (x : Args T) : Args T :=
  {x with bias := if c.bias then x.bias else 0, offset := if c.offset then x.offset else 0}

inductive Route where
  | compiled | direct | recompute

theorem coverage (l : Layout) :
    l ∈ valuesLayouts ∧ l ∈ eagerLayouts ∧ l ∈ checkpointLayouts := by
  have h : ∀ a : Layout, a ∈ valuesLayouts → a ∈ eagerLayouts ∧ a ∈ checkpointLayouts :=
    fun _ m => ⟨m, m⟩
  suffices l ∈ valuesLayouts from ⟨this, h _ this⟩
  rcases l with ⟨fmt, pack⟩
  cases fmt <;> cases pack <;> simp [valuesLayouts]

def applyRoute (route : Route) (o : Native T) (c : Flags) (x : Args T) (g : T) : Result T :=
  match route with
  | .compiled => values o c x g
  | .direct => eager o c x g
  | .recompute => checkpoint o c x g

theorem routes (route : Route) (o : Native T) (c : Flags) (x : Args T) (g : T) :
    let a := active c x
    applyRoute route o c x g = ⟨o.run a, active c (o.pull a (o.run a) g)⟩ := by
  cases route <;> cases b : c.bias <;> cases p : c.offset <;>
    simp [applyRoute, active, values, eager, checkpoint, b, p]

variable [Add R] [Zero R]

def sumPair (pair : T → T → R) (u v : Args T) :=
  pair u.q v.q + pair u.k v.k + pair u.v v.v + pair u.bias v.bias + pair u.offset v.offset

structure Contracts (o : Native T) (attention : Args T → T) (jvp : Args T → Args T → T)
    (pair : T → T → R) : Prop where
  forward : ∀ a, o.run a = attention a
  adjoint : ∀ a g v, sumPair pair (o.pull a (attention a) g) v = pair g (jvp a v)
  zeroLeft : ∀ t, pair 0 t = 0
  zeroRight : ∀ t, pair t 0 = 0

theorem forward_adjoint {o : Native T} {attention : Args T → T} {jvp : Args T → Args T → T}
    {pair : T → T → R} (h : Contracts o attention jvp pair)
    (route : Route) (c : Flags) (x v : Args T) (g : T) :
    let r := applyRoute route o c x g
    r.out = attention (active c x) ∧
      sumPair pair r.dx v = pair g (jvp (active c x) (active c v)) := by
  have move (u : Args T) : sumPair pair (active c u) v = sumPair pair u (active c v) := by
    cases b : c.bias <;> cases p : c.offset <;>
      simp [sumPair, active, b, p, h.zeroLeft, h.zeroRight]
  simp only [routes, h.forward, move, h.adjoint, and_self]

#print axioms meta_equal
#print axioms metadata
#print axioms routes
#print axioms coverage
#print axioms forward_adjoint

end DPAProof

namespace DPA

variable {T R M : Type} {s : Support} {c : Config} {a : Inputs T}
variable {valid : Backend → Request T → Prop}

theorem dispatch_metadata {real fake : Operations T M}
    (eligible : ∀ b, available s b → valid b (request c a))
    (child : ∀ b r, valid b r → real.run b (arguments b r) = fake.run b (arguments b r))
    (save : ∀ f g r, f r = g r → real.checkpoint f r = fake.checkpoint g r) :
    forward real s c a = forward fake s c a := by
  unfold forward
  cases h : selected s c with
  | none => rfl
  | some b =>
    have eq := child b _ (eligible b (selected_available s c b h))
    simp only [Option.map_some, call_correct, execute]
    split
    · exact congrArg some (save _ _ _ eq)
    · exact congrArg some eq

structure QKV (T : Type) where
  q : T
  k : T
  v : T

def vary (a : Inputs T) (v : QKV T) : Inputs T := {a with q := v.q, k := v.k, v := v.v}

def ports (r : Request T) : QKV T := ⟨r.q, r.k, r.v⟩

def dot [Add R] (pair : T → T → R) (u v : QKV T) : R :=
  pair u.q v.q + pair u.k v.k + pair u.v v.v

structure DifferentiableCall (T : Type) where
  out : T
  pull : T → QKV T

theorem dispatch_adjoint [Add R] {o : Operations T (DifferentiableCall T)}
    {attention : Request T → T} {pair : T → T → R}
    {diff : Backend → Request T → QKV T → T} {result : DifferentiableCall T}
    (eligible : ∀ b, available s b → valid b (request c a))
    (child : ∀ b r, valid b r → ∀ g v,
      let native := arguments b r
      let y := o.run b native
      y.out = attention r ∧ dot pair (y.pull g) v = pair g (diff b native v))
    (replay : ∀ f r, o.checkpoint f r = f r)
    (ran : forward o s c a = some result) (g : T) (v : QKV T) :
    result.out = attention (request c a) ∧
      ∃ b, preferred s c = some b ∧ dot pair (result.pull g) v =
        pair g (diff b (extracted c a b).request (ports (extracted c (vary a v) b).request)) := by
  unfold forward at ran
  cases h : selected s c with
  | none => simp [h] at ran
  | some b =>
    have eq := child b _ (eligible b (selected_available s c b h)) g v
    simp [h, execute, call_correct, replay] at ran
    subst result
    refine ⟨eq.1, b, (preference_correct s c).symm.trans h, ?_⟩
    have hv : ports (extracted c (vary a v) b).request = v := by
      rw [call_correct]
      cases b <;> rfl
    rw [hv, call_correct]
    exact eq.2

#print axioms dispatch_metadata
#print axioms dispatch_adjoint

end DPA
