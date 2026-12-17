-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Queue

namespace Joint
open TELinear LinearState

abbrev Vec (n : ℕ) := Fin n → ℝ
variable {m n k : ℕ}

structure Batch (m n k : ℕ) where
  cfg : Config
  x : Mat m k
  w : Mat n k
  b : Vec n
  g : Mat m n
  r : Mat m k
  h : Vec n

structure Tex (n k : ℕ) where
  tn : ∀ {m}, Mat n k → Mat m k → Option (Vec n) → Mat m n
  nn : ∀ {m}, Mat n k → Mat m n → Option (Mat m k) → Mat m k
  nt : ∀ {m}, Mat m k → Mat m n → Mat n k
  reduce : ∀ {m}, Mat m n → Vec n
  adds : Ops (Mat n k)

structure TexContracts (t : Tex n k) : Prop where
  tn : ∀ {m} (w : Mat n k) (x : Mat m k) b, t.tn w x b = forward x w (b.getD 0)
  nn : ∀ {m} (w : Mat n k) (g : Mat m n) r, t.nn w g r = dX g w + r.getD 0
  nt : ∀ {m} (x : Mat m k) (g : Mat m n), t.nt x g = dW g x
  reduce : ∀ {m} (g : Mat m n), t.reduce g = db g
  adds : t.adds = exactOps

def idealTex : Tex n k where
  tn w x b := forward x w (b.getD 0)
  nn w g r := dX g w + r.getD 0
  nt x g := dW g x
  reduce := db
  adds := exactOps

theorem contracts_consistent : TexContracts (idealTex : Tex n k) :=
  ⟨by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl, rfl⟩

structure Output (m n k : ℕ) where
  y : Mat m n
  returnedX : Option (Mat m k)
  returnedB : Option (Vec n)
  dx : Option (Mat m k)

def Batch.dB (a : Batch m n k) : Vec n := if a.cfg.returnB then a.h else db a.g
def Batch.inputGrad (a : Batch m n k) : Mat m k :=
  dX a.g a.w + if a.cfg.returnX then a.r else 0

def referenceOut (a : Batch m n k) : Output m n k :=
  ⟨forward a.x a.w (if a.cfg.bias && !a.cfg.returnB then a.b else 0),
   chose a.cfg.returnX a.x, chose (a.cfg.bias && a.cfg.returnB) a.b, chose a.cfg.dx a.inputGrad⟩

def dgradWeight (a : Batch m n k) (workspace : Mat n k) :=
  if (Operand.mk a.cfg.override a.cfg.dequant).saved then a.w else workspace

theorem dgrad_current (a : Batch m n k) : dgradWeight a a.w = a.w := by
  simp [dgradWeight]

def compute (t : Tex n k) (a : Batch m n k) (w wd : Mat n k) : Output m n k :=
  let b := a.cfg.b false
  let x := a.cfg.x
  let y := t.tn w a.x (chose b.internal a.b)
  let dx := t.nn wd a.g (chose x.inGemm a.r)
  ⟨if b.post then (fun i j => y i j + a.b j) else y,
   chose a.cfg.returnX a.x, chose (a.cfg.bias && a.cfg.returnB) a.b,
   chose b.retX (if x.after then dx + a.r else dx)⟩

theorem forward_correct {t : Tex n k} (ht : TexContracts t) (a : Batch m n k) :
    (compute t a a.w a.w).y = (referenceOut a).y := by
  obtain ⟨use, once, _⟩ := B.routing (a.cfg.b false)
  change _ = (a.cfg.bias && !a.cfg.returnB) at use
  simp only [compute, referenceOut, ht.tn, ← use]
  funext i j
  cases hi : (a.cfg.b false).internal <;> cases hp : (a.cfg.b false).post <;>
    simp [chose, forward]
  grind

theorem input_correct {t : Tex n k} (ht : TexContracts t) (a : Batch m n k) :
    (compute t a a.w a.w).dx = (referenceOut a).dx := by
  have ⟨use, once, _⟩ := X.once a.cfg.x
  change _ = (a.cfg.dx && a.cfg.returnX) at use
  have hx : (a.cfg.b false).retX = a.cfg.dx := rfl
  simp only [compute, referenceOut, ht.nn, hx, Batch.inputGrad]
  cases hd : a.cfg.dx
  · rfl
  cases hi : a.cfg.x.inGemm <;> cases hp : a.cfg.x.after <;>
    cases hr : a.cfg.returnX <;> simp [chose] <;> grind

theorem outputs_correct {t : Tex n k} (ht : TexContracts t) (a : Batch m n k) :
    compute t a a.w a.w = referenceOut a := by
  have y := forward_correct ht a
  have dx := input_correct ht a
  exact congrArg₂ (fun u v => Output.mk u (chose a.cfg.returnX a.x)
    (chose (a.cfg.bias && a.cfg.returnB) a.b) v) y dx

def mixedOut (a : Batch m n k) (fw bw : Mat n k) : Output m n k :=
  {referenceOut {a with w := fw} with dx := (referenceOut {a with w := bw}).dx}

theorem mixed_correct {t : Tex n k} (ht : TexContracts t) (a : Batch m n k) (fw bw : Mat n k) :
    compute t a fw bw = mixedOut a fw bw := by
  have y := forward_correct ht {a with w := fw}
  have dx := input_correct ht {a with w := bw}
  exact congrArg₂ (fun u v => Output.mk u (chose a.cfg.returnX a.x)
    (chose (a.cfg.bias && a.cfg.returnB) a.b) v) y dx

def Batch.access (a : Batch m n k) (cache : Option (Mat n k)) := a.cfg.access cache.isSome

def Fresh (a : Batch m n k) (cache : Option (Mat n k)) : Prop :=
  (a.access cache).reuse = true → cache = some a.w

def read (a : Batch m n k) (cache : Option (Mat n k)) :=
  if (a.access cache).useOld then cache.getD a.w else a.w

def publish (a : Batch m n k) (cache : Option (Mat n k)) :=
  if (a.access cache).newValue then some a.w else cache

def referenceCache (a : Batch m n k) (cache : Option (Mat n k)) :=
  if (a.access cache).enabled then some a.w else cache

theorem cache_correct {a : Batch m n k} {old : Option (Mat n k)} (fresh : Fresh a old) :
    read a old = a.w ∧ publish a old = referenceCache a old := by
  obtain ⟨_, reuse, replace, _⟩ := access_policy (a.access old)
  unfold read publish referenceCache
  rw [reuse, replace]
  by_cases u : (a.access old).reuse = true
  · have eq := fresh u
    simp only [u, Bool.not_true, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    rw [eq]
    simp
  · simp [u]

def outputLoss (a : Batch m n k) (o : Output m n k) : ℝ :=
  pair a.g o.y + pair a.r (o.returnedX.getD 0) +
  ∑ j, a.h j * (o.returnedB.getD 0) j

theorem ref_loss (a : Batch m n k) :
    outputLoss a (referenceOut a) =
      objective (a.cfg.b false) a.cfg.returnX a.g a.r a.h a.x a.w a.b := by
  have he := (B.routing (a.cfg.b false)).1
  change _ = (a.cfg.bias && !a.cfg.returnB) at he
  simp only [objective, he]
  cases hx : a.cfg.returnX <;> cases hb : a.cfg.returnB <;> cases h : a.cfg.bias <;>
    simp [outputLoss, referenceOut, chose, hx, hb, h, Config.b, pair, forward]

theorem derivative (a : Batch m n k) (u : Mat m k) (v : Mat n k) (z : Vec n) :
    HasDerivAt (fun t : ℝ => objective (a.cfg.b false) a.cfg.returnX a.g a.r a.h
       (fun i l => a.x i l + t * u i l) (fun j l => a.w j l + t * v j l)
       (fun j => a.b j + t * z j))
      (pair a.inputGrad u + pair (dW a.g a.x) v +
       ∑ j, (if a.cfg.bias then a.dB j else 0) * z j) 0 := by
  have h := public_gradients (a.cfg.b false) a.cfg.returnX a.x u a.w v a.b z a.g a.r a.h
  cases hx : a.cfg.returnX <;> cases hb : a.cfg.returnB <;>
    (simp [Batch.inputGrad, Batch.dB, Config.b, hx, hb] at h ⊢; exact h)

#print axioms contracts_consistent
#print axioms outputs_correct
#print axioms derivative
#print axioms cache_correct


structure Runtime (n k : ℕ) where
  p : Pending (Mat n k) (Vec n)
  cache : Option (Mat n k)
  marked : Bool

structure Snapshot (n k : ℕ) where
  grads : Grads (Mat n k) (Vec n)
  cache : Option (Mat n k)
  marked : Bool

def initial : Runtime n k := ⟨⟨⟨⟨0, none⟩, none⟩, []⟩, none, false⟩

def observe (s : Runtime n k) : Snapshot n k := ⟨drain s.p, s.cache, s.marked⟩

def execute (t : Tex n k) (a : Batch m n k) (s : Runtime n k) :
    Output m n k × Runtime n k :=
  let d := if a.cfg.returnB then a.h else t.reduce a.g
  let w := read a s.cache
  (compute t a w (dgradWeight a w),
   ⟨actualUpdates a.cfg t.adds (t.nt a.x a.g) d s.p,
    publish a s.cache, s.marked || (scheduled a.cfg).2.2⟩)

def refStep (a : Batch m n k) (s : Snapshot n k) : Output m n k × Snapshot n k :=
  (referenceOut a,
   ⟨logicalUpdates a.cfg exactOps (dW a.g a.x) a.dB s.grads,
    referenceCache a s.cache, s.marked || (a.cfg.w.dw && a.cfg.w.fuse && a.cfg.w.marked)⟩)

structure Valid (a : Batch m n k) (s : Runtime n k) : Prop where
  safe : a.cfg.w.dist = false
  order : Ordered a.cfg s.p
  fresh : Fresh a s.cache

variable {t : Tex n k} {a : Batch m n k} {s : Runtime n k}

theorem linear_correct (ht : TexContracts t) (v : Valid a s) :
    ((execute t a s).1, observe (execute t a s).2) = refStep a (observe s) := by
  obtain ⟨r, p⟩ := cache_correct v.fresh
  simp only [execute, observe, refStep, r, p, dgrad_current, outputs_correct ht, ht.nt, ht.adds, ht.reduce,
    schedule, Batch.dB, updates_correct v.safe _ _ _ _ v.order]

theorem cold (a : Batch m n k) : Fresh a none := by
  simp [Fresh, Batch.access, Access.reuse, Config.access]

def perturb (a : Batch m n k) (u : Mat m k) (v : Mat n k) (z : Vec n) (r : ℝ) :
    Batch m n k :=
  {a with x := fun i l => a.x i l + r * u i l
          w := fun j l => a.w j l + r * v j l
          b := fun j => a.b j + r * z j}

def loss (t : Tex n k) (a : Batch m n k) : ℝ :=
  outputLoss a (execute t a initial).1

theorem executed_derivative (ht : TexContracts t)
    (a : Batch m n k) (u : Mat m k) (v : Mat n k) (z : Vec n) :
    HasDerivAt (fun r : ℝ => loss t (perturb a u v z r))
      (pair a.inputGrad u + pair (dW a.g a.x) v +
       ∑ j, (if a.cfg.bias then a.dB j else 0) * z j) 0 := by
  have coldLoss (q : Batch m n k) :
      loss t q = objective (q.cfg.b false) q.cfg.returnX q.g q.r q.h q.x q.w q.b := by
    simp only [loss, execute, initial, (cache_correct (cold q)).1, dgrad_current, outputs_correct ht, ref_loss]
  simp only [coldLoss]
  exact derivative a u v z

#print axioms linear_correct
#print axioms executed_derivative
end Joint
