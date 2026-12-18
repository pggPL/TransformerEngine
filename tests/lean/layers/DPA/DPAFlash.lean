-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAFlash

namespace Flash

variable {T R : Type} (o : Ops T) (c : Flags)

def lanes (f : Role → T → T) (x : Triple T) : Triple T :=
  ⟨f .q x.q, f c.memory x.k, f c.memory x.v⟩

def prepare (x : Triple T) := if c.packed then lanes c o.pack x else x

def expand (r : Role) (x : T) : T :=
  if c.packed then o.unpack r x else if c.masked then o.clear r x else x

def reduce (r : Role) (x : T) : T :=
  if c.packed then o.pack r x else if c.masked then o.clear r x else x

theorem routes (x : Triple T) (g : T) :
    let a := prepare o c x
    extracted o c x g =
      (expand o c .q (o.run a), lanes c (expand o c) (o.pull a (reduce o c .q g))) := by
  cases t : c.thd
  · cases p : c.padding <;> cases b : c.cross <;>
      simp [extracted, prepare, lanes, expand, reduce, Flags.memory, Flags.masked, Flags.packed,
        t, p, b]
  · cases a : c.v4 <;> cases b : c.v3 <;> cases d : c.holes <;> cases e : c.cross <;>
      simp [extracted, prepare, lanes, expand, reduce, Flags.memory, Flags.masked, Flags.packed,
        t, a, b, d, e]

variable [Add R] (pair : T → T → R) (jvp : Triple T → Triple T → T)

def pairing (g v : Triple T) := pair g.q v.q + pair g.k v.k + pair g.v v.v

structure Contracts : Prop where
  scatter : ∀ r g v, pair (o.unpack r g) v = pair g (o.pack r v)
  gather : ∀ r g v, pair (o.pack r g) v = pair g (o.unpack r v)
  mask : ∀ r g v, pair (o.clear r g) v = pair g (o.clear r v)
  kernel : ∀ x g v, pairing pair (o.pull x g) v = pair g (jvp x v)

variable {o pair jvp}

theorem adjoint (h : Contracts o pair jvp) (x v : Triple T) (g : T) :
    pairing pair (extracted o c x g).2 v =
      pair g (expand o c .q (jvp (prepare o c x) (lanes c (reduce o c) v))) := by
  have move (d : Triple T) :
      pairing pair (lanes c (expand o c) d) v = pairing pair d (lanes c (reduce o c) v) := by
    cases p : c.packed <;> cases m : c.masked <;>
      simp [pairing, lanes, expand, reduce, p, m, h.scatter, h.mask]
  rw [routes]
  simp only [move, h.kernel]
  cases p : c.packed <;> cases m : c.masked <;>
    simp [expand, reduce, p, m, h.gather, h.mask]

#print axioms routes
#print axioms adjoint

end Flash
