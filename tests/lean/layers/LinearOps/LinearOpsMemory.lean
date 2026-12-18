-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsMemory

namespace LinearOpsMemory
open LayerMemory

def Cost (xs : List Step) (kept high : Nat) : Prop :=
  ∀ live, valid live xs ∧ endLive live xs = live + kept ∧ peak live xs = live + high

private theorem join {xs ys : List Step} {a b h k : Nat} (left : Cost xs a h)
    (right : Cost ys b k) : Cost (xs ++ ys) (a + b) (max h (a + k)) := by
  intro live
  obtain ⟨vx, ex, px⟩ := left live
  obtain ⟨vy, ey, py⟩ := right (live + a)
  rw [valid_append, endLive_append, peak_append, ex, ey, px, py]
  exact ⟨⟨vx, vy⟩, by omega, by omega⟩

def Forward.saved (s : Bytes) : Forward → Nat
  | .both | .bothBias => s.qx + s.qw
  | .weight | .weightBias => s.qw
  | _ => 0

def Forward.linear (s : Bytes) : Forward → Nat
  | .dense | .denseBias => s.y + s.fwd
  | _ => s.qx + max s.packX (s.qw + max s.packW (s.y + s.fwd))

def Forward.high (s : Bytes) (f : Forward) : Nat :=
  match f with
  | .denseBias | .discardBias | .weightBias | .bothBias =>
    max (f.linear s) (f.saved s + 2 * s.y + s.addBias)
  | _ => f.linear s

theorem forward (s : Bytes) (f : Forward) :
    Cost (f.steps s) (s.y + f.saved s) (f.high s) := by
  intro live
  cases f <;> simp [Forward.steps, Forward.saved, Forward.high, Forward.linear, valid, peak,
    endLive] <;> omega

def Prepare.db (s : Bytes) : Prepare → Nat
  | .reduce | .joint => s.bias
  | _ => 0

def Prepare.dy (s : Bytes) : Prepare → Nat
  | .quantize | .joint => s.qg
  | _ => 0

def Prepare.high (s : Bytes) : Prepare → Nat
  | .skip => 0
  | .reduce => s.bias + s.reduce
  | .quantize => s.qg + s.packG
  | .joint => s.bias + s.qg + s.bgrad

theorem prepare (s : Bytes) (p : Prepare) :
    Cost (p.steps s) (p.db s + p.dy s) (p.high s) := by
  intro live
  cases p <;> simp [Prepare.steps, Prepare.db, Prepare.dy, Prepare.high, valid, peak, endLive] <;>
    omega

def Restore.live (s : Bytes) : Restore → Nat
  | .skip => 0
  | .weight => s.w
  | .both => s.x + s.w

def Restore.high (s : Bytes) : Restore → Nat
  | .skip => 0
  | .weight => s.w + s.restoreW
  | .both => s.x + max s.restoreX (s.w + s.restoreW)

theorem restore (s : Bytes) (r : Restore) :
    Cost (r.steps s) (r.live s) (r.high s) := by
  intro live
  cases r <;> simp [Restore.steps, Restore.live, Restore.high, valid, peak, endLive] <;> omega

def Gradients.dx (s : Bytes) : Gradients → Nat
  | .skip => 0
  | _ => s.x

def Gradients.dw (s : Bytes) : Gradients → Nat
  | .both => s.w
  | _ => 0

def Gradients.high (s : Bytes) : Gradients → Nat
  | .skip => 0
  | .input => s.x + s.dgrad
  | .both => s.x + max s.dgrad (s.w + s.wgrad)
  | .main => s.x + max s.dgrad s.wgrad

theorem products (s : Bytes) (g : Gradients) :
    Cost (g.steps s) (g.dx s + g.dw s) (g.high s) := by
  intro live
  cases g <;> simp [Gradients.steps, Gradients.dx, Gradients.dw, Gradients.high, valid, peak,
    endLive] <;> omega

structure Plan where
  f : Forward
  p : Prepare
  r : Restore
  g : Gradients
  hasBias : Bool
  hasMain : Bool
  keepX : Bool
  keepB : Bool

def Plan.entry (s : Bytes) (c : Plan) :=
  s.x + s.w + (if c.hasBias then s.bias else 0) + (if c.hasMain then s.w else 0)

def Plan.incoming (s : Bytes) (c : Plan) : Nat :=
  match c.p, c.g with
  | .skip, .skip => 0
  | _, _ => s.y

def Plan.backwardHigh (s : Bytes) (c : Plan) :=
  max (c.p.high s) (c.p.db s + c.p.dy s +
    max (c.r.high s) (c.r.live s + c.g.high s))

def Plan.returned (s : Bytes) (c : Plan) :=
  c.g.dw s + (if c.keepX then c.g.dx s else 0) + (if c.keepB then c.p.db s else 0)

def Plan.release (s : Bytes) (c : Plan) :=
  c.f.saved s + c.p.dy s + c.r.live s +
    (if c.keepX then 0 else c.g.dx s) + (if c.keepB then 0 else c.p.db s)

def Plan.backward (s : Bytes) (c : Plan) :=
  (c.p.steps s ++ (c.r.steps s ++ c.g.steps s)) ++ [⟨0, 0, c.release s⟩]

private theorem end_le_peak (live : Nat) (xs : List Step) :
    endLive live xs ≤ peak live xs := by
  induction xs generalizing live with
  | nil => exact Nat.le_refl _
  | cons x xs ih => exact Nat.le_trans (ih _) (Nat.le_max_right _ _)

theorem backward (s : Bytes) (c : Plan) (base : Nat) :
    let live := base + c.f.saved s
    let steps := c.backward s
    valid live steps ∧ endLive live steps = base + c.returned s ∧
      peak live steps = live + c.backwardHigh s := by
  intro live steps
  have work := join (prepare s c.p) (join (restore s c.r) (products s c.g))
  obtain ⟨v, e, p⟩ := work live
  have le := end_le_peak live (c.p.steps s ++ (c.r.steps s ++ c.g.steps s))
  rw [p, e] at le
  have balance : c.returned s + c.release s =
      c.f.saved s + (c.p.db s + c.p.dy s + (c.r.live s + (c.g.dx s + c.g.dw s))) := by
    unfold Plan.returned Plan.release
    split <;> split <;> omega
  unfold steps Plan.backward Plan.backwardHigh
  rw [endLive_append, peak_append, valid_append, e, p]
  simp only [v, true_and, valid, endLive, peak, and_true, Nat.add_zero,
    Nat.max_eq_left (Nat.sub_le _ _), Nat.max_eq_left le]
  unfold live
  omega

theorem memory (s : Bytes) (c : Plan) (other : Nat) :
    let live := other + c.entry s
    let f := c.f.steps s
    let incoming := endLive live f + c.incoming s
    let b := c.backward s
    valid live f ∧ peak live f = live + c.f.high s ∧
      endLive live f = live + (s.y + c.f.saved s) ∧
      valid incoming b ∧ peak incoming b = incoming + c.backwardHigh s ∧
      endLive incoming b = live + s.y + c.incoming s + c.returned s := by
  intro live f incoming b
  obtain ⟨vf, ef, pf⟩ := forward s c.f live
  have start : incoming = live + s.y + c.incoming s + c.f.saved s := by
    unfold incoming f
    rw [ef]
    omega
  obtain ⟨vb, eb, pb⟩ := backward s c (live + s.y + c.incoming s)
  rw [start]
  exact ⟨vf, pf, ef, vb, pb, eb⟩

#print axioms memory
end LinearOpsMemory
