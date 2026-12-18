-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace Joint.Contracts

variable {m n k : ℕ}

def deferred (a : Batch m n k) := a.cfg.w.dw && a.cfg.w.delay

def Linear.requires (t : Tex n k) (a : Batch m n k) (s : Runtime n k) : Prop :=
  TexContracts t ∧ Valid a s

def Linear.ensures (a : Batch m n k) (before : Runtime n k)
    (out : Output m n k) (after : Runtime n k) : Prop :=
  (out, observe after) = refStep a (observe before) ∧
  after.p.fifo.length = before.p.fifo.length + (deferred a).toNat ∧
  (deferred a = true → after.p.grads.w = before.p.grads.w)

def BackwardDW.requires (trainable : Bool) (s : Runtime n k) : Prop :=
  trainable = true → s.p.fifo ≠ []

def BackwardDW.ensures (before : Runtime n k) (hooked : Bool) (after : Runtime n k) : Prop :=
  hooked = true ∧ observe after = observe before ∧
  after.p.fifo = before.p.fifo.drop 1 ∧
  after.p.grads = (before.p.fifo.take 1).foldl commit before.p.grads

def Step.requires (t : Tex n k) (a : Batch m n k) (s : Runtime n k) : Prop :=
  Linear.requires t a s ∧ s.p.fifo = []

def Step.ensures (a : Batch m n k) (before : Runtime n k)
    (out : Output m n k) (hooked : Bool) (after : Runtime n k) : Prop :=
  hooked = a.cfg.w.delay ∧ after.p.fifo = [] ∧
  (out, Snapshot.mk after.p.grads after.cache after.marked) = refStep a (observe before)

end Joint.Contracts
