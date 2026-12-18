-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaAdmission

namespace Delta.Public

open Correctness

def AllowedHeads (c : Config) (v : Variant) : Prop :=
  (v ≠ .gdn → (c.key = 64 ∨ c.key = 128) ∧ (c.value = 64 ∨ c.value = 128)) ∧
  (v = .gdp → 0 < c.house)

def Prepared (c : Config) (v : Variant) : Prop :=
  c.cuda ∧ c.gpu ∧ 0 < c.parts ∧ c.parts ∣ c.heads ∧
  (c.parts = 1 ∨ c.group ∨ c.late) ∧ AllowedHeads c v

def GateRules (g : Gates) (v : Variant) (d : Domain) : Prop :=
  g.g ∧ g.beta ∧ (v ≠ .gdn → g.negative → g.sigmoid) ∧
  (v = .gdn2 → g.w ∧ (g.guard → g.norm)) ∧
  (v = .gdp ∨ v = .kda →
    d ≠ .invalid ∧ (g.safe → d = .log) ∧
    (g.amplitude ∨ g.bias ∨ (v = .kda ∧ g.lower) → g.safe))

theorem prepare_iff (c : Config) (v : Variant) :
    constructed c v ↔ Prepared c v := by
  cases v <;> simp [constructed, Prepared, AllowedHeads, Nat.dvd_iff_mod_eq_zero] <;> grind

theorem gates_iff (g : Gates) (v : Variant) (d : Domain) :
    accepted g v d ↔ GateRules g v d := by
  cases v <;> cases d <;> simp [accepted, GateRules] <;> grind

theorem partition_heads (c : Config) (v : Variant) (ok : constructed c v) :
    c.heads / c.parts * c.parts = c.heads := by
  exact Nat.div_mul_cancel ((prepare_iff c v).mp ok).2.2.2.1

def Fits (c : Config) (x : Geometry) (v : Variant) (l : Layout) (a : Lane) : Prop :=
  x.tokens a = x.tokens .query_layer ∧ (l ≠ .thd → x.batch a = x.batch .query_layer) ∧
  x.heads a = c.heads / c.parts ∧ (expanded v a → x.house a = c.house)

def Matches (c : Config) (x : Geometry) (hasState : Bool) (v : Variant) (l : Layout) : Prop :=
  Fits c x v l .query_layer ∧ Fits c x v l .key_layer ∧ Fits c x v l .value_layer ∧
  Fits c x v l .g ∧ Fits c x v l .beta ∧
  x.width .query_layer = c.key ∧ x.width .key_layer = c.key ∧ x.width .value_layer = c.value ∧
  (v = .gdn2 → Fits c x v l .w ∧ x.width .w = c.value ∧ x.width .beta = c.key) ∧
  (v = .gdn2 ∨ v = .kda → x.width .g = c.key) ∧
  (hasState →
    x.batch .initial_state = (match l with | .thd => x.sequences | _ => x.batch .query_layer) ∧
    x.heads .initial_state = c.heads / c.parts ∧ x.stateValue = c.value ∧
    x.width .initial_state = c.key)

theorem shapes_iff (c : Config) (x : Geometry) (hasState : Bool) (v : Variant) (l : Layout) :
    validated c x hasState v l ↔ Matches c x hasState v l := by
  cases v <;> cases l <;> simp [validated, Matches, Fits, expanded] <;> grind

def SafeShapes (c : Config) (x : Geometry) (g : Gates) (v : Variant) : Prop :=
  v = .gdp ∨ v = .kda →
    (g.amplitude → x.heads .a_log = c.heads / c.parts) ∧
    (g.bias → x.heads .dt_bias = c.heads / c.parts ∧ (v = .kda → x.width .dt_bias = c.key))

def Lengths (now : Key) (o : Offsets) (v : Variant) (l : Layout) : Prop :=
  (l = .thd → o.present) ∧
  (o.present → o.rank = 1 ∧ o.int32 ∧ o.device = now.device ∧ 2 ≤ o.count ∧
    (l ≠ .thd → v = .gdn ∧ o.count = now.batch + 1))

theorem safe_iff (c : Config) (x : Geometry) (g : Gates) (v : Variant) :
    safe c x g v ↔ SafeShapes c x g v := by
  cases v <;> simp [safe, SafeShapes] <;> grind

theorem lengths_iff (now : Key) (o : Offsets) (v : Variant) (l : Layout) :
    lengths now o v l ↔ Lengths now o v l := by
  cases v <;> cases l <;> simp [lengths, Lengths] <;> grind

structure Call where
  c : Config
  v : Variant
  l : Layout
  x : Geometry
  g : Gates
  d : Domain
  state : Bool
  device : Nat
  offsets : Offsets

def Call.key (a : Call) : Key :=
  ⟨a.device, a.x.batch .query_layer, a.x.tokens .query_layer⟩

def ModelScope (a : Call) : Prop :=
  a.l = .thd → a.x.sequences + 1 = a.offsets.count

def PythonAccepts (a : Call) : Prop :=
  constructed a.c a.v ∧ accepted a.g a.v a.d ∧ validated a.c a.x a.state a.v a.l ∧
  safe a.c a.x a.g a.v ∧ lengths a.key a.offsets a.v a.l

def ValidConfig (a : Call) : Prop :=
  ModelScope a ∧ Prepared a.c a.v ∧ GateRules a.g a.v a.d ∧ Matches a.c a.x a.state a.v a.l ∧
  SafeShapes a.c a.x a.g a.v ∧ Lengths a.key a.offsets a.v a.l

theorem valid_iff_python (a : Call) :
    ValidConfig a ↔ ModelScope a ∧ PythonAccepts a := by
  simp only [ValidConfig, PythonAccepts, prepare_iff, gates_iff, shapes_iff, safe_iff, lengths_iff]

def fresh (k : Key) : Ramp := ⟨k.device, k.batch + 1, k.length⟩

theorem cache_hit (now old : Key) (prior : Ramp) (warm : Bool) :
    (resolve now old prior warm).allocated = false ↔ warm ∧ old = now := by
  cases now
  cases old
  simp [resolve]
  grind

theorem cache_correct (now old : Key) (prior : Ramp) (warm : Bool)
    (consistent : warm → prior = fresh old) :
    let updated := resolve now old prior warm
    updated.key = now ∧ updated.offsets = fresh now := by
  cases now
  cases old
  simp [resolve]
  grind [fresh]

theorem checkpoint_reuse (now old : Key) (prior : Ramp) (warm : Bool)
    (consistent : warm → prior = fresh old) :
    let initial := resolve now old prior warm
    resolve now initial.key initial.offsets true = ⟨now, fresh now, false⟩ := by
  obtain ⟨h, r⟩ := cache_correct now old prior warm consistent
  dsimp only
  rw [h, r]
  simp [resolve]

#print axioms prepare_iff
#print axioms gates_iff
#print axioms partition_heads
#print axioms shapes_iff
#print axioms valid_iff_python
#print axioms cache_hit
#print axioms cache_correct
#print axioms checkpoint_reuse
end Delta.Public
