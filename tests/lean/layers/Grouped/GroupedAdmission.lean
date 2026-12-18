-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedAdmission

namespace GroupedAdmission
open TEGrouped

def supported (c : Device) : Bool :=
  let blackwell := decide (100 ≤ c.cc)
  let v := c.runtime
  let eligible := c.half && decide (90 ≤ c.cc ∧ c.cc ≤ 110 ∧ 130300 ≤ c.build ∧
    130300 ≤ v ∧ (100 ≤ c.cc ∨ 130400 ≤ v))
  eligible && match c.recipe with
    | .plain => true
    | .custom | .delayed => false
    | .current => c.override == .regular && (blackwell || 130500 ≤ v)
    | .block => c.override == .regular && (blackwell || 130600 ≤ v)
    | .mx => c.override == .regular && blackwell
    | .nv => c.override == .regular && blackwell && c.e4m3 &&
        if c.rowAct then 130400 ≤ v && c.no4over6
        else !c.disableRHT && (!c.rowWeight || 130400 ≤ v)

theorem native_iff (c : Device) : pythonNative c = supported c := by
  apply Bool.eq_iff_iff.mpr
  cases h : c.recipe <;>
    simp [pythonNative, supported, h, Bool.and_eq_true, ge_iff_le] <;> grind

variable {e : Nat}

def native (c : Request e) := c.prefer && !c.debug && !c.offload && !c.calibration &&
  supported c.toDevice

theorem route (c : Request e) : pythonRoute c = native c := by
  rw [pythonRoute, native_iff]
  unfold native
  cases c.debug <;> cases c.offload <;> cases c.calibration <;> simp

def Scope (c : Request e) : Prop :=
  0 < c.tp ∧ 0 < c.n ∧ 0 < c.k ∧ (c.recipe = .plain → c.override = .regular) ∧
  (native c → c.recipe ∈ [Recipe.block, .mx, .nv] → ∀ m ∈ c.splits, 128 ∣ m)

def PythonAccepts (c : Request e) : Prop :=
  construct c ∧ dividesk c ∧ dividesn c ∧ (c.recipe = .current → current c) ∧ enter c

def ValidConfig (c : Request e) : Prop :=
  Scope c ∧
  c.ubRS = false ∧ c.ubAG = false ∧ c.mode ≠ .other ∧
  (c.mode = .column → c.tp ∣ c.n) ∧ (c.mode = .row → c.tp ∣ c.k) ∧
  (c.bias ∨ c.recipe = .current → c.tp = 1) ∧
  c.splits.length = e + 1 ∧ c.quantizedInput = false ∧
  (c.singleW ∨ c.singleB → c.prefer ∧ c.debug = false) ∧
  (c.singleW ∨ c.singleB ∧ c.bias → native c) ∧
  (native c → c.cuda) ∧
  (c.recipe = .delayed → c.override = .regular → c.grad → c.train 0 → c.save = false)

theorem valid_iff_python (c : Request e) :
    ValidConfig c ↔ Scope c ∧ PythonAccepts c := by
  simp only [ValidConfig, PythonAccepts, construct, current, dividesk, dividesn, shardk,
    shardn, enter, route, use_grouped_bias, backward_needs_input, weight_requires_grad,
    Nat.dvd_iff_mod_eq_zero]
  have pos : Scope c → 0 < c.tp := fun h => h.1
  simp
  intro h
  have := pos h
  constructor <;> intro data <;> (repeat' apply And.intro) <;> grind

theorem local_sizes (c : Request e) (h : ValidConfig c) :
    (if c.mode = .row then localk c * c.tp else localk c) = c.k ∧
    (if c.mode = .column then localn c * c.tp else localn c) = c.n ∧
    (pythonSP c ↔ 1 < c.tp ∧ c.sp) ∧ (applyBias c ↔ c.bias ∧ c.ret = false) := by
  have n := h.2.2.2.2.1
  have k := h.2.2.2.2.2.1
  cases hm : c.mode <;> simp [localk, localn, shardk, shardn, hm, pythonSP, applyBias]
  · exact Nat.div_mul_cancel (k hm)
  · exact Nat.div_mul_cancel (n hm)

def config (c : Request e) : Config :=
  ⟨c.bias, c.ret, c.dx, weight_requires_grad c, c.delay, c.fuse, c.first, c.overwrite,
   c.prior, c.save, pythonRoute c⟩

def deliveredTo (c : Request e) (i : Fin (e+1)) :=
  explicitWrite (config c) || (autogradSlot (config c) && c.train i)

theorem trainable_iff (c : Request e) :
    (∀ i, deliveredTo c i = c.train i) ↔
    (∀ i, c.train i → c.train 0) ∧ ((c.delay ∨ c.fuse) → ∀ i, c.train 0 → c.train i) := by
  simp only [deliveredTo, config, explicitWrite, autogradSlot, weight_requires_grad]
  by_cases hd : c.delay <;> by_cases hf : c.fuse <;> simp [hd, hf] <;> grind

theorem frozen_first (c : Request 1) (frozen : c.train 0 = false) (wanted : c.train 1 = true) :
    deliveredTo c 1 ≠ c.train 1 := by
  simp [deliveredTo, config, weight_requires_grad, explicitWrite, autogradSlot, frozen, wanted]

theorem drain_iff (prefer : Bool) (c : Config) :
    drain prefer c ↔ (prefer → c.delay → c.dw → c.bias → c.ret = false → c.grouped) := by
  simp [drain] <;> grind

theorem fallback_rejects :
    drain true ⟨true, false, true, true, true, false, true, false, false, false, false⟩ =
      false := rfl

def PlainStep (c : Request e) : Prop :=
  ValidConfig c ∧ c.recipe = .plain ∧ c.grad ∧ c.debug = false ∧ c.offload = false ∧
  c.calibration = false ∧ (c.prefer → c.delay → c.train 0 → c.bias → c.ret = false → native c)

theorem accepted_plain {X Y W : Type} [Add Y] [Zero Y] [Add W] [Zero W]
    {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (c : Request e) (ok : PlainStep c)
    (p : Params (e+1) Y W) (x : Fin (e+1) → List X) (g : Fin (e+1) → List Y)
    (aligned : ∀ i, (x i).length = (g i).length) :
    PythonAccepts c ∧ drain c.prefer (config c) ∧
    python k (config c) (pack p x g) =
      reference r { config c with grouped := native c, dw := c.train 0 } p x g := by
  refine ⟨((valid_iff_python c).mp ok.1).2, ?_, ?_⟩
  · rw [drain_iff]
    simpa only [config, weight_requires_grad, route] using ok.2.2.2.2.2.2
  · rw [grouped_correct hk _ p x g aligned]
    simp [config, route, weight_requires_grad]

theorem valid_buffer (c : Preallocated) :
    validBuffer c ↔ c.shape ∧ c.dtype ∧ c.device ∧ c.dense ∧ c.grad = false := by
  simp [validBuffer]

#print axioms valid_buffer
#print axioms trainable_iff
#print axioms frozen_first
#print axioms drain_iff
#print axioms fallback_rejects
#print axioms native_iff
#print axioms route
#print axioms valid_iff_python
#print axioms local_sizes
#print axioms accepted_plain
end GroupedAdmission
