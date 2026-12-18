-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedRun
import GroupedQuantized
import GroupedRetention

namespace GroupedRun
open GroupedAdmission GroupedDerivative TEGrouped
noncomputable section

variable {e : Nat} (c : Request e)

abbrev Inputs (c : Request e) := Rows (e+1) (localk c)
abbrev Outputs (c : Request e) := Rows (e+1) (localn c)
abbrev Weights (c : Request e) := P (e+1) (localn c) (localk c)

def dims (x : Inputs c) (dev : Nat) : GroupedMetadata.Dims :=
  ⟨e+1, fun i => (x i).length, localk c, localn c, dev⟩

structure Training (x : Inputs c) (g : Outputs c) : Prop where
  valid : ValidConfig c
  splits : c.splits = List.ofFn fun i => (x i).length
  aligned : ∀ i, (x i).length = (g i).length
  uniform : ∀ i, c.train i = c.train 0
  active : c.dx ∨ c.train 0 ∨ c.bias
  bf16 : c.half
  grad : c.grad
  debug : c.debug = false
  offload : c.offload = false
  calibration : c.calibration = false
  first : c.first
  fresh : c.prior = false
  overwrite : c.overwrite = false
  drainable : c.prefer → c.delay → c.train 0 → c.bias → c.ret = false → native c

def keep := decide (c.override = .high) ||
  (decide (c.override = .regular) && c.save && (decide (c.recipe ≠ .nv) || !c.stochastic))

theorem input_policy (valid : ValidConfig c) (grad : c.grad)
    (builtin : c.recipe ≠ .custom) (regular : c.recipe = .delayed → c.override = .regular) :
    saved c = some (c.train 0 && keep c) := by
  have plain := valid.1.2.2.2.1
  have delayed : c.recipe = .delayed → c.train 0 → c.save = false := by
    intro h
    exact valid.2.2.2.2.2.2.2.2.2.2.2.2 h (regular h) grad
  cases h : c.recipe <;> cases o : c.override <;>
    simp [saved, keep, h, o] <;> grind

def agrees (x : Inputs c) (dev : Nat) : Prop :=
  PythonAccepts c ∧
  (∀ i, deliveredTo c i = c.train i) ∧
  (dims c x dev).rows = c.splits.sum ∧
  (if c.mode = .row then (dims c x dev).k * c.tp else (dims c x dev).k) = c.k ∧
  (if c.mode = .column then (dims c x dev).n * c.tp else (dims c x dev).n) = c.n

theorem setup {x : Inputs c} {g : Outputs c} (ok : Training c x g) (dev : Nat) :
    agrees c x dev := by
  have sizes := local_sizes c ok.valid
  refine ⟨((valid_iff_python c).mp ok.valid).2, (trainable_iff c).mpr ?_, ?_,
    sizes.1, sizes.2.1⟩
  · simp [ok.uniform]
  · rw [ok.splits]
    rfl

def plainFlags : GroupedMetadata.Flags :=
  ⟨c.bias, c.ret, pythonRoute c, c.singleW, c.singleB, c.dx, weight_requires_grad c,
    c.delay, c.fuse, c.save⟩

variable {ops : Ops (localn c) (localk c)}

theorem plain (hk : Contract ops exactRows)
    {fake real : GroupedMetadata.Children} (hf : GroupedMetadata.Contract fake)
    (hr : GroupedMetadata.Contract real) (dev : Nat)
    (p : Weights c) (x u : Inputs c) (g : Outputs c)
    (h z : Fin (e+1) → V (localn c)) (v : Fin (e+1) → W (localn c) (localk c))
    (ok : Training c x g) (recipe : c.recipe = .plain)
    (hu : ∀ i, (x i).length = (u i).length)
    (dx : c.dx = false → ∀ i, u i = List.replicate (x i).length 0)
    (dw : c.train 0 = false → ∀ i, v i = 0) :
    let d := dims c x dev
    let m := plainFlags c
    let a := config c
    let actual := python ops a (pack p x g)
    let report := GroupedMetadata.python real d m
    agrees c x dev ∧ drain c.prefer a ∧
    actual = reference exactRows { a with grouped := native c, dw := c.train 0 } p x g ∧
    HasDerivAt (fun t =>
      let moved := move p v z t
      let rows := fun j => shiftRows t (x j) (u j)
      ∑ i, loss moved rows g h i (python ops a (pack moved rows g)))
      (∑ i, slope a p x u g h v z i actual) 0 ∧
    saved c = some (m.dw && m.save) ∧
    report = GroupedMetadata.expected d m ∧
    GroupedMetadata.python fake d m = report ∧
    report.out = GroupedMetadata.dense [actual.y.length, d.n] .plainBF16 dev ∧
    report.dx = ((actual.dx.map fun rows =>
      GroupedMetadata.dense [rows.length, d.k] .plainBF16 dev).getD .absent) := by
  have step : PlainStep c :=
    ⟨ok.valid, recipe, ok.grad, ok.debug, ok.offload, ok.calibration, ok.drainable⟩
  have accepted := accepted_plain hk c step p x g ok.aligned
  have policy := input_policy c ok.valid ok.grad (by simp [recipe]) (by simp [recipe])
  dsimp only
  refine ⟨setup c ok dev, accepted.2.1, accepted.2.2,
    layer_derivative hk _ _ _ _ _ _ _ _ hu ok.aligned dx dw ?_ ok.fresh,
    ?_, GroupedMetadata.metadata hr _ _, GroupedMetadata.fake_real hf hr _ _, ?_, ?_⟩
  · simp [config, ok.first]
  · simpa [plainFlags, weight_requires_grad, keep, recipe,
      ok.valid.1.2.2.2.1 recipe] using policy
  · rw [GroupedMetadata.metadata hr, accepted.2.2]
    simp [GroupedMetadata.expected, reference, cat, List.length_flatten, dims,
      GroupedMetadata.Dims.rows, List.map_ofFn, Function.comp_def]
  · rw [GroupedMetadata.metadata hr, accepted.2.2]
    cases hd : c.dx <;> simp [GroupedMetadata.expected, reference, plainFlags, config, hd, cat,
      List.length_flatten, dims, GroupedMetadata.Dims.rows, List.map_ofFn, Function.comp_def,
      ← ok.aligned]

def recipeOf : GroupedRetention.Family → Recipe
  | .delayed => .delayed
  | .current => .current
  | .block => .block
  | .mx => .mx
  | .nv => .nv

structure Quantized (f : GroupedRetention.Family) (x : Inputs c) (g : Outputs c) : Prop
    extends Training c x g where
  recipe : c.recipe = recipeOf f
  regular : c.recipe = .delayed → c.override = .regular
  applied : c.ret = false
  packed : c.singleB = (c.singleW && c.bias)

abbrev Q (c : Request e) :=
  GroupedQuantized.Quantizers (V (localk c)) (V (localn c)) (W (localn c) (localk c))

structure Preserves (q : Q c) : Prop where
  x : ∀ a, (q.x a).length = a.length
  g : ∀ a, (q.g a).length = a.length
  dequant : ∀ a, (q.dequantx a).length = a.length

def qflags : GroupedQuantized.Flags :=
  ⟨true, c.first, false, false, c.dx, weight_requires_grad c, (saved c).getD false, applyBias c,
    decide (c.override = .high), decide (c.override = .dequant)⟩

def retention : GroupedRetention.Flags :=
  ⟨pythonRoute c, c.singleW, c.dx, weight_requires_grad c, c.bias,
    decide (c.override = .high), decide (c.override = .dequant), (saved c).getD false, true, c.delay, c.fuse⟩

def args (p : Weights c) (x : Inputs c) (g : Outputs c) (i : Fin (e+1)) :
    GroupedQuantized.Args (V (localk c)) (V (localn c)) (W (localn c) (localk c)) :=
  ⟨x i, g i, p.weight i, p.bias i, 0⟩

private theorem raw_input (f : GroupedRetention.Family) (x : Inputs c) (dev : Nat)
    (policy : saved c = some (c.train 0 && keep c)) :
    ((GroupedRetention.expected f (dims c x dev) (retention c)).inputs.head? =
        some (.raw (GroupedMetadata.dense [(dims c x dev).rows, localk c] .plainBF16 dev))) ↔
      (c.train 0 && keep c) := by
  cases ho : c.override <;> cases hw : c.train 0 <;> cases hg : pythonRoute c <;>
    simp [GroupedRetention.expected, retention, dims, weight_requires_grad, policy, keep,
      ho, hw, hg, List.ofFn_succ] <;> grind

theorem quantized (hk : Contract ops exactRows)
    {fake real : GroupedRetention.Children} (hf : GroupedRetention.Contract fake)
    (hr : GroupedRetention.Contract real) (dev : Nat) (q : Q c) (shape : Preserves c q)
    (f : GroupedRetention.Family) (p : Weights c) (x : Inputs c) (g : Outputs c)
    (ok : Quantized c f x g) :
    let d := dims c x dev
    let m := retention c
    let values := fun i => GroupedQuantized.python ops q (qflags c) (args c p x g i)
    let report := GroupedRetention.python real f d m
    agrees c x dev ∧
    (qflags c).bias = m.bias ∧ (m.packed && m.bias) = c.singleB ∧ m.grouped = native c ∧
    (∀ i, values i = GroupedQuantized.math exactRows q (qflags c) (args c p x g i) ∧
      (values i).cache = some (q.w (p.weight i)) ∧ (values i).y.length = (x i).length ∧
      (values i).save = (c.train 0 && keep c) ∧
      (values i).dw.isSome = c.train i ∧ (values i).dx.isSome = c.dx) ∧
    report = GroupedRetention.expected f d m ∧
    GroupedRetention.python fake f d m = report ∧
    report.out = GroupedMetadata.dense [(cat fun i => (values i).y).length, d.n] .plainBF16 dev ∧
    (∀ i, report.inputs.head? = some (.raw
      (GroupedMetadata.dense [d.rows, d.k] .plainBF16 dev)) ↔ (values i).save) := by
  have builtin : c.recipe ≠ .custom := by cases f <;> simp [ok.recipe, recipeOf]
  have policy := input_policy c ok.valid ok.grad builtin ok.regular
  have lengths (i : Fin (e+1)) :
      (GroupedQuantized.backwardInput q (qflags c) (args c p x g i)).length =
        (GroupedQuantized.dy q (qflags c) (args c p x g i)).length := by
    cases ho : c.override <;>
      simp [GroupedQuantized.backwardInput, GroupedQuantized.dy, qflags, args, shape.x,
        shape.g, shape.dequant, ok.aligned, ho]
  have math (i : Fin (e+1)) := GroupedQuantized.values_correct hk q _ _ (lengths i)
  have ys (i : Fin (e+1)) :
      (GroupedQuantized.python ops q (qflags c) (args c p x g i)).y.length = (x i).length := by
    rw [math]
    simp [GroupedQuantized.math, args, shape.x]
  have keeps (i : Fin (e+1)) :
      (GroupedQuantized.python ops q (qflags c) (args c p x g i)).save = (c.train 0 && keep c) := by
    rw [math]
    cases ho : c.override <;>
      simp [GroupedQuantized.math, qflags, policy, weight_requires_grad, keep, ho]
  dsimp only
  have bias : (qflags c).bias = (retention c).bias := by
    simp [qflags, applyBias, ok.applied, retention]
  refine ⟨setup c ok.toTraining dev, bias, ok.packed.symm, route c, ?_,
    GroupedRetention.metadata hr _ _ _,
    GroupedRetention.fake_real hf hr _ _ _, ?_, ?_⟩
  · intro i
    refine ⟨math i, ?_, ys i, keeps i, ?_, ?_⟩ <;>
      rw [math] <;> cases hw : c.train 0 <;> cases hd : c.dx <;>
      simp [GroupedQuantized.math, GroupedQuantized.weight, GroupedQuantized.reuse,
        qflags, args, weight_requires_grad, ok.uniform, hw, hd]
  · rw [GroupedRetention.metadata hr]
    simp [GroupedRetention.expected, cat, List.length_flatten, dims,
      GroupedMetadata.Dims.rows, List.map_ofFn, Function.comp_def, ys]
  · intro i
    rw [GroupedRetention.metadata hr, keeps]
    exact raw_input c f x dev policy

end
#print axioms input_policy
#print axioms plain
#print axioms quantized
end GroupedRun
