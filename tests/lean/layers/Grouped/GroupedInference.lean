-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedInference
import GroupedRun

namespace GroupedInference
open TEGrouped GroupedAdmission GroupedRun GroupedDerivative
variable {e : Nat} (c : Request e)

structure Inference : Prop where
  valid : ValidConfig c
  recipe : c.recipe = .plain
  bf16 : c.half
  noGrad : c.grad = false
  debug : c.debug = false
  calibration : c.calibration = false
  offload : c.offload = false

private theorem plain_values {X Y W : Type} [Add Y] [Zero Y] [Add W] [Zero W]
    {op : Kernels X Y W} {r : Linear X Y W} (hk : Contract op r)
    {k : GroupedMetadata.Children} (hm : GroupedMetadata.Contract k)
    (d : GroupedMetadata.Dims) (m : GroupedMetadata.Flags)
    (p : Params d.e Y W) (x : Fin d.e → List X) :
    let g : Fin d.e → List Y := fun _ => []
    let cfg : Config :=
      ⟨m.bias, m.ret, false, false, false, false, false, false, false, false, m.grouped⟩
    let value := reference r cfg p x g
    let description := GroupedMetadata.expected d m
    plain op k d m (pack p x g) =
      ⟨value.y, value.returned, description.out, description.returned, false⟩ := by
  let g : Fin d.e → List Y := fun _ => []
  have cutX : ∀ i, cut (pack p x g) (pack p x g).x i = x i :=
    cut_cat (pack p x g) x (fun _ => rfl)
  dsimp only [g] at cutX
  simp only [plain, cutX, hm.plain, hm.group, hk.fwd, GroupedMetadata.expected, reference]
  cases m.bias <;> cases m.ret <;> cases m.grouped <;> cases m.sb <;> rfl

theorem plain_forward (ok : Inference c)
    {op : Ops (localn c) (localk c)} (hk : Contract op exactRows)
    {k : GroupedMetadata.Children} (hm : GroupedMetadata.Contract k)
    (dev : Nat) (p : Weights c) (x : Inputs c)
    (splits : c.splits = List.ofFn fun i => (x i).length) :
    let d := dims c x dev
    let m := plainFlags c
    let g : Outputs c := fun _ => []
    let value := reference exactRows (config c) p x g
    let description := GroupedMetadata.expected d m
    PythonAccepts c ∧ d.rows = c.splits.sum ∧
    plain op k d m (pack p x g) =
      ⟨value.y, value.returned, description.out, description.returned, false⟩ := by
  refine ⟨((valid_iff_python c).mp ok.valid).2, ?_, ?_⟩
  · rw [splits]
    rfl
  · exact plain_values hk hm (dims c x dev) (plainFlags c) p x

variable {X Y W : Type} (op : Kernels X Y W)
  {k : GroupedMetadata.Children} (hm : GroupedMetadata.Contract k)
  (d : GroupedMetadata.Dims) (q : GroupedQuantized.Quantizers X Y W)
  (ctrl : Flags) (a : GroupedQuantized.Args X Y W)

def columns := ctrl.cache && ctrl.recompute && !ctrl.phase && !ctrl.high && !ctrl.dequant

def reuse := ctrl.cache && !ctrl.first && ctrl.present && (ctrl.columns || !columns ctrl)

def weight := if reuse ctrl then a.cached else q.w a.w

include hm in
theorem no_grad :
    quantized op k d q ctrl a =
      { y := op.fwd (weight q ctrl a) (q.x a.x) (if ctrl.bias then some a.b else none)
        cache := if ctrl.cache then some (weight q ctrl a)
          else if ctrl.present then some a.cached else none
        column := columns ctrl
        out := GroupedMetadata.dense [d.rows, d.n] .plainBF16 d.dev
        saved := false } := by
  simp only [quantized, hm.plain, weight, reuse, columns, Result.mk.injEq]
  (repeat' apply And.intro) <;> grind

include hm in
theorem fresh_iff (cache : ctrl.cache) :
    (quantized op k d q ctrl a).cache = some (q.w a.w) ↔
      (reuse ctrl → a.cached = q.w a.w) := by
  rw [no_grad op hm]
  cases h : reuse ctrl <;> simp [cache, weight, h]

theorem fake_real {fake real : GroupedMetadata.Children}
    (hf : GroupedMetadata.Contract fake) (hr : GroupedMetadata.Contract real) :
    (quantized op fake d q ctrl a).out = (quantized op real d q ctrl a).out ∧
    (quantized op real d q ctrl a).saved = false ∧
    (quantized op real d q ctrl a).column =
      GroupedQuantized.replayColumns ⟨ctrl.cache,ctrl.recompute,ctrl.phase,ctrl.dx,
        ctrl.high,ctrl.dequant⟩ := by
  rw [no_grad op hf, no_grad op hr, GroupedQuantized.columns]
  exact ⟨rfl,rfl,rfl⟩

#print axioms plain_forward
#print axioms no_grad
#print axioms fresh_iff
#print axioms fake_real
end GroupedInference
