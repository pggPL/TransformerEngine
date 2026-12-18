-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaTypes
import Mathlib.Analysis.Calculus.Deriv.Mul

namespace Delta.Types

open Correctness Public

abbrev DType := LinearMeta.DType

def HalfType (x : DType) : Prop := x = .fp16 ∨ x = .bf16

def FloatType (x : DType) : Prop := x = .fp32 ∨ HalfType x

def TokenTypes (x : Fields) (v : Variant) : Prop :=
  let q := x.dtype .query_layer
  let common := fun a => x.device a = x.device .query_layer
  let gate := fun a => x.dtype a = .fp32 ∨ x.dtype a = q
  x.cuda .query_layer ∧ x.cuda .key_layer ∧ x.cuda .value_layer ∧
  common .key_layer ∧ common .value_layer ∧ common .g ∧ common .beta ∧
  HalfType q ∧ x.dtype .key_layer = q ∧ x.dtype .value_layer = q ∧
  match v with
  | .gdn => x.dtype .g = .fp32 ∧ x.dtype .beta = .fp32
  | .gdn2 => gate .g ∧ x.dtype .beta = q ∧ x.dtype .w = q ∧ common .w
  | .gdp => gate .g ∧ gate .beta
  | .kda => FloatType (x.dtype .g) ∧ gate .beta

def ExtraTypes (x : Fields) (a : Public.Call) : Prop :=
  let common := fun t => x.device t = x.device .query_layer
  (a.state → common .initial_state ∧ x.dtype .initial_state = .fp32) ∧
  (a.v = .gdp ∨ a.v = .kda →
    (a.g.amplitude → common .a_log ∧ FloatType (x.dtype .a_log)) ∧
    (a.g.bias → common .dt_bias ∧ FloatType (x.dtype .dt_bias)))

theorem tokens_iff (x : Fields) (v : Variant) :
    core x v ↔ TokenTypes x v := by
  cases v <;> simp [core, TokenTypes, FloatType, HalfType] <;> grind (splits := 18)

theorem extras_iff (x : Fields) (a : Public.Call) :
    initial x a.state a.v ∧ safeTypes x a.g a.v ↔ ExtraTypes x a := by
  cases h : a.v <;> simp [initial, safeTypes, ExtraTypes, FloatType, HalfType,h] <;>
    grind (splits := 18)

def Bound (x : Fields) (a : Public.Call) : Prop :=
  a.device = x.device .query_layer ∧ a.c.gpu = x.cuda .query_layer

theorem admission (a : Public.Call) (x : Fields) (bind : Bound x a) :
    ValidConfig a ∧ TokenTypes x a.v ∧ ExtraTypes x a ∧
      a.device = x.device .query_layer ∧ x.cuda .query_layer ↔
    ModelScope a ∧ PythonAccepts a ∧ core x a.v ∧ initial x a.state a.v ∧ safeTypes x a.g a.v := by
  rw [valid_iff_python,tokens_iff,extras_iff]
  have cuda : TokenTypes x a.v → x.cuda .query_layer := fun h => h.1
  grind [Bound]

def dims (a : Public.Call) (x : Fields) : Dims where
  batch := match a.l with | .thd => a.x.sequences | _ => a.x.batch .query_layer
  length := a.x.tokens .query_layer
  tokens := a.x.tokens .query_layer
  key := a.c.key
  value := a.c.value
  heads := a.c.heads / a.c.parts
  house := a.c.house
  device := x.device .query_layer
  dtype := x.dtype .query_layer
  gateType := x.dtype .g
  betaType := x.dtype .beta
  amplitudeType := x.dtype .a_log
  biasType := x.dtype .dt_bias
  initial := a.state
  amplitude := a.g.amplitude
  bias := a.g.bias

def tag : Slot → Option (DType × Nat)
  | .plain _ dtype device => some (dtype,device)
  | _ => none

def field (x : Fields) (i : Lane) := some (x.dtype i,x.device i)

def auxiliary (a : Public.Call) (x : Fields) : List (Option (DType × Nat)) :=
  (if a.state then field x .initial_state else none) ::
  match a.v with
  | .gdp | .kda =>
    [if a.g.amplitude then field x .a_log else none, if a.g.bias then field x .dt_bias else none]
  | _ => []

private theorem token_tags (a : Public.Call) (x : Fields) (tok : TokenTypes x a.v)
    (view : Lane → L) :
    ((lanes a.v).map fun i => wrap (dims a x) a.v i (view i)).map tag = (lanes a.v).map (field x) := by
  cases h : a.v <;>
    simp [TokenTypes,h,lanes,tag,field,wrap,dims] at tok ⊢ <;> grind

private theorem extra_tags (a : Public.Call) (x : Fields) (ext : ExtraTypes x a) :
    (extras (dims a x) a.v).map tag = auxiliary a x := by
  cases h : a.v <;>
    simp [ExtraTypes,h,extras,state,dims,auxiliary,field] at ext ⊢ <;>
    split_ifs <;> simp [tag] <;> grind

theorem preserved (a : Public.Call) (x : Fields)
    (tok : core x a.v) (ext : initial x a.state a.v ∧ safeTypes x a.g a.v)
    (ck final : Bool) (c : Child) (saved : List Slot)
    (hc : c = contract (dims a x) a.v a.l final saved) :
    let obs := observe (dims a x) a.v a.l (extractedTape a.v a.l ck final) c
    let expected := (lanes a.v).map (field x) ++ auxiliary a x
    obs.packed.map tag = expected ∧ obs.dx.map tag = expected ∧
      (ck → obs.saved.map tag = expected) := by
  have ht := token_tags a x ((tokens_iff x a.v).mp tok)
  have he := extra_tags a x ((extras_iff x a).mp ext)
  rw [metadata_correct _ _ _ _ _ _ _ hc]
  cases ck <;> simp [metadata,ht,he]

#print axioms tokens_iff
#print axioms extras_iff
#print axioms admission
#print axioms preserved
end Delta.Types

namespace Delta.Complete

open Correctness Public Types

def shape (a : Public.Call) : Shape :=
  ⟨a.x.tokens .query_layer, a.c.house, a.c.value⟩

def present (a : Public.Call) (i : Lane) : Bool :=
  supported a.v i && match i with
  | .initial_state => a.state
  | .a_log => a.g.amplitude
  | .dt_bias => a.g.bias
  | _ => true

def supplied (a : Public.Call) (u : Lane → T) : Inputs :=
  fun i => if present a i then some (u i) else none

def scalar (x : ℝ) : Option T := some (fun _ => x)
def flag (b : Bool) := scalar (if b then 1 else 0)

def controls (a : Public.Call) (scale low : ℝ) (offsets : T) : Metadata T
  | "offsets" => some offsets
  | "scale" => scalar scale
  | "num_householder" => scalar a.c.house
  | "allow_neg_eigval" => flag a.g.negative
  | "use_beta_sigmoid_in_kernel" => flag a.g.sigmoid
  | "use_qk_l2norm_in_kernel" => flag a.g.norm
  | "beta_guard" => flag a.g.guard
  | "safe_gate" => flag a.g.safe
  | "gate_domain" => scalar (match a.d with | .log => 1 | _ => 0)
  | "gate_lower_bound" => if a.g.lower then scalar low else none
  | _ => none

def Ready (a : Public.Call) (x : Fields) : Prop :=
  Bound x a ∧ ModelScope a ∧ PythonAccepts a ∧ core x a.v ∧ initial x a.state a.v ∧
  safeTypes x a.g a.v

def InRange (a : Public.Call) (x : Fields) (p : Points) : Prop :=
  (∀ i ∈ p.inputs, present a i.lane) ∧
  ∀ z ∈ p.outputs, z.1 < rows (dims a x) a.l ∧ z.2.1 < (dims a x).heads ∧
    z.2.2 < (dims a x).value

theorem layer (a : Public.Call) (x : Fields) (p : Points) (ck final : Bool)
    (ready : Ready a x) (bounds : InRange a x p)
    (scale low : ℝ) (offsets : T)
    (k : Kernel ℝ T) (back : Reverse) (checkpoint : Checkpoint ℝ T)
    (u : ℝ → Lane → T) (du : Lane → T) (g : Pair) (valid : (ℝ → Native) → Prop)
    (native : KernelVJP k back p valid)
    (replay : ∀ args out, checkpoint args out = out)
    (ok : valid (fun t => prepare (shape a) a.l a.v final (controls a scale low offsets)
      (supplied a (u t))))
    (direction : ∀ i ∈ p.inputs,
      HasDerivAt (fun t => u t i.lane (address (shape a) a.l a.v i))
        (du i.lane (address (shape a) a.l a.v i)) 0)
    (real fake : Child) (sr sf : List Slot)
    (hr : real = contract (dims a x) a.v a.l final sr)
    (hf : fake = contract (dims a x) a.v a.l final sf) :
    let s := shape a
    let m := controls a scale low offsets
    let arg := fun t => supplied a (u t)
    let result := fun t => extracted s (fields (arg t)) (options m (arg t))
      k checkpoint a.v a.l ck final
    let grad := backward s a.l a.v ck final m back (arg 0) g
    let inspect := observe (dims a x) a.v a.l (extractedTape a.v a.l ck final)
    ValidConfig a ∧
    inspect real = metadata (dims a x) a.v a.l ck final sr ∧
    (inspect real = inspect fake ↔ ck = true ∨ sr = sf) ∧
    (inspect real).dx.map tag = (lanes a.v).map (field x) ++ auxiliary a x ∧
    result 0 = restore s a.l final (k (prepare s a.l a.v final m (arg 0))) ∧
    HasDerivAt (fun t => objective s a.l p g (result t))
      (∑ i ∈ p.inputs, (grad i.lane).getD 0 (address s a.l a.v i) *
        du i.lane (address s a.l a.v i)) 0 := by
  let arg := fun t => supplied a (u t)
  let m := controls a scale low offsets
  have act (i : Cell) (hi : i ∈ p.inputs) :
      supported a.v i.lane ∧ (arg 0 i.lane).isSome := by
    have h := bounds.1 i hi
    exact ⟨(Bool.and_eq_true _ _ |>.mp h).1, by simp [arg,supplied,h]⟩
  refine ⟨((admission a x ready.1).mpr ready.2).1,
    metadata_correct _ _ _ _ _ _ _ hr, child_metadata _ _ _ _ _ _ _ _ _ hr hf,
    (preserved a x ready.2.2.2.1 ready.2.2.2.2 ck final real sr hr).2.1, ?_, ?_⟩
  · simp only [dispatch, replay, ite_self,prepare]
  · have step := python_backward (shape a) a.l a.v ck final m k back checkpoint p valid
      arg (supplied a du) g native replay ok act (fun z hz => (bounds.2 z hz).2.2)
      (by intro i hi; simpa [arg,supplied,bounds.1 i hi] using direction i hi)
    convert step using 1
    exact Finset.sum_congr rfl fun i hi => by simp [supplied,bounds.1 i hi,arg,m]

def sample (v : Variant) (l : Layout) : Public.Call :=
  { c := ⟨1,2,64,64,1,true,false,false,true⟩
    v, l
    x := ⟨fun _ => 1, fun _ => 1, fun _ => 2, fun _ => 64, fun _ => 1, 1, 64⟩
    g := ⟨true,true,true,false,false,false,false,false,false,false,false⟩
    d := .log
    state := true
    device := 0
    offsets := ⟨match l with | .thd => true | _ => false, 1, 2, 0, true⟩ }

def types (v : Variant) : Fields :=
  ⟨(fun
      | .g | .initial_state => .fp32
      | .beta => match v with | .gdn2 => .bf16 | _ => .fp32
      | _ => .bf16), fun _ => 0, fun _ => true⟩

def examplePoints : Points := ⟨{⟨.query_layer,0,[0,0]⟩}, {(0,0,0)}, ∅⟩

theorem inhabited (v : Variant) (l : Layout) :
    Ready (sample v l) (types v) ∧ InRange (sample v l) (types v) examplePoints := by
  have b : Bound (types v) (sample v l) := ⟨rfl,rfl⟩
  refine ⟨⟨b, (admission _ _ b).mp ?_⟩, ?_⟩
  · cases v <;> cases l <;>
      simp [sample,types,ValidConfig,ModelScope,Prepared,AllowedHeads,GateRules,Matches,
        Fits,expanded,SafeShapes,Lengths,Public.Call.key,TokenTypes,ExtraTypes,HalfType,FloatType]
  · cases v <;> cases l <;> simp [InRange,examplePoints,present,supported,sample,dims,rows]

theorem projection_child :
    KernelVJP (fun r => (read r .query_layer,0))
      (fun _ g i => match i with | .query_layer => g.1 | _ => 0)
      examplePoints (fun _ => True) := by
  intro r dr g _ h
  simp [examplePoints,nativeLoss] at h ⊢
  exact h.const_mul _

#print axioms layer
#print axioms inhabited
#print axioms projection_child
end Delta.Complete
