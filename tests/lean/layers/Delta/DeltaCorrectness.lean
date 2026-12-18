-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaCorrectness
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators

namespace Delta.Correctness

def lanes : Variant → List Lane
  | .gdn2 => [.query_layer, .key_layer, .value_layer, .g, .beta, .w]
  | _ => [.query_layer, .key_layer, .value_layer, .g, .beta]

def extraLanes : Variant → List Lane
  | .kda | .gdp => [.initial_state, .a_log, .dt_bias]
  | _ => [.initial_state]

def expanded : Variant → Lane → Bool
  | .gdp, .key_layer | .gdp, .value_layer | .gdp, .beta => true
  | _, _ => false

def expectedTape (v : Variant) (l : Layout) (ck final : Bool) : Tape :=
  let pre := match l with
    | .thd => []
    | .bshd => [View.merge]
    | .sbhd => [.swap, .merge]
  let post := match l with
    | .thd => [View.flat]
    | .bshd => [.dense]
    | .sbhd => [.dense, .swap, .contiguous]
  let saved := if ck then some (lanes v ++ extraLanes v) else none
  ⟨(lanes v).map fun a => (a, pre ++ if expanded v a then [.pack] else []),
    extraLanes v, post, saved, final⟩

theorem views (v : Variant) (l : Layout) (ck final : Bool) :
    extractedTape v l ck final = expectedTape v l ck final := by
  cases v <;> cases l <;> cases ck <;> cases final <;> rfl

abbrev T := Tensor ℝ
abbrev Inputs := Lane → Option T
abbrev Native := Request ℝ T
abbrev Pair := T × T

def fields (x : Inputs) : String → T
  | "query_layer" => (x .query_layer).getD 0
  | "key_layer" => (x .key_layer).getD 0
  | "value_layer" => (x .value_layer).getD 0
  | "g" => (x .g).getD 0
  | "beta" => (x .beta).getD 0
  | "w" => (x .w).getD 0
  | _ => 0

def options (m : Metadata T) (x : Inputs) : Metadata T
  | "query_layer" => x .query_layer
  | "key_layer" => x .key_layer
  | "value_layer" => x .value_layer
  | "g" => x .g
  | "beta" => x .beta
  | "w" => x .w
  | "initial_state" => x .initial_state
  | "a_log" => x .a_log
  | "dt_bias" => x .dt_bias
  | name => m name

def prepare (s : Shape) (l : Layout) (v : Variant) (final : Bool)
    (m : Metadata T) (x : Inputs) : Native :=
  request s (fields x) (options m x) v l final

def read (r : Native) : Lane → T
  | .query_layer => r.tensors[0]?.getD 0
  | .key_layer => r.tensors[1]?.getD 0
  | .value_layer => r.tensors[2]?.getD 0
  | .g => r.tensors[3]?.getD 0
  | .beta => r.tensors[4]?.getD 0
  | .w => r.tensors[5]?.getD 0
  | .initial_state => ((r.keywords.lookup "initial_state").join).getD 0
  | .a_log => ((r.keywords.lookup "a_log").join).getD 0
  | .dt_bias => ((r.keywords.lookup "dt_bias").join).getD 0

def supported : Variant → Lane → Bool
  | .gdn2, .w | .gdp, .a_log | .gdp, .dt_bias | .kda, .a_log | .kda, .dt_bias => true
  | _, .w | _, .a_log | _, .dt_bias => false
  | _, _ => true

structure Cell where
  lane : Lane
  i : ℕ
  tail : List ℕ

def position (s : Shape) : Layout → ℕ → List ℕ → List ℕ
  | .thd, t, ds => t :: ds
  | .bshd, t, ds => t / s.length :: t % s.length :: ds
  | .sbhd, t, ds => t % s.length :: t / s.length :: ds

def address (s : Shape) (l : Layout) (v : Variant) (p : Cell) :=
  match p.lane with
  | .initial_state | .a_log | .dt_bias => p.i :: p.tail
  | a => if expanded v a then
           position s l (p.i / s.house) (p.i % s.house :: p.tail)
         else position s l p.i p.tail

theorem input_coordinate (s : Shape) (l : Layout) (v : Variant) (final : Bool)
    (m : Metadata T) (x : Inputs) (p : Cell) (h : supported v p.lane) :
    read (prepare s l v final m x) p.lane (p.i :: p.tail) =
      (x p.lane).getD 0 (address s l v p) := by
  obtain ⟨a,i,ds⟩ := p
  cases v <;> cases a <;> first | rfl | (solve | cases h) | (cases l <;> rfl)

def split (n : ℕ) (g : T) : T
  | i :: j :: ds => g ((i * n + j) :: ds)
  | _ => 0

def inverse (s : Shape) (l : Layout) (g : T) :=
  match l with
  | .thd => g
  | .bshd => split s.length g
  | .sbhd => swap (split s.length g)

private theorem rebuild (i n : ℕ) : i / n * n + i % n = i := by
  rw [Nat.mul_comm, Nat.div_add_mod]

private theorem roundtrip (s : Shape) (l : Layout)
    (g : T) (i : ℕ) (ds : List ℕ) :
    inverse s l g (position s l i ds) = g (i :: ds) := by
  cases l <;> simp [position, inverse, swap, split, rebuild]

def pullInput (s : Shape) (l : Layout) (v : Variant) (x : Inputs) (grad : Lane → T) : Inputs :=
  fun a => (x a).map fun _ =>
    match a with
    | .initial_state | .a_log | .dt_bias => grad a
    | _ => inverse s l (if expanded v a then split s.house (grad a) else grad a)

theorem input_adjoint (s : Shape) (l : Layout) (v : Variant)
    (x : Inputs) (grad : Lane → T) (p : Cell) (h : (x p.lane).isSome) :
    (pullInput s l v x grad p.lane).getD 0 (address s l v p) = grad p.lane (p.i :: p.tail) := by
  obtain ⟨a,i,ds⟩ := p
  change (x a).isSome = true at h
  obtain ⟨t, ht⟩ := Option.isSome_iff_exists.mp h
  cases a <;> cases v <;>
    simp [pullInput, address, expanded, ht, roundtrip, split, rebuild]

structure Points where
  inputs : Finset Cell
  outputs : Finset (ℕ × ℕ × ℕ)
  states : Finset (List ℕ)

def pullOutput (s : Shape) (l : Layout) (final : Bool) (g : Pair) : Pair :=
  (fun
    | [t,h,d] => g.1 (position s l t [h * s.width + d])
    | _ => 0,
   if final then g.2 else 0)

def objective (s : Shape) (l : Layout) (p : Points) (g : Pair) (out : Result ℝ) :=
  (∑ z ∈ p.outputs, let a := position s l z.1 [z.2.1 * s.width + z.2.2]
                    g.1 a * out.1 a) +
  ∑ i ∈ p.states, g.2 i * out.2.getD 0 i

def nativeLoss (p : Points) (g y : Pair) :=
  (∑ z ∈ p.outputs, g.1 [z.1,z.2.1,z.2.2] * y.1 [z.1,z.2.1,z.2.2]) +
  ∑ i ∈ p.states, g.2 i * y.2 i

theorem output_adjoint (s : Shape) (l : Layout) (final : Bool) (p : Points)
    (g y : Pair) (hd : ∀ z ∈ p.outputs, z.2.2 < s.width) :
    objective s l p g (restore s l final y) = nativeLoss p (pullOutput s l final g) y := by
  unfold objective nativeLoss
  apply congrArg₂ (· + ·)
  · refine Finset.sum_congr rfl fun z hz => ?_
    have h := hd z hz
    have hw := Nat.zero_lt_of_lt h
    cases l <;> simp [position, restore, swap, flatten, dense, pullOutput,
      Nat.mul_comm z.2.1, Nat.mul_add_div hw, Nat.mod_eq_of_lt h, Nat.div_eq_of_lt h,
      rebuild]
  · cases final <;> simp [restore, pullOutput]

abbrev Reverse := Native → Pair → Lane → T

def KernelVJP (k : Kernel ℝ T) (back : Reverse) (p : Points)
    (valid : (ℝ → Native) → Prop) : Prop :=
  ∀ (r : ℝ → Native) (dr : Native) (g : Pair), valid r →
    (∀ i ∈ p.inputs, HasDerivAt (fun t => read (r t) i.lane (i.i :: i.tail))
      (read dr i.lane (i.i :: i.tail)) 0) →
    HasDerivAt (fun t => nativeLoss p g (k (r t)))
      (∑ i ∈ p.inputs, back (r 0) g i.lane (i.i :: i.tail) *
        read dr i.lane (i.i :: i.tail)) 0

def undo (s : Shape) : View → T → T
  | .swap => swap
  | .merge => split s.length
  | .pack => split s.house
  | .contiguous => id
  | .flat => fun g => fun
    | [t,h,d] => g [t,h*s.width+d]
    | _ => 0
  | .dense => fun g => fun
    | [t,h,d] => g [t/s.length,t%s.length,h*s.width+d]
    | _ => 0

def reverseInputs (s : Shape) (t : Tape) (x : Inputs) (grad : Lane → T) : Inputs :=
  fun a => (x a).map fun _ => ((t.args.lookup a).getD []).foldr (undo s) (grad a)

def reverseOutput (s : Shape) (t : Tape) (g : Pair) : Pair :=
  (t.post.foldr (undo s) g.1, if t.final then g.2 else 0)

theorem tape_input (s : Shape) (l : Layout) (v : Variant) (ck final : Bool)
    (x : Inputs) (grad : Lane → T) (a : Lane) (h : supported v a) :
    reverseInputs s (extractedTape v l ck final) x grad a = pullInput s l v x grad a := by
  rw [views]
  cases v <;> cases a <;> first | rfl | (solve | cases h) | (cases l <;> rfl)

theorem tape_output (s : Shape) (l : Layout) (v : Variant) (ck final : Bool) (g : Pair) :
    reverseOutput s (extractedTape v l ck final) g = pullOutput s l final g := by
  rw [views]
  cases l <;> rfl

def backward (s : Shape) (l : Layout) (v : Variant) (ck final : Bool) (m : Metadata T)
    (back : Reverse) (x : Inputs) (g : Pair) : Inputs :=
  let t := extractedTape v l ck final
  reverseInputs s t x (back (prepare s l v final m x) (reverseOutput s t g))

theorem python_backward (s : Shape) (l : Layout) (v : Variant) (ck final : Bool)
    (m : Metadata T) (k : Kernel ℝ T) (back : Reverse) (checkpoint : Checkpoint ℝ T)
    (p : Points) (valid : (ℝ → Native) → Prop) (x : ℝ → Inputs) (dx : Inputs) (g : Pair)
    (native : KernelVJP k back p valid)
    (replay : ∀ args out, checkpoint args out = out)
    (ok : valid (fun t => prepare s l v final m (x t)))
    (active : ∀ i ∈ p.inputs, supported v i.lane ∧ ((x 0) i.lane).isSome)
    (width : ∀ z ∈ p.outputs, z.2.2 < s.width)
    (direction : ∀ i ∈ p.inputs,
      HasDerivAt (fun t => (x t i.lane).getD 0 (address s l v i))
        ((dx i.lane).getD 0 (address s l v i)) 0) :
    HasDerivAt (fun t => objective s l p g
      (extracted s (fields (x t)) (options m (x t)) k checkpoint v l ck final))
      (∑ i ∈ p.inputs,
        ((backward s l v ck final m back (x 0) g) i.lane).getD 0 (address s l v i) *
          (dx i.lane).getD 0 (address s l v i)) 0 := by
  have child := native _ (prepare s l v final m dx) (pullOutput s l final g) ok (by
    intro i hi
    simp only [input_coordinate s l v final m _ i (active i hi).1]
    exact direction i hi)
  have output (t : ℝ) :
      objective s l p g
        (extracted s (fields (x t)) (options m (x t)) k checkpoint v l ck final) =
        nativeLoss p (pullOutput s l final g) (k (prepare s l v final m (x t))) := by
    simp only [dispatch, replay, ite_self]
    exact output_adjoint s l final p g _ width
  simp only [output]
  convert child using 1
  refine Finset.sum_congr rfl fun i hi => ?_
  simp only [backward, tape_output, tape_input _ _ _ _ _ _ _ _ (active i hi).1]
  rw [input_adjoint _ _ _ _ _ _ (active i hi).2,
    input_coordinate _ _ _ _ _ _ _ (active i hi).1]

structure Dims where
  batch : ℕ
  length : ℕ
  tokens : ℕ
  key : ℕ
  value : ℕ
  heads : ℕ
  house : ℕ
  device : ℕ
  dtype : LinearMeta.DType
  gateType : LinearMeta.DType
  betaType : LinearMeta.DType
  amplitudeType : LinearMeta.DType
  biasType : LinearMeta.DType
  initial : Bool
  amplitude : Bool
  bias : Bool

abbrev L := LinearMeta.Layout
abbrev Slot := LinearMeta.Slot

def transposeLayout (x : L) : L :=
  match x.shape, x.strides with
  | i :: j :: ds, a :: b :: ss => ⟨j :: i :: ds, b :: a :: ss⟩
  | _, _ => x

def view (d : Dims) (x : L) : View → L
  | .swap => transposeLayout x
  | .merge | .pack => match x.shape with
    | i :: j :: ds => LinearMeta.dense (i * j :: ds)
    | _ => x
  | .flat => LinearMeta.dense [d.tokens, d.heads * d.value]
  | .dense => LinearMeta.dense [d.batch, d.length, d.heads * d.value]
  | .contiguous => LinearMeta.dense x.shape

def reverseView (d : Dims) (x dy : L) : List View → L
  | [] => dy
  | a :: rest =>
    let g := reverseView d (view d x a) dy rest
    match a with
    | .swap => transposeLayout g
    | .contiguous => g
    | _ => LinearMeta.dense x.shape

def axes (d : Dims) : Layout → List ℕ
  | .thd => [d.tokens]
  | .bshd => [d.batch, d.length]
  | .sbhd => [d.length, d.batch]

def channels (d : Dims) (v : Variant) : Lane → List ℕ
  | .value_layer | .w => [d.heads, d.value]
  | .g => match v with | .kda | .gdn2 => [d.heads, d.key] | _ => [d.heads]
  | .beta => match v with | .gdn2 => [d.heads, d.key] | _ => [d.heads]
  | _ => [d.heads, d.key]

def operand (d : Dims) (v : Variant) (l : Layout) (a : Lane) : L :=
  LinearMeta.dense (axes d l ++ (if expanded v a then [d.house] else []) ++ channels d v a)

def rows (d : Dims) : Layout → ℕ
  | .thd => d.tokens
  | _ => d.batch * d.length

def nativeArg (d : Dims) (v : Variant) (l : Layout) (a : Lane) : L :=
  let t := rows d l
  LinearMeta.dense ((if expanded v a then t * d.house else t) :: channels d v a)

def wrap (d : Dims) (v : Variant) (a : Lane) (layout : L) : Slot :=
  let dtype := match a with
    | .g => match v with | .gdn => .fp32 | _ => d.gateType
    | .beta => match v with | .gdn => .fp32 | .gdn2 => d.dtype | _ => d.betaType
    | _ => d.dtype
  .plain layout dtype d.device

def state (d : Dims) (active : Bool) : Slot :=
  if active then .plain (LinearMeta.dense [d.batch,d.heads,d.value,d.key]) .fp32 d.device
  else .absent

def extras (d : Dims) (v : Variant) : List Slot :=
  state d d.initial :: match v with
  | .gdp | .kda =>
    let dt := match v with | .kda => [d.heads,d.key] | _ => [d.heads]
    [if d.amplitude then .plain (LinearMeta.dense [d.heads]) d.amplitudeType d.device else .absent,
     if d.bias then .plain (LinearMeta.dense dt) d.biasType d.device else .absent]
  | _ => []

def original (d : Dims) (v : Variant) (l : Layout) : Lane → Slot
  | .initial_state => state d d.initial
  | .a_log =>
    if d.amplitude then .plain (LinearMeta.dense [d.heads]) d.amplitudeType d.device else .absent
  | .dt_bias =>
    let dt := match v with | .kda => [d.heads,d.key] | _ => [d.heads]
    if d.bias then .plain (LinearMeta.dense dt) d.biasType d.device else .absent
  | a => wrap d v a (operand d v l a)

structure Meta where
  packed : List Slot
  output : Slot
  final : Slot
  saved : List Slot
  dy : Slot
  dstate : Slot
  dx : List Slot

structure Child where
  output : L
  final : Slot
  saved : List Slot
  gradient : Lane → L
  extras : List Slot

def contract (d : Dims) (v : Variant) (l : Layout) (final : Bool) (saved : List Slot) : Child :=
  ⟨LinearMeta.dense [rows d l, d.heads, d.value], state d final, saved,
   nativeArg d v l, extras d v⟩

def observe (d : Dims) (v : Variant) (l : Layout) (t : Tape) (c : Child) : Meta :=
  let y := t.post.foldl (view d) c.output
  let z := if t.final then c.final else .absent
  let xs := t.args.map fun (a,steps) => wrap d v a (steps.foldl (view d) (operand d v l a))
  { packed := xs ++ t.extra.map (original d v l)
    output := .plain y d.dtype d.device
    final := z
    saved := (t.saved.map fun as => as.map (original d v l)).getD c.saved
    dy := .plain (reverseView d c.output (LinearMeta.dense y.shape) t.post) d.dtype d.device
    dstate := z
    dx := (t.args.map fun (a,steps) =>
      wrap d v a (reverseView d (operand d v l a) (c.gradient a) steps)) ++ c.extras }

def metadata (d : Dims) (v : Variant) (l : Layout) (ck final : Bool)
    (saved : List Slot) : Meta :=
  let gradientLayout := fun a => match l with
    | .sbhd => transposeLayout (operand d v .bshd a)
    | _ => operand d v l a
  let original := (lanes v).map fun a => wrap d v a (operand d v l a)
  { packed := ((lanes v).map fun a => wrap d v a (nativeArg d v l a)) ++ extras d v
    output := .plain (LinearMeta.dense (axes d l ++ [d.heads*d.value])) d.dtype d.device
    final := state d final
    saved := if ck then original ++ extras d v else saved
    dy := .plain (LinearMeta.dense [rows d l,d.heads,d.value]) d.dtype d.device
    dstate := state d final
    dx := ((lanes v).map fun a => wrap d v a (gradientLayout a)) ++ extras d v }

theorem metadata_correct (d : Dims) (v : Variant) (l : Layout) (ck final : Bool)
    (c : Child) (saved : List Slot) (h : c = contract d v l final saved) :
    observe d v l (extractedTape v l ck final) c = metadata d v l ck final saved := by
  rw [views, h]
  cases l <;> cases v <;> cases final <;> cases ck <;> rfl

theorem child_metadata (d : Dims) (v : Variant) (l : Layout) (ck final : Bool)
    (real fake : Child) (sr sf : List Slot)
    (hr : real = contract d v l final sr) (hf : fake = contract d v l final sf) :
    observe d v l (extractedTape v l ck final) real =
      observe d v l (extractedTape v l ck final) fake ↔ ck = true ∨ sr = sf := by
  rw [metadata_correct d v l ck final real sr hr, metadata_correct d v l ck final fake sf hf]
  cases ck <;> simp [metadata, Meta.mk.injEq]

#print axioms views
#print axioms input_coordinate
#print axioms input_adjoint
#print axioms output_adjoint
#print axioms tape_input
#print axioms tape_output
#print axioms python_backward
#print axioms metadata_correct
#print axioms child_metadata

end Delta.Correctness
