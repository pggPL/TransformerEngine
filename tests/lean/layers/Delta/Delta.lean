-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDelta

namespace Delta

variable {α μ : Type} [Inhabited α]

def token (s : Shape) (l : Layout) (x : Tensor α) : Tensor α :=
  match l with
  | .thd => x
  | .bshd => fun
    | i :: ds => x (i / s.length :: i % s.length :: ds)
    | _ => default
  | .sbhd => fun
    | i :: ds => x (i % s.length :: i / s.length :: ds)
    | _ => default

def update (s : Shape) (l : Layout) (x : Tensor α) : Tensor α
  | i :: ds => token s l x (i / s.house :: i % s.house :: ds)
  | _ => default

theorem householder_order (s : Shape) (l : Layout) (x : Tensor α)
    (t j : Nat) (hj : j < s.house) (ds : List Nat) :
    update s l x ((t * s.house + j) :: ds) = token s l x (t :: j :: ds) := by
  have hn := Nat.zero_lt_of_lt hj
  simp [update, Nat.mul_comm t, Nat.mul_add_div hn, Nat.mod_eq_of_lt hj, Nat.div_eq_of_lt hj]

def keywords (v : Variant) : List String :=
  let base := ["scale", "use_beta_sigmoid_in_kernel", "use_qk_l2norm_in_kernel"]
  match v with
  | .gdn => ["initial_state", "scale", "use_qk_l2norm_in_kernel"]
  | .gdn2 => ["allow_neg_eigval", "beta_guard", "initial_state"] ++ base
  | .gdp | .kda =>
    ["a_log", "allow_neg_eigval", "dt_bias", "gate_domain"] ++
      (match v with | .kda => ["gate_lower_bound"] | _ => []) ++
      ["initial_state", "safe_gate"] ++ base

def saved (v : Variant) (m : Metadata μ) : List (Option μ) :=
  let tail := match v with
    | .gdn => ["initial_state"]
    | .gdn2 => ["w", "initial_state"]
    | .gdp | .kda => ["initial_state", "a_log", "dt_bias"]
  (["query_layer", "key_layer", "value_layer", "g", "beta"] ++ tail).map m

def request (s : Shape) (x : String → Tensor α) (m : Metadata μ)
    (v : Variant) (l : Layout) (final : Bool) : Request α μ :=
  let read := token s l
  let write := match v with | .gdp => update s l | _ => read
  let args := [read (x "query_layer"), write (x "key_layer"), write (x "value_layer"),
               read (x "g"), write (x "beta")]
  let extra := match v with | .gdp => [m "num_householder"] | _ => []
  ⟨v, l, args ++ (match v with | .gdn2 => [read (x "w")] | _ => []),
    m "offsets" :: extra, (keywords v).map fun key => (key, m key), final⟩

def restore (s : Shape) (l : Layout) (final : Bool) (out : Tensor α × Tensor α) : Result α :=
  let y := match l with
    | .thd => flatten s out.1
    | .bshd => dense s out.1
    | .sbhd => swap (dense s out.1)
  (y, if final then some out.2 else none)

theorem dispatch (s : Shape) (x : String → Tensor α) (m : Metadata μ)
    (kernel : Kernel α μ) (checkpoint : Checkpoint α μ)
    (v : Variant) (l : Layout) (ck final : Bool) :
    extracted s x m kernel checkpoint v l ck final =
      let out := restore s l final (kernel (request s x m v l final))
      if ck then checkpoint (saved v m) out else out := by
  cases v <;> cases l <;> cases ck <;> cases final <;> rfl

theorem forward (s : Shape) (x : String → Tensor α) (m : Metadata μ)
    (kernel : Kernel α μ) (checkpoint : Checkpoint α μ)
    (v : Variant) (l : Layout) (ck final : Bool) (y state : Tensor α)
    (native : kernel (request s x m v l final) = (y, state))
    (replay : ∀ out, checkpoint (saved v m) out = out) :
    extracted s x m kernel checkpoint v l ck final = restore s l final (y, state) := by
  rw [dispatch, native]
  simp [replay]

theorem output_coordinate (s : Shape) (l : Layout) (final : Bool) (y state : Tensor α)
    (b t h d : Nat) (hd : d < s.width) :
    let out := (restore s l final (y, state)).1
    let j := h * s.width + d
    match l with
    | .thd => out [t, j] = y [t, h, d]
    | .bshd => out [b, t, j] = y [b * s.length + t, h, d]
    | .sbhd => out [t, b, j] = y [b * s.length + t, h, d] := by
  have hn := Nat.zero_lt_of_lt hd
  cases l <;> simp [restore, swap, flatten, dense, Nat.mul_comm h, Nat.mul_add_div hn,
    Nat.mod_eq_of_lt hd, Nat.div_eq_of_lt hd]

#print axioms householder_order
#print axioms dispatch
#print axioms forward
#print axioms output_coordinate

end Delta
