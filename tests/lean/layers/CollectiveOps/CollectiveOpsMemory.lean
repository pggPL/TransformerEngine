-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedCollectiveOpsMemory
open LayerMemory
namespace CollectiveStorage

def returned (op : Op) (one dense : Bool) (chunk whole : Nat) :=
  if one then 0 else
    match op with
    | .AllGather => whole
    | .ReduceScatter => chunk
    | .AllReduce => if dense then 0 else chunk

def extra (op : Op) (one dense : Bool) (chunk whole scratch : Nat) :=
  if one then 0 else
    scratch + match op with
    | .AllGather => whole + if dense then 0 else chunk
    | .ReduceScatter => chunk + if dense then 0 else whole
    | .AllReduce => if dense then 0 else chunk

def dual : Op → Option Op
  | .AllGather => some .ReduceScatter
  | .ReduceScatter => some .AllGather
  | .AllReduce => none

def inputBytes (op : Op) (chunk whole : Nat) :=
  match op with
  | .ReduceScatter => whole
  | _ => chunk

def outputBytes (op : Op) (chunk whole : Nat) :=
  match op with
  | .AllGather => whole
  | _ => chunk

theorem storage (op : Op) (other ranks elements bytes wf wb : Nat) (dense gradDense : Bool) :
    let one := decide (ranks = 1)
    let chunk := elements * bytes
    let whole := ranks * chunk
    let entry := other + inputBytes op chunk whole
    let f := [forward op one dense chunk whole wf]
    let saved := entry + returned op one dense chunk whole
    let incoming := endLive entry f + outputBytes op chunk whole
    let b := [backward op one gradDense chunk whole wb]
    valid entry f ∧ peak entry f = entry + extra op one dense chunk whole wf ∧
      endLive entry f = saved ∧ valid incoming b ∧
      peak incoming b = incoming + ((dual op).map
        (fun d => extra d one gradDense chunk whole wb)).getD 0 ∧
      endLive incoming b = incoming + ((dual op).map
        (fun d => returned d one gradDense chunk whole)).getD 0 := by
  dsimp only
  cases op <;> cases dense <;> cases gradDense <;> cases decide (ranks = 1) <;>
    simp [valid, peak, endLive, forward, backward, extra, returned, dual] <;> omega

#print axioms storage
end CollectiveStorage
