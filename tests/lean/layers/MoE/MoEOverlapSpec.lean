-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MoE.Overlap

inductive Mode where
  | frozen | regular | overwrite | accumulate
  deriving DecidableEq

structure Destination where
  target : String
  add : Bool
  marked : Bool
  returned : Bool

def slot (need : Bool) (name : String) := if need then name else "_"

def activations (mx first second : Bool) : List String :=
  if mx then [slot first "data", slot first "scales", "pre"]
  else [slot first "recv", "pre", slot second "act"]

def persistent (mx : Bool) : List String :=
  if mx then ["routing","firstC","firstS","secondC","secondS"]
  else ["routing","first","second"]

def backward (mx first second : Bool) : List String :=
  if mx then
    [if second then "mx110" else "mx100", if first then "mx111" else "mx101",
      slot second "mx011", slot first "data", slot second "mx011"]
  else ["alloc","alloc","_",slot first "recv",slot second "act"]

end MoE.Overlap
