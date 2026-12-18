-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPABackend

namespace Filters

def selection (c : Features) : Decision :=
  let v2 := !c.split && !c.holes && !(c.cap && c.dropout)
  let v3 := c.hopper && !c.dropout
  let v4 := !c.hopper && !c.dropout && !c.cap
  let version := if c.sink || c.maximum then 0 else
    if v4 then 4 else if v3 then 3 else if v2 then 2 else 0
  let flash := version != 0
  let fused := c.native && !c.split && !c.cap
  let unfused := !c.split && !c.holes
  let preferFlash := !c.hopper && c.dropout && flash
  let useFused := fused && !preferFlash
  ⟨flash, fused, unfused, version, flash && !useFused, useFused, unfused && !flash && !useFused⟩

set_option maxHeartbeats 800000 in
theorem backend (c : Features) : observed c = selection c := by
  rcases c with ⟨a,b,c,d,e,f,g,h⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> cases g <;> cases h <;> rfl

theorem deterministic (c : Precision) :
    supports c = (!c.deterministic ||
      (!c.sink && (!c.backward || (c.hopper && !(c.thd && c.large))))) := by
  rcases c with ⟨a,b,c,d,e,f⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl

def eligible (c : Hardware) (r : Recipe) : Bool :=
  c.native && !c.sm12 && !c.maximum && (!c.sink || c.blackwell) &&
    match r with
    | .delayed => true
    | .current => c.blackwell
    | .mx => c.blackwell && !c.mha && !c.defect && !c.thd
    | .block | .nv4 => false

theorem recipes (c : Hardware) (r : Recipe) : fp8 c r = eligible c r := by
  cases r <;> simp [fp8, eligible] <;> grind

def expected (c : Formats) : Recipe → Option Probe
  | .delayed => some ⟨.e4, .e4, .e5, .e5, .scalar, false, false⟩
  | .current => some ⟨.e4, if c.plainOut then .bf16 else .e4, .e5, .bf16, .scalar, false, false⟩
  | .mx => some ⟨.e4, .bf16, .e5, .bf16, .block, c.thd, true⟩
  | .block | .nv4 => none

theorem probe (c : Formats) (r : Recipe) : formats c r = expected c r := by
  cases r <;> simp [formats, expected]

#print axioms backend
#print axioms deterministic
#print axioms recipes
#print axioms probe

end Filters
