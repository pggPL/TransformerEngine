-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsExperts

namespace GroupedOps.Experts

variable {X Y W S : Type} [Add Y] [Zero Y] [Add W] [Zero W]
  {k : Kernels X Y W S} {r : Linear X Y W S}

def stages (layer : Params X Y W S → Result X Y W S)
    (q : Quantized.Ops X Y W) (p : Params X Y W S) : Result X Y W S :=
  let fwd := layer { p with x := q.xRow p.x, w := q.wRow p.w }
  let dgrad := layer { p with w := q.wColumn p.w, g := q.dyRow p.g }
  let wgrad := layer { p with x := q.xColumn p.x, g := q.dyColumn p.g }
  { fwd with dx := dgrad.dx, dw := wgrad.dw, main := wgrad.main }

theorem products (hk : Contract k r) (q : Quantized.Ops X Y W)
    (c : Config) (p : Params X Y W S) :
    extracted k q c p = stages (reference r { c with db := true }) q p := by
  have layer : grouped k c = reference r { c with db := true } := funext (grouped_correct hk c)
  rw [← layer]
  rfl

theorem dispatch (hk : Contract k r) (q : Quantized.Ops X Y W)
    (c : Config) (p : Params X Y W S) :
    extracted k q {c with graph := true} p = extracted k q {c with graph := false} p := by
  rw [products hk, products hk]
  rfl

theorem bias_from_original (hk : Contract k r) (q : Quantized.Ops X Y W)
    (c : Config) (p : Params X Y W S) :
    let actual := extracted k q c p
    actual.db = (grouped k c p).db ∧ actual.ds = (grouped k c p).ds := by
  rw [products hk, grouped_correct hk]
  exact ⟨rfl, rfl⟩

#print axioms products
#print axioms dispatch
#print axioms bias_from_original
end GroupedOps.Experts
