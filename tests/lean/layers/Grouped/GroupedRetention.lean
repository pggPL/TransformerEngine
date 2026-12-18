-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedRetention

namespace GroupedRetention
open GroupedMetadata

def expected (f : Family) (d : Dims) (c : Flags) : Report :=
  let plain := fun s => dense s .plainBF16 d.dev
  let x := plain [d.rows, d.k]
  let w := plain [d.n, d.k]
  let b := plain [d.n]
  let native := c.grouped && !c.high && !c.dequant
  let packed := native && c.packed
  let original := c.high || (c.save && !c.dequant)
  let cols := c.dx && !c.high && !c.dequant
  let full := fun s => Saved.quantizedBF16 f .weight packed true cols s d.dev
  let work := if packed then [full [d.e, d.n, d.k]] else List.replicate d.e (full [d.n,d.k])
  let weightSlots := fun active : Bool =>
    if packed then [if active then plain [d.e,d.n,d.k] else .absent]
    else List.replicate d.e (if active then w else .absent)
  { out := plain [d.rows, d.n]
    inputs := if native then
        [if c.dw then (if original then .raw x else
            .quantizedBF16 f .input true false true [d.rows,d.k] d.dev) else .absent]
      else if !c.dw then List.replicate d.e .absent
      else if original then .raw x :: List.replicate (d.e-1) .absent
      else List.ofFn fun i : Fin d.e =>
        .quantizedBF16 f .input false c.dequant (!c.dequant) [d.sizes i,d.k] d.dev
    weights := if native && !c.dx then
        (if packed then [.absent] else List.replicate d.e .absent)
      else work
    originals := if native then [] else List.replicate d.e (if c.dx && c.high then w else .absent)
    cache := if c.cache then work else []
    biases := if c.bias && !native then List.replicate d.e b else []
    dx := if c.dx then x else .absent
    dw := weightSlots (c.dw && !c.fuse && !c.delay)
    db := if !c.bias then [] else if packed then [plain [d.e,d.n]] else List.replicate d.e b
    stored := weightSlots (c.dw && !c.fuse && c.delay) }

theorem metadata {k : Children} (hk : Contract k) (f : Family) (d : Dims) (c : Flags) :
    python k f d c = expected f d c := by
  simp only [python, expected, hk.plain, hk.encode, Report.mk.injEq]
  (repeat' apply And.intro) <;> grind

theorem fake_real {fake real : Children} (hf : Contract fake) (hr : Contract real)
    (f : Family) (d : Dims) (c : Flags) :
    python fake f d c = python real f d c := by
  rw [metadata hf, metadata hr]

#print axioms metadata
#print axioms fake_real
end GroupedRetention
