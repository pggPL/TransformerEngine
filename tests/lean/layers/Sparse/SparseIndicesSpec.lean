-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Sparse.Indices

structure Query where
  token : Int
  total : Int
  start : Int
  offset : Int
  limit : Int
  ratio : Int
  window : Int

def Valid (q : Query) : Prop :=
  0 ≤ q.start ∧ q.start ≤ q.token ∧ q.token < q.total ∧
  0 ≤ q.offset ∧ q.offset ≤ q.limit ∧ 0 < q.ratio ∧ 0 < q.window

def Visible (q : Query) (j : Int) : Prop :=
  q.offset ≤ j ∧ j < q.limit ∧ (j - q.offset + 1) * q.ratio ≤ q.token - q.start + 1

instance (q : Query) (j : Int) : Decidable (Visible q j) := by unfold Visible; infer_instance

end Sparse.Indices
