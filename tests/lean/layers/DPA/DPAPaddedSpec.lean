-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Pad

structure Support where
  equal : Bool
  fp8 : Bool
  active : Bool
  packed : Bool
  flash : Bool
  fused : Bool
  largerFlash : Bool
  largerFused : Bool

structure Cache where
  invalidate : Bool
  packed : Bool
  training : Bool
  backend : Bool

structure Public where
  equal : Bool
  left : Bool
  pad : Bool
  maximum : Bool
  thd : Bool
  replay : Bool

structure Route where
  q : Nat
  k : Nat
  v : Nat
  keep : Nat
  changed : Bool
  maximum : Bool

end Pad
