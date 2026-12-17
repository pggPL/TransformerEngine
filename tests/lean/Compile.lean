-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Decisions
import ExtractedMeta

namespace LinearMeta
open LinearState

def earlyReject (r : Route) : Bool :=
  r.delay || r.fuse || r.debug || r.dist || r.manual || r.offload || r.quantized ||
  (r.gradOn && (r.fp8Out || (r.returnX && r.dx))) || r.early

def compileSupported (r : Route) : Bool :=
  !(earlyReject r || r.unregistered || r.late)

theorem dispatch (r : Route) :
    r.first = (r.compiling && r.registered) ∧
    r.second = (r.first && !earlyReject r) ∧
    r.compiled = (r.compiling && r.registered && compileSupported r) ∧
    r.eager = !r.compiled := by
  simp only [Route.first, Route.second, Route.compiled, Route.eager, compileSupported, earlyReject]
  grind

theorem unsupported_uses_fallback (r : Route) (reject : compileSupported r = false) :
    r.compiled = false ∧ r.eager = true := by
  rw [(dispatch r).2.2.2, (dispatch r).2.2.1, reject]
  simp

theorem fake_matches_real (c : Config) (d : Dims) : fake c d = real c d := by
  rfl

#print axioms dispatch
#print axioms unsupported_uses_fallback
#print axioms fake_matches_real
end LinearMeta
