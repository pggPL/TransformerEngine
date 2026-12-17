-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Decisions
import ExtractedMeta

namespace LinearMeta
open LinearState

def needsColumns (c : Columns) : Bool :=
  !c.override && !c.fsdp &&
  ((c.gradOn && c.dx) || (!c.gradOn && c.cache && c.region && !c.replay))

theorem weight_columns (c : Columns) :
    c.fake = needsColumns c ∧ c.real = (needsColumns c && !c.dist) := by
  simp only [Columns.real, Columns.fake, Columns.forReplay, needsColumns]
  grind

theorem local_weight_columns (c : Columns) (localWeight : c.dist = false) :
    c.fake = c.real := by
  rw [(weight_columns c).1, (weight_columns c).2, localWeight]
  simp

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

theorem delayed_scaling (compiling : Bool) : delayedRejected compiling = compiling := by
  cases compiling <;> rfl

theorem quantized_rs_dgrad (mp : Bool) : quantizedRsRejected mp = mp := by
  cases mp <;> rfl

theorem fake_matches_real (c : Core.Config) (d : Dims) : Core.fake c d = Core.real c d := by
  rfl

theorem block_recipes (c : Blocks.Config) (d : Dims) : Blocks.fake c d = Blocks.real c d := by
  rfl

theorem quantized_outputs (c : Outputs.Config) (d : Dims) :
    Outputs.fake c d = Outputs.real c d := by
  rfl

theorem userbuffers (c : Overlap.Config) (d : Dims) : Overlap.fake c d = Overlap.real c d := by
  rfl

theorem cublasmp (c : CublasMp.Config) (d : Dims) : CublasMp.fake c d = CublasMp.real c d := by
  rfl

theorem recompute (c : Replay.Config) (d : Dims) :
    Replay.first_fake c d = Replay.first_real c d ∧ Replay.fake c d = Replay.real c d ∧
    (Replay.first_real c d).out = (Replay.real c d).out := by
  exact ⟨rfl, rfl, rfl⟩

theorem recompute_userbuffers (c : ReplayUB.Config) (d : Dims) :
    ReplayUB.first_fake c d = ReplayUB.first_real c d ∧ ReplayUB.fake c d = ReplayUB.real c d ∧
    (ReplayUB.first_real c d).out = (ReplayUB.real c d).out := by
  exact ⟨rfl, rfl, rfl⟩

theorem recompute_cublasmp (c : ReplayMp.Config) (d : Dims) :
    ReplayMp.first_fake c d = ReplayMp.first_real c d ∧ ReplayMp.fake c d = ReplayMp.real c d ∧
    (ReplayMp.first_real c d).out = (ReplayMp.real c d).out := by
  exact ⟨rfl, rfl, rfl⟩

theorem replay_no_new_workspace (c : Replay.Config) (d : Dims) (h : c.cache ≠ .miss) :
    (Replay.real c d).workspace = .absent ∧ (Replay.fake c d).workspace = .absent := by
  simp [Replay.real, Replay.fake, Replay.real_workspace, Replay.fake_workspace, h]

theorem replay_ub_no_new_workspace (c : ReplayUB.Config) (d : Dims) (h : c.cache ≠ .miss) :
    (ReplayUB.real c d).workspace = .absent ∧ (ReplayUB.fake c d).workspace = .absent := by
  simp [ReplayUB.real, ReplayUB.fake, ReplayUB.real_workspace, ReplayUB.fake_workspace, h]

theorem replay_mp_no_new_workspace (c : ReplayMp.Config) (d : Dims) (h : c.cache ≠ .miss) :
    (ReplayMp.real c d).workspace = .absent ∧ (ReplayMp.fake c d).workspace = .absent := by
  simp [ReplayMp.real, ReplayMp.fake, ReplayMp.real_workspace, ReplayMp.fake_workspace, h]

#print axioms weight_columns
#print axioms local_weight_columns
#print axioms dispatch
#print axioms unsupported_uses_fallback
#print axioms delayed_scaling
#print axioms quantized_rs_dgrad
#print axioms fake_matches_real
#print axioms block_recipes
#print axioms quantized_outputs
#print axioms userbuffers
#print axioms cublasmp
#print axioms recompute
#print axioms recompute_userbuffers
#print axioms recompute_cublasmp
#print axioms replay_no_new_workspace
#print axioms replay_ub_no_new_workspace
#print axioms replay_mp_no_new_workspace
end LinearMeta
