-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoERouting

namespace MoE.Routing

theorem extras (c : Channels) : internalExtras c ↔ Internal c := by
  cases h : c.counts <;> cases w : c.weights <;> simp [internalExtras, Internal, h, w, and_assoc]

theorem hardware (c : Config) : available c ↔ Ready c := by
  unfold available Ready
  grind

theorem push_width (c : Config) : push c = Tile c := by
  unfold push Tile
  omega

theorem eligibility (c : Config) : ¬ rejects c ↔ Eligible c := by
  cases mode : c.recipe <;> cases inter : c.interleaved <;>
    simp [rejects, Eligible, Chunk, Transport, not_or, not_and, mode, inter, push_width, hardware] <;>
    grind

theorem uniform_transport (c : Config) (h : ¬ rejects c) :
    c.recipe = c.send ∧ c.recipe = c.receive := by
  have t := (eligibility c).mp h
  unfold Eligible Transport at t
  grind

theorem window (w : Window) : ¬ windowRejects w ↔ ValidWindow w := by
  simp [windowRejects, ValidWindow, not_or, extras, eligibility]
  grind

#print axioms window
#print axioms extras
#print axioms hardware
#print axioms push_width
#print axioms eligibility
#print axioms uniform_transport

end MoE.Routing
