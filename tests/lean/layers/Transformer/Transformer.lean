-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedTransformer

namespace TETransformer
variable {T : Type}

theorem dropPath_correct (n : Native T) (i : Nat) (enabled training : Bool) (x : T) :
    pyDropPath n i enabled training x = dropPath n i enabled training x := by
  cases enabled <;> cases training <;> rfl

theorem residual_correct (n : Native T) (t : Runtime) :
    pyResidual n t = fun i path x b skip =>
      combine n t i path skip (match b with | none => x | some y => n.add x y) := by
  funext i path x b skip
  rcases t with ⟨train, fusion, exportMode⟩
  cases train <;> cases fusion <;> cases exportMode <;> cases path <;> cases b <;> rfl

theorem transformer_correct {p : Children T} {n : Native T} {m : Model T}
    (h : Contracts p n m) (t : Runtime) (c : Config) (x e : T) :
    pyForward p (pyResidual n t) c x e = reference m n t c x e := by
  rw [residual_correct]
  rcases c with ⟨d, post, f, par, b, path⟩
  cases d <;> cases post <;> cases f <;> cases par <;> cases b <;> cases path <;>
    simp only [pyForward, h.attention, h.cross, h.mlp, h.finish] <;> rfl

#print axioms dropPath_correct
#print axioms residual_correct
#print axioms transformer_correct
end TETransformer
