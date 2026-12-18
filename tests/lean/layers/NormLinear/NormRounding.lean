-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Rounding

namespace NormRounding
open Joint TELinear

variable {m n k : ℕ} {α : Type}

def pack (reset : Bool) (x : Mat m k) (g : Mat m n) : Request n k :=
  ⟨m, ⟨{ (default : Config) with w := { (default : LinearState.W) with
    dw := true, fuse := true, known := true, first := reset } }, x, 0, 0, g, 0, 0⟩⟩

private theorem sequence (t : Tex n k) (x : α → Mat m k) (g : α → Mat m n)
    (s : Runtime n k) (hs : s.p.fifo = []) (reset : Bool) (first : α) (xs : List α) :
    ∃ ys last, Run t s (pack reset (x first) (g first) ::
      xs.map (fun a => pack false (x a) (g a))) ys last ∧ last.p.fifo = [] := by
  induction xs generalizing s reset first with
  | nil =>
    let q := pack reset (x first) (g first)
    have v : Valid q.a s := ⟨rfl, fun _ _ => hs, fun h => nomatch h⟩
    exact ⟨_, _, Run.call q.a v (Run.done _), hs⟩
  | cons a xs ih =>
    let q := pack reset (x first) (g first)
    have v : Valid q.a s := ⟨rfl, fun _ _ => hs, fun h => nomatch h⟩
    obtain ⟨ys, last, run, done⟩ := ih (execute t q.a s).2 hs false a
    exact ⟨_, _, Run.call q.a v run, done⟩

theorem error (t : Tex n k) (x : α → Mat m k) (g : α → Mat m n)
    (step : Bool → Mat n k → α → Mat n k)
    (hreset : ∀ old a, step true old a = t.nt (x a) (g a))
    (hadd : ∀ old a, step false old a = t.adds.fusedAdd old (t.nt (x a) (g a)))
    (i : Fin n) (j : Fin k) (old : Mat n k) (first : α) (xs : List α)
    (err : Request n k → ℝ)
    (base : |t.nt (x first) (g first) i j - dW (g first) (x first) i j| ≤
      err (pack true (x first) (g first)))
    (steps : Within i j t err (t.nt (x first) (g first))
      (xs.map (fun a => pack false (x a) (g a)))) :
    |(xs.foldl (step false) (step true old first)) i j -
      ((first :: xs).map (fun a => dW (g a) (x a))).sum i j| ≤
      err (pack true (x first) (g first)) + (xs.map (fun a => err (pack false (x a) (g a)))).sum := by
  obtain ⟨_, _, run, done⟩ := sequence t x g initial rfl true first xs
  have reset : (pack true (x first) (g first)).fused true := ⟨rfl, rfl, rfl⟩
  have adds : ∀ p ∈ xs.map (fun a => pack false (x a) (g a)), p.fused false := by
    intro p h
    obtain ⟨a, _, rfl⟩ := List.mem_map.mp h
    exact ⟨rfl, rfl, rfl⟩
  have bound := main_grad_error i j run done reset adds err base steps
  rw [rounded_buffer run done reset adds, List.foldl_map] at bound
  rw [hreset, show step false = (fun z a => t.adds.fusedAdd z (t.nt (x a) (g a))) from
    funext (fun z => funext (hadd z))]
  simpa only [List.map_cons, List.map_map, List.sum_cons, Function.comp_def,
    Request.delta, Request.raw, roundAdd, pack] using bound

#print axioms error

end NormRounding
