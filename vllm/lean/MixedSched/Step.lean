import MixedSched.Cap

/-! Invariants of reachable states, and what one step schedules. -/

set_option linter.unusedSimpArgs false

namespace MixedSched

/-- The invariant of every reachable state (given `Valid`). -/
structure Good (c : Cfg) (s : St) : Prop where
  one : nPre s.run ≤ 1
  cap : s.run.length ≤ c.maxRun
  al  : ∀ r ∈ s.run, r.pre = true → r.done % c.bs = 0 ∨ nDec s.run = 0
  len : ∀ r ∈ s.run, 0 < r.outLeft ∧ max r.done r.pend + r.outLeft ≤ c.maxLen
  wf  : ∀ w ∈ s.wait, WfNew c w

/-! ## Lists -/

theorem mem_zip_map {f : Req → Nat} : ∀ {l : List Req} {p : Req × Nat},
    p ∈ l.zip (l.map f) → p.2 = f p.1 ∧ p.1 ∈ l
  | [], _, h => by simp at h
  | r :: l, p, h => by
    simp only [List.map, List.zip_cons_cons, List.mem_cons] at h
    rcases h with rfl | h
    · simp
    · have := mem_zip_map h; exact ⟨this.1, List.mem_cons_of_mem _ this.2⟩

theorem zip_map_mem {f : Req → Nat} : ∀ {l : List Req} {r : Req},
    r ∈ l → (r, f r) ∈ l.zip (l.map f)
  | [], _, h => by simp at h
  | x :: l, r, h => by
    simp only [List.map, List.zip_cons_cons, List.mem_cons] at h ⊢
    rcases h with rfl | h
    · exact Or.inl rfl
    · exact Or.inr (zip_map_mem h)

theorem mem_zip_fst {l : List Req} {g : List Nat} {p : Req × Nat}
    (h : p ∈ l.zip g) : p.1 ∈ l := (List.of_mem_zip h).1

theorem mem_advance {L : List (Req × Nat)} {r : Req} (h : r ∈ advance L) :
    ∃ p ∈ L, r = upd p.1 p.2 ∧ 0 < r.outLeft := by
  simp only [advance, List.mem_filter, List.mem_map, alive, decide_eq_true_eq] at h
  obtain ⟨⟨p, hp, rfl⟩, h2⟩ := h
  exact ⟨p, hp, rfl, h2⟩

theorem advance_length_le (L : List (Req × Nat)) : (advance L).length ≤ L.length := by
  unfold advance
  exact Nat.le_trans (List.length_filter_le _ _) (by simp)

/-! ## One request -/

theorem upd_done (r : Req) (n : Nat) : (upd r n).done = r.done + n := by
  unfold upd; split <;> (try split) <;> simp_all

theorem upd_pend (r : Req) (n : Nat) : (upd r n).pend = r.pend := by
  unfold upd; split <;> (try split) <;> simp_all

theorem upd_dec {r : Req} (h : r.pre = false) (n : Nat) : (upd r n).pre = false := by
  simp only [Req.pre, decide_eq_false_iff_not, Nat.not_lt] at h ⊢
  rw [upd_done, upd_pend]; omega

/-- A prefill chunk of a multiple of the block size, or one that ends the prefill,
leaves the next chunk aligned. -/
theorem upd_align {r : Req} {n bs cc : Nat} (ha : r.done % bs = 0) (hd : bs ∣ cc)
    (hn : n = min (r.pend - r.done) cc) (hp : (upd r n).pre = true) :
    (upd r n).done % bs = 0 := by
  rw [pre_iff, upd_done, upd_pend] at hp
  rw [upd_done]
  have : n = cc := by omega
  subst this
  obtain ⟨k, rfl⟩ := hd
  rw [Nat.add_mul_mod_self_left]; exact ha

theorem upd_len {r : Req} {n L : Nat} (hn : n ≤ r.need) (ho : 0 < r.outLeft)
    (hl : max r.done r.pend + r.outLeft ≤ L) :
    max (upd r n).done (upd r n).pend + (upd r n).outLeft ≤ L := by
  unfold Req.need Req.pre at hn
  unfold upd
  split
  · simp [*]
  · split
    · simp only; split at hn <;> simp_all <;> omega
    · simp only; split at hn <;> simp_all <;> omega

theorem cost_pre_eq {t : Nat} {r : Req} (h : r.pre = true) (ht : 0 < t) :
    cost t r = min (r.pend - r.done) t := by
  unfold cost; rw [need_pre h]; split <;> omega

/-! ## Counting prefills -/

theorem nPre_cons (x : Req) (l : List Req) :
    nPre (x :: l) = (if x.pre then 1 else 0) + nPre l := by
  unfold nPre; cases h : x.pre <;> simp [List.filter_cons, h] <;> omega

theorem nDec_cons (x : Req) (l : List Req) :
    nDec (x :: l) = (if x.pre then 0 else 1) + nDec l := by
  unfold nDec; cases h : x.pre <;> simp [List.filter_cons, h] <;> omega

theorem advance_cons (p : Req × Nat) (L : List (Req × Nat)) :
    advance (p :: L) =
      if alive (upd p.1 p.2) then upd p.1 p.2 :: advance L else advance L := by
  unfold advance; simp only [List.map, List.filter_cons]

theorem nPre_advance : ∀ (L : List (Req × Nat)), nPre (advance L) ≤ nPre (L.map Prod.fst)
  | [] => by simp [advance, nPre]
  | p :: L => by
    have ih := nPre_advance L
    rw [advance_cons, List.map_cons, nPre_cons]
    cases hp : p.1.pre
    · have hu := upd_dec hp p.2
      split
      · rw [nPre_cons, hu]; simp; omega
      · simp; omega
    · split
      · rw [nPre_cons]; split <;> simp <;> omega
      · simp; omega

theorem map_fst_zip_eq {l : List Req} {g : List Nat} (h : g.length = l.length) :
    (l.zip g).map Prod.fst = l := List.map_fst_zip (by omega)

end MixedSched
