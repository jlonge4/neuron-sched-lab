import MixedSched.Basic

/-! The chunk cap of a step with running decodes. -/

set_option linter.unusedSimpArgs false

namespace MixedSched

/-- Configuration rules. The first four are checked at startup
(`resolve_mixed_chunk_buckets`: each bucket a positive multiple of 128 and of the KV
block size). `room` is not checked anywhere: the budget must hold the largest running
batch plus one aligned chunk, or `_mixed_chunk_cap` returns None with decodes running
(see `Counterexample.lean`). -/
structure Valid (c : Cfg) : Prop where
  bs_pos   : 0 < c.bs
  cmax_pos : 0 < c.cmax
  cmax_128 : c.cmax % 128 = 0
  cmax_bs  : c.cmax % c.bs = 0
  room     : c.maxRun + align c ≤ c.budget

theorem align_pos (c : Cfg) (hv : Valid c) : 0 < align c := by
  unfold align; exact Nat.lcm_pos (by decide) hv.bs_pos

theorem bs_dvd_align (c : Cfg) : c.bs ∣ align c := Nat.dvd_lcm_right _ _

theorem align_dvd_cmax (c : Cfg) (hv : Valid c) : align c ∣ c.cmax :=
  Nat.lcm_dvd (Nat.dvd_of_mod_eq_zero hv.cmax_128) (Nat.dvd_of_mod_eq_zero hv.cmax_bs)

theorem align_le_cmax (c : Cfg) (hv : Valid c) : align c ≤ c.cmax :=
  Nat.le_of_dvd hv.cmax_pos (align_dvd_cmax c hv)

/-- Facts about the chunk cap of a step with `0 < D ≤ maxRun` decodes. -/
structure CapOk (c : Cfg) (run : List Req) (cc : Nat) : Prop where
  eq    : chunkCap c run = some cc
  pos   : 0 < cc
  le    : cc ≤ c.cmax
  dvd   : c.bs ∣ cc
  fits  : cc + nDec run ≤ c.budget

theorem capOk (c : Cfg) (hv : Valid c) (run : List Req)
    (hd : 0 < nDec run) (hl : nDec run ≤ c.maxRun) :
    CapOk c run (min c.cmax ((c.budget - nDec run) / align c * align c)) := by
  have ha := align_pos c hv
  have hr := hv.room
  have hal := align_le_cmax c hv
  -- the room holds at least one aligned chunk
  have h1 : align c ≤ (c.budget - nDec run) / align c * align c := by
    have : 1 ≤ (c.budget - nDec run) / align c :=
      (Nat.le_div_iff_mul_le ha).2 (by omega)
    calc align c = 1 * align c := by omega
      _ ≤ _ := Nat.mul_le_mul_right _ this
  have h2 : (c.budget - nDec run) / align c * align c ≤ c.budget - nDec run :=
    Nat.div_mul_le_self _ _
  have hpos : 0 < min c.cmax ((c.budget - nDec run) / align c * align c) := by
    simp only [Nat.lt_min]; omega
  refine ⟨?_, hpos, Nat.min_le_left _ _, ?_, ?_⟩
  · unfold chunkCap
    simp only [show nDec run ≠ 0 by omega, ite_false]
    simp only [show min c.cmax ((c.budget - nDec run) / align c * align c) ≠ 0 by omega,
      ite_false]
  · have hd1 : c.bs ∣ c.cmax := Nat.dvd_trans (bs_dvd_align c) (align_dvd_cmax c hv)
    have hd2 : c.bs ∣ (c.budget - nDec run) / align c * align c :=
      Nat.dvd_trans (bs_dvd_align c) (Nat.dvd_mul_left _ _)
    rcases Nat.le_total c.cmax ((c.budget - nDec run) / align c * align c) with h | h
    · rw [Nat.min_eq_left h]; exact hd1
    · rw [Nat.min_eq_right h]; exact hd2
  · have := Nat.min_le_right c.cmax ((c.budget - nDec run) / align c * align c)
    omega

theorem limits_cap {c : Cfg} {run : List Req} {cc : Nat} (h : CapOk c run cc) :
    limits c run = (cc + nDec run, cc) := by
  simp [limits, h.eq]

theorem limits_noDec (c : Cfg) (run : List Req) (h : nDec run = 0) :
    limits c run = (c.budget, c.thr) := by
  simp [limits, chunkCap, h]

/-- In a step with decodes, the base call grants every running request its full cost. -/
theorem runPass_cap {c : Cfg} {run : List Req} {cc : Nat} (h : CapOk c run cc)
    (hp : nPre run ≤ 1) :
    runPass cc (cc + nDec run) run = run.map (cost cc) := by
  apply runPass_full
  have := sum_cost_le h.pos run
  have : cc * nPre run ≤ cc := by
    calc cc * nPre run ≤ cc * 1 := Nat.mul_le_mul_left _ hp
      _ = cc := by omega
  omega

end MixedSched
