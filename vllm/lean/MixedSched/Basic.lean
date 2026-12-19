import MixedSched.Model

/-! Arithmetic and list lemmas used by the scheduler theorems. -/

set_option linter.unusedSimpArgs false

namespace MixedSched

theorem cost_le_need (thr : Nat) (r : Req) : cost thr r ≤ r.need := by
  unfold cost; split <;> omega

theorem cost_le_thr {thr : Nat} (h : 0 < thr) (r : Req) : cost thr r ≤ thr := by
  unfold cost; split <;> omega

theorem need_dec {r : Req} (h : r.pre = false) : r.need = 1 := by
  simp [Req.need, h]

theorem need_pre {r : Req} (h : r.pre = true) : r.need = r.pend - r.done := by
  simp [Req.need, h]

theorem pre_iff (r : Req) : r.pre = true ↔ r.done < r.pend := by
  simp [Req.pre]

theorem cost_dec {thr : Nat} {r : Req} (h : r.pre = false) : cost thr r = 1 := by
  unfold cost; rw [need_dec h]; split <;> omega

theorem runPass_length (thr : Nat) : ∀ (b : Nat) (rs : List Req),
    (runPass thr b rs).length = rs.length
  | _, [] => rfl
  | b, _ :: rs => by simp [runPass, runPass_length thr _ rs]

theorem sum_runPass_le (thr : Nat) : ∀ (b : Nat) (rs : List Req), sumL (runPass thr b rs) ≤ b
  | _, [] => by simp [runPass, sumL]
  | b, r :: rs => by
    have := sum_runPass_le thr (b - min (cost thr r) b) rs
    simp only [runPass, sumL]; omega

/-- Each grant is at most the request's cost. -/
theorem runPass_le_cost (thr : Nat) : ∀ (b : Nat) (rs : List Req),
    ∀ p ∈ rs.zip (runPass thr b rs), p.2 ≤ cost thr p.1
  | _, [] => by simp [runPass]
  | b, r :: rs => by
    intro p hp
    simp only [runPass, List.zip_cons_cons, List.mem_cons] at hp
    rcases hp with rfl | hp
    · simp; omega
    · exact runPass_le_cost thr _ rs p hp

/-- With budget for every cost, every request gets its whole cost. -/
theorem runPass_full (thr : Nat) : ∀ (b : Nat) (rs : List Req),
    sumL (rs.map (cost thr)) ≤ b → runPass thr b rs = rs.map (cost thr)
  | _, [], _ => rfl
  | b, r :: rs, h => by
    simp only [List.map, sumL] at h
    simp only [runPass, List.map]
    have hm : min (cost thr r) b = cost thr r := by omega
    rw [hm, runPass_full thr _ rs (by omega)]

theorem sumL_map_eq (f : Req → Nat) (rs : List Req) :
    sumL (rs.map f) = (rs.map f).sum := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [sumL, ih]

def nPre (run : List Req) : Nat := (run.filter Req.pre).length

theorem nPre_nDec (run : List Req) : nPre run + nDec run = run.length := by
  induction run with
  | nil => rfl
  | cons r rs ih =>
    simp only [nPre, nDec] at *
    cases h : r.pre <;> simp [List.filter_cons, h] <;> omega

/-- The costs of a running list at threshold `t > 0`: at most `t` per prefill, 1 per decode. -/
theorem sum_cost_le {t : Nat} (ht : 0 < t) (run : List Req) :
    sumL (run.map (cost t)) ≤ t * nPre run + nDec run := by
  induction run with
  | nil => simp [sumL, nPre, nDec]
  | cons r rs ih =>
    simp only [List.map, sumL, nPre, nDec] at *
    cases h : r.pre
    · simp [List.filter_cons, h, cost_dec h]; omega
    · have := cost_le_thr ht r
      simp [List.filter_cons, h, Nat.mul_add]; omega

/-- With no prefill running, the costs are exactly one per request. -/
theorem sum_cost_dec {t : Nat} (run : List Req) (h : ∀ r ∈ run, r.pre = false) :
    sumL (run.map (cost t)) = nDec run := by
  induction run with
  | nil => rfl
  | cons r rs ih =>
    have hr : r.pre = false := h r (by simp)
    simp only [List.map, sumL, nDec] at *
    simp [hr, cost_dec hr]
    rw [ih (fun x hx => h x (by simp [hx]))]; omega

theorem nPre_zero_iff (run : List Req) : nPre run = 0 ↔ ∀ r ∈ run, r.pre = false := by
  simp [nPre]

theorem any_pre_iff (run : List Req) : run.any Req.pre = true ↔ 0 < nPre run := by
  simp [nPre, List.length_pos_iff_exists_mem]

end MixedSched
