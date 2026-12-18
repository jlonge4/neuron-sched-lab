import MixedSched.Step

/-! # Scheduler theorems

* `budget_ok`: a step never schedules more than `max_num_batched_tokens` (any state).
* `reach_good`: every reachable state satisfies `Good` (one prefill at most, the
  admission cap, aligned prefill starts while decodes run, `max_model_len`).
* `decodes_served`: with decodes running, every running decode gets its token.
* `one_prefill_row`: a step schedules at most one prefill row.
* `mixed_chunk`: in a mixed step, the prefill row has at most `cmax` tokens and starts
  on a KV block.
-/

set_option linter.unusedSimpArgs false

namespace MixedSched

/-! ## Small lemmas -/

theorem nPre_append (a b : List Req) : nPre (a ++ b) = nPre a + nPre b := by
  simp [nPre, List.filter_append]

theorem nPre_le_length (l : List Req) : nPre l ≤ l.length := List.length_filter_le _ _

theorem nDec_pos_of_mem {l : List Req} {r : Req} (h : r ∈ l) (hr : r.pre = false) :
    0 < nDec l := by
  unfold nDec; exact List.length_pos_of_mem (a := r) (by simp [h, hr])

theorem pre_of_nDec_zero {l : List Req} (h : nDec l = 0) : ∀ r ∈ l, r.pre = true := by
  intro r hr; cases hp : r.pre
  · have := nDec_pos_of_mem hr hp; omega
  · rfl

theorem nDec_zero_of_short {l : List Req} {r : Req} (hl : l.length ≤ 1) (hr : r ∈ l)
    (hp : r.pre = true) : nDec l = 0 := by
  match l, hl, hr with
  | [x], _, hr =>
    simp at hr; subst hr; simp [nDec, hp]

theorem wf_pre {c : Cfg} {w : Req} (h : WfNew c w) : w.pre = true := by
  rw [pre_iff]; exact h.2.1

theorem limits_fst_le (c : Cfg) (run : List Req) : (limits c run).1 ≤ c.budget := by
  unfold limits
  split
  · exact Nat.le_refl _
  · rename_i cc h
    unfold chunkCap at h
    split at h
    · cases h
    · simp only at h
      split at h
      · cases h
      · cases h
        rename_i h0 h1
        have := Nat.div_mul_le_self (c.budget - nDec run) (align c)
        have := Nat.min_le_right c.cmax ((c.budget - nDec run) / align c * align c)
        omega

theorem sum_filter_zip_le : ∀ (l : List Req) (g : List Nat),
    (((l.zip g).filter nz).map Prod.snd).sum ≤ sumL g
  | [], _ => by simp [sumL]
  | _ :: _, [] => by simp [sumL]
  | r :: l, n :: g => by
    have := sum_filter_zip_le l g
    simp only [List.zip_cons_cons, List.filter_cons, sumL]
    cases hn : nz (r, n)
    · simp only [Bool.false_eq_true, ite_false]; omega
    · simp only [ite_true, List.map_cons, List.sum_cons]; omega

/-- Facts about the admitted waiter. -/
theorem adm_some {c : Cfg} {s : St} {w : Req} {n : Nat} (h : adm c s = some (w, n)) :
    w ∈ s.wait ∧ nPre s.run = 0 ∧ s.run.length < c.maxRun ∧
      n = min (cost (thrOf c s) w) (left c s) ∧ 0 < n := by
  unfold adm admit at h
  split at h
  · cases h
  · rename_i w' rest heq
    split at h
    · cases h
    · rename_i hc
      split at h
      · cases h
      · rename_i hz
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        simp only [not_or] at hc
        obtain ⟨h1, h2, _⟩ := hc
        refine ⟨by rw [heq]; simp, ?_, by omega, rfl, by omega⟩
        have : ¬ 0 < nPre s.run := fun hp => h1 ((any_pre_iff _).2 hp)
        omega

theorem grants_length (c : Cfg) (s : St) : (grants c s).length = s.run.length :=
  runPass_length _ _ _

theorem grants_le_need {c : Cfg} {s : St} {p : Req × Nat}
    (h : p ∈ s.run.zip (grants c s)) : p.2 ≤ p.1.need :=
  Nat.le_trans (runPass_le_cost _ _ _ p h) (cost_le_need _ _)

/-- With decodes running (and a valid, good state), the step runs at the chunk cap. -/
structure CapStep (c : Cfg) (s : St) (cc : Nat) : Prop where
  ok     : CapOk c s.run cc
  grants : grants c s = s.run.map (cost cc)
  thr    : ∀ x, adm c s = some x → thrOf c s = cc

theorem visible_of_adm {c : Cfg} {s : St} {x : Req × Nat} (h : adm c s = some x) :
    visible c s = true := by
  obtain ⟨w, n⟩ := x
  obtain ⟨hw, hp0, hcap, _, _⟩ := adm_some h
  have hne : s.wait ≠ [] := List.ne_nil_of_mem hw
  have hany : s.run.any Req.pre = false := by
    cases ha : s.run.any Req.pre
    · rfl
    · have := (any_pre_iff _).1 ha; omega
  simp [visible, hany, hcap, List.isEmpty_iff, hne]

theorem thrOf_cases (c : Cfg) (s : St) :
    thrOf c s = (limits c s.run).2 ∨ (thrOf c s = 0 ∧ s.run.length ≤ 1) := by
  by_cases hc : 1 < s.run.length + (if visible c s then 1 else 0)
  · left; unfold thrOf; exact ite_eq_left_iff.2 (fun h => absurd hc h)
  · right; refine ⟨by unfold thrOf; exact ite_eq_right_iff.2 (fun h => absurd h hc), ?_⟩
    cases hv : visible c s <;>
      simp only [hv, Bool.false_eq_true, ite_false, ite_true, Nat.add_zero] at hc <;> omega

theorem thrOf_vis {c : Cfg} {s : St} (h : visible c s = true) (hl : 0 < s.run.length) :
    thrOf c s = (limits c s.run).2 := by
  unfold thrOf; rw [if_pos (by simp only [h, ite_true]; omega)]

theorem capStep {c : Cfg} {s : St} (hv : Valid c) (hg : Good c s) (hd : 0 < nDec s.run) :
    ∃ cc, CapStep c s cc := by
  have hl : nDec s.run ≤ c.maxRun := by
    have := nPre_nDec s.run; have := hg.cap; omega
  have h := capOk c hv s.run hd hl
  have hlim := limits_cap h
  have hlen := nPre_nDec s.run
  refine ⟨_, h, ?_, ?_⟩
  · unfold grants
    rcases thrOf_cases c s with h1 | ⟨h1, h2⟩
    · rw [h1, hlim]; exact runPass_cap h hg.one
    · have hdec : ∀ r ∈ s.run, r.pre = false := (nPre_zero_iff _).1 (by omega)
      rw [h1, hlim]; dsimp only
      rw [runPass_full 0 _ _ (by rw [sum_cost_dec _ hdec]; omega)]
      exact List.map_congr_left (fun r hr => by rw [cost_dec (hdec r hr), cost_dec (hdec r hr)])
  · intro x hx
    rw [thrOf_vis (visible_of_adm hx) (by omega), hlim]

/-- With decodes and no prefill running, the admitted waiter gets its whole cost at `cc`. -/
theorem capStep_left {c : Cfg} {s : St} {cc : Nat} (h : CapStep c s cc)
    (hp : nPre s.run = 0) : left c s = cc := by
  unfold left; rw [h.grants, limits_cap h.ok]
  rw [sum_cost_dec s.run ((nPre_zero_iff _).1 hp)]; omega

/-! ## Budget -/

theorem budget_ok (c : Cfg) (s : St) : ((rows c s).map Prod.snd).sum ≤ c.budget := by
  have h1 := sum_filter_zip_le s.run (grants c s)
  have h2 : sumL (grants c s) ≤ (limits c s.run).1 := sum_runPass_le _ _ _
  have h3 := limits_fst_le c s.run
  unfold rows
  rw [List.map_append, List.sum_append]
  cases ha : adm c s with
  | none => simp; omega
  | some x =>
    obtain ⟨w, n⟩ := x
    have := (adm_some ha).2.2.2.1
    have := Nat.min_le_right (cost (thrOf c s) w) (left c s)
    unfold left at *
    simp; omega

/-! ## The invariant -/

theorem good_step (c : Cfg) (s : St) (hv : Valid c) (hg : Good c s) : Good c (step c s) := by
  have hlen := grants_length c s
  have hfst : (s.run.zip (grants c s)).map Prod.fst = s.run := map_fst_zip_eq hlen
  have hpre := nPre_advance (s.run.zip (grants c s))
  rw [hfst] at hpre
  have hadvl := advance_length_le (s.run.zip (grants c s))
  have hzl : (s.run.zip (grants c s)).length = s.run.length := by simp [hlen]
  -- every member of the advanced running list
  have mem_run : ∀ r ∈ advance (s.run.zip (grants c s)),
      0 < r.outLeft ∧ max r.done r.pend + r.outLeft ≤ c.maxLen := by
    intro r hr
    obtain ⟨p, hp, rfl, ho⟩ := mem_advance hr
    have hm := mem_zip_fst hp
    exact ⟨ho, upd_len (grants_le_need hp) (hg.len _ hm).1 (hg.len _ hm).2⟩
  -- alignment of the advanced running list when decodes run
  have al_run : 0 < nDec s.run → ∀ r ∈ advance (s.run.zip (grants c s)),
      r.pre = true → r.done % c.bs = 0 := by
    intro hd r hr hp
    obtain ⟨cc, hcs⟩ := capStep hv hg hd
    obtain ⟨p, hpz, rfl, _⟩ := mem_advance hr
    rw [hcs.grants] at hpz
    obtain ⟨hp2, hp1⟩ := mem_zip_map hpz
    have hpp : p.1.pre = true := by
      cases h : p.1.pre
      · rw [upd_dec h] at hp; cases hp
      · rfl
    have ha : p.1.done % c.bs = 0 := by
      rcases hg.al _ hp1 hpp with h | h
      · exact h
      · omega
    exact upd_align ha hcs.ok.dvd (by rw [hp2, cost_pre_eq hpp hcs.ok.pos]) hp
  cases hadm : adm c s with
  | none =>
    simp only [step, hadm]
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only
    · exact Nat.le_trans hpre hg.one
    · have := hg.cap; exact Nat.le_trans hadvl (by omega)
    · intro r hr hp
      by_cases hd : 0 < nDec s.run
      · exact Or.inl (al_run hd r hr hp)
      · right
        apply nDec_zero_of_short _ hr hp
        have := nPre_nDec s.run; have := hg.one; omega
    · exact mem_run
    · exact hg.wf
  | some x =>
    obtain ⟨w, n⟩ := x
    simp only [step, hadm]
    obtain ⟨hw, hp0, hcap, hn, hnpos⟩ := adm_some hadm
    have hwf := hg.wf w hw
    have hadv1 : advance [(w, n)] = [upd w n].filter alive := rfl
    have hz : nPre (advance (s.run.zip (grants c s))) = 0 := by omega
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only
    · show nPre (advance _ ++ advance [(w, n)]) ≤ 1
      rw [nPre_append, hz]
      have := nPre_le_length (advance [(w, n)])
      have := advance_length_le [(w, n)]
      simp at this ⊢; omega
    · show (advance _ ++ advance [(w, n)]).length ≤ c.maxRun
      have := advance_length_le [(w, n)]
      simp only [List.length_append] at *; simp at this; omega
    · intro r hr hp
      show r.done % c.bs = 0 ∨ nDec (advance _ ++ advance [(w, n)]) = 0
      by_cases hd : 0 < nDec s.run
      · left
        obtain ⟨cc, hcs⟩ := capStep hv hg hd
        rcases List.mem_append.1 hr with hr | hr
        · exact al_run hd r hr hp
        · obtain ⟨p, hp', rfl, _⟩ := mem_advance hr
          simp at hp'; subst hp'
          have hl := capStep_left hcs hp0
          rw [hcs.thr _ hadm, hl] at hn
          have hwp := wf_pre hwf
          have : min (cost cc w) cc = cost cc w := Nat.min_eq_left (cost_le_thr hcs.ok.pos w)
          rw [this, cost_pre_eq hwp hcs.ok.pos] at hn
          exact upd_align hwf.1 hcs.ok.dvd hn hp
      · right
        have hrun : s.run = [] := by
          have := nPre_nDec s.run; apply List.eq_nil_of_length_eq_zero; omega
        have : advance (s.run.zip (grants c s)) = [] := by
          rw [hrun]; rfl
        rw [this, List.nil_append] at hr ⊢
        apply nDec_zero_of_short _ hr hp
        have := advance_length_le [(w, n)]; simpa using this
    · intro r hr
      rcases List.mem_append.1 hr with hr | hr
      · exact mem_run r hr
      · obtain ⟨p, hp', rfl, ho⟩ := mem_advance hr
        simp at hp'; subst hp'
        refine ⟨ho, upd_len ?_ hwf.2.2.1 ?_⟩
        · have := Nat.min_le_left (cost (thrOf c s) w) (left c s)
          have := cost_le_need (thrOf c s) w
          simp only at *; omega
        · have : max w.done w.pend = w.pend := Nat.max_eq_right (Nat.le_of_lt hwf.2.1)
          rw [this]; exact hwf.2.2.2
    · intro x hx; exact hg.wf x (List.mem_of_mem_tail hx)

theorem good_init (c : Cfg) : Good c ⟨[], []⟩ :=
  ⟨by simp [nPre], by simp, by simp, by simp, by simp⟩

theorem good_arrive {c : Cfg} {s : St} {w : Req} (hg : Good c s) (hw : WfNew c w) :
    Good c (arrive s w) := by
  refine ⟨hg.one, hg.cap, hg.al, hg.len, ?_⟩
  intro x hx
  simp [arrive] at hx
  rcases hx with hx | rfl
  · exact hg.wf x hx
  · exact hw

theorem reach_good {c : Cfg} (hv : Valid c) {s : St} (h : Reach c s) : Good c s := by
  induction h with
  | init => exact good_init c
  | step _ ih => exact good_step c _ hv ih
  | arrive _ hw ih => exact good_arrive ih hw

/-! ## What a step schedules -/

theorem mem_rows {c : Cfg} {s : St} {p : Req × Nat} (h : p ∈ rows c s) :
    p ∈ s.run.zip (grants c s) ∨ adm c s = some p := by
  unfold rows at h
  rcases List.mem_append.1 h with h | h
  · left; exact (List.mem_filter.1 h).1
  · right; cases ha : adm c s <;> simp_all

/-- With decodes running, every running decode gets exactly one token. -/
theorem decodes_served {c : Cfg} (hv : Valid c) {s : St} (hs : Reach c s)
    (hd : 0 < nDec s.run) : ∀ r ∈ s.run, r.pre = false → (r, 1) ∈ rows c s := by
  intro r hr hp
  have hg := reach_good hv hs
  obtain ⟨cc, hcs⟩ := capStep hv hg hd
  unfold rows
  apply List.mem_append_left
  have := zip_map_mem (f := cost cc) hr
  rw [cost_dec hp] at this
  rw [hcs.grants]; exact List.mem_filter.2 ⟨this, by simp [nz]⟩

theorem nPreRows_le : ∀ (L : List (Req × Nat)),
    ((L.filter nz).filter (fun p => p.1.pre)).length ≤ nPre (L.map Prod.fst)
  | [] => by simp [nPre]
  | p :: L => by
    have ih := nPreRows_le L
    rw [List.map_cons, nPre_cons, List.filter_cons]
    cases h2 : nz p
    · simp only [Bool.false_eq_true, ite_false]; omega
    · simp only [ite_true, List.filter_cons]
      cases h : p.1.pre
      · simp only [Bool.false_eq_true, ite_false]; omega
      · simp only [ite_true, List.length_cons]; omega

/-- A step schedules at most one prefill row. -/
theorem one_prefill_row {c : Cfg} (hv : Valid c) {s : St} (hs : Reach c s) :
    ((rows c s).filter (fun p => p.1.pre)).length ≤ 1 := by
  have hg := reach_good hv hs
  have h := nPreRows_le (s.run.zip (grants c s))
  rw [map_fst_zip_eq (grants_length c s)] at h
  unfold rows
  rw [List.filter_append, List.length_append]
  cases ha : adm c s with
  | none => simp only [Option.toList, List.filter_nil, List.length_nil]; have := hg.one; omega
  | some x =>
    obtain ⟨w, n⟩ := x
    have := (adm_some ha).2.1
    have : (List.filter (fun p => p.1.pre) (some (w, n)).toList).length ≤ 1 := by
      simp [List.filter]; split <;> simp
    simp only [Option.toList] at this ⊢
    omega

/-- In a mixed step, the prefill row has at most `cmax` tokens and starts on a KV block. -/
theorem mixed_chunk {c : Cfg} (hv : Valid c) {s : St} (hs : Reach c s)
    (hm : Mixed (rows c s)) :
    ∀ p ∈ rows c s, p.1.pre = true → p.2 ≤ c.cmax ∧ p.1.done % c.bs = 0 := by
  have hg := reach_good hv hs
  obtain ⟨_, ⟨q, hq, hqd⟩⟩ := hm
  have hqd : q.1.pre = false := by simpa using hqd
  have hd : 0 < nDec s.run := by
    rcases mem_rows hq with hz | ha
    · exact nDec_pos_of_mem (mem_zip_fst hz) hqd
    · have := wf_pre (hg.wf _ (adm_some ha).1); rw [hqd] at this; cases this
  obtain ⟨cc, hcs⟩ := capStep hv hg hd
  intro p hp hpp
  rcases mem_rows hp with hz | ha
  · rw [hcs.grants] at hz
    obtain ⟨h2, h1⟩ := mem_zip_map hz
    refine ⟨?_, ?_⟩
    · rw [h2]; exact Nat.le_trans (cost_le_thr hcs.ok.pos _) hcs.ok.le
    · rcases hg.al _ h1 hpp with h | h
      · exact h
      · omega
  · obtain ⟨hw, _, _, hn, _⟩ := adm_some ha
    refine ⟨?_, (hg.wf _ hw).1⟩
    rw [hn, hcs.thr _ ha]
    exact Nat.le_trans (Nat.min_le_left _ _) (Nat.le_trans (cost_le_thr hcs.ok.pos _) hcs.ok.le)

/-- Every row's request fits `max_model_len` after its first query token. -/
theorem row_len {c : Cfg} (hv : Valid c) {s : St} (hs : Reach c s) :
    ∀ p ∈ rows c s, p.1.done + 1 ≤ c.maxLen := by
  have hg := reach_good hv hs
  intro p hp
  rcases mem_rows hp with hz | ha
  · have := hg.len _ (mem_zip_fst hz)
    have := Nat.le_max_left p.1.done p.1.pend
    omega
  · have hw := hg.wf _ (adm_some ha).1
    have := hw.2.1; have := hw.2.2.2; have := hw.2.2.1
    omega

/-- The decode rows of a step number at most the admission cap. -/
theorem decode_rows_le {c : Cfg} (hv : Valid c) {s : St} (hs : Reach c s) :
    ((rows c s).filter (fun p => !p.1.pre)).length ≤ c.maxRun := by
  have hg := reach_good hv hs
  have hsub : ((rows c s).filter (fun p => !p.1.pre)).length ≤
      (s.run.zip (grants c s)).length := by
    unfold rows
    rw [List.filter_append, List.length_append]
    have h1 : ((s.run.zip (grants c s)).filter nz |>.filter
        (fun p => !p.1.pre)).length ≤ (s.run.zip (grants c s)).length :=
      Nat.le_trans (List.length_filter_le _ _) (List.length_filter_le _ _)
    have h2 : ((adm c s).toList.filter (fun p => !p.1.pre)).length = 0 := by
      cases ha : adm c s with
      | none => rfl
      | some x =>
        have := wf_pre (hg.wf _ (adm_some ha).1)
        simp [List.filter, this]
    omega
  have : (s.run.zip (grants c s)).length = s.run.length := by
    simp [grants_length]
  have := hg.cap; omega

end MixedSched
