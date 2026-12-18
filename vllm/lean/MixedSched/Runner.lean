import MixedSched.Sched

/-! # Runner bucket totality

Source: `neuron_model_runner_v2.py` `_prepare_mixed_model_input`,
`_mixed_chunk_kv_segment_size`, `_select_decode_ctx_bucket`, `prefix_prior_bucket`,
`_static_prefix_prior_buckets`; `neuron_worker.py` `_mixed_compile_targets`,
`_decode_compile_targets`.

A mixed step runs the graph (C, B, S, V):
* C: the smallest mixed chunk bucket that holds the chunk tokens (the scheduler pads to it);
* B: the smallest mixed decode bucket that holds the decode rows (`_select_bucket` raises
  past the largest);
* S: the smallest of `decode_context_length_buckets ++ [max_model_len]` that holds the
  longest decode row plus its query token (`get_bucket_for_count` clamps silently);
* V: 0 for a chunk with no cached prefix, else the smallest prior bucket that holds the
  prefix (`prefix_prior_bucket` raises past the largest).

The worker compiles every C in the chunk buckets, every (B, S) of
`_decode_compile_targets` with B a mixed decode bucket, and every V in `0 :: priors`.
`total` shows the runner's choice exists and is compiled for every mixed step of a
reachable state.
-/

set_option linter.unusedSimpArgs false

namespace MixedSched

/-- `get_bucket_for_count`: the smallest bucket that holds `n`, else the largest. -/
def bucketFor (n : Nat) (l : List Nat) : Option Nat :=
  match l.find? (fun b => decide (n ≤ b)) with
  | some b => some b
  | none => l.getLast?

/-- `_select_bucket` and `prefix_prior_bucket`: the smallest bucket that holds `n`, or
an error (None). -/
def bucketStrict (n : Nat) (l : List Nat) : Option Nat := l.find? (fun b => decide (n ≤ b))

structure RCfg where
  chunkB : List Nat  -- mixed_chunk_buckets
  seqB   : List Nat  -- num_seqs_buckets
  decB   : List Nat  -- mixed_decode_buckets (a sublist of seqB)
  ctxB   : List Nat  -- decode_context_length_buckets ++ [max_model_len]
  priorB : List Nat  -- prefix_prior_buckets()

/-- `_mixed_compile_targets`. -/
def Compiled (rc : RCfg) (g : Nat × Nat × Nat × Nat) : Prop :=
  g.1 ∈ rc.chunkB ∧ g.2.1 ∈ rc.seqB ∧ g.2.1 ∈ rc.decB ∧ g.2.2.1 ∈ rc.ctxB ∧
    (g.2.2.2 = 0 ∨ g.2.2.2 ∈ rc.priorB)

/-- The runner's graph for a chunk of `n` tokens after `p` cached ones, next to `k`
decode rows whose longest has `m` computed tokens. -/
def pick (rc : RCfg) (n p k m : Nat) : Option (Nat × Nat × Nat × Nat) := do
  let C ← bucketFor n rc.chunkB
  let B ← bucketStrict k rc.decB
  let S ← bucketFor (m + 1) rc.ctxB
  let V ← if p = 0 then some 0 else bucketStrict p rc.priorB
  pure (C, B, S, V)

/-- How the runner's buckets relate to the scheduler's configuration. The first three
hold by construction (the same resolver builds the chunk buckets on both sides,
`mixed_decode_buckets` filters `num_seqs_buckets`, the worker appends
`max_model_len`). `dec_cover` and `prior_cover` are not checked at startup. -/
structure RunnerOk (c : Cfg) (rc : RCfg) : Prop where
  cmax_mem    : c.cmax ∈ rc.chunkB
  dec_sub     : ∀ b ∈ rc.decB, b ∈ rc.seqB
  len_mem     : c.maxLen ∈ rc.ctxB
  dec_cover   : ∃ b ∈ rc.decB, c.maxRun ≤ b
  prior_cover : ∃ b ∈ rc.priorB, c.maxLen - 1 ≤ b

theorem find_some {n : Nat} {l : List Nat} (h : ∃ b ∈ l, n ≤ b) :
    ∃ b, l.find? (fun b => decide (n ≤ b)) = some b ∧ b ∈ l ∧ n ≤ b := by
  cases hf : l.find? (fun b => decide (n ≤ b)) with
  | none =>
    obtain ⟨b, hb, hnb⟩ := h
    have := List.find?_eq_none.1 hf b hb
    simp at this; omega
  | some b =>
    exact ⟨b, rfl, List.mem_of_find?_eq_some hf, by simpa using List.find?_some hf⟩

theorem bucketFor_some {n : Nat} {l : List Nat} (h : ∃ b ∈ l, n ≤ b) :
    ∃ b, bucketFor n l = some b ∧ b ∈ l ∧ n ≤ b := by
  obtain ⟨b, hf, hb, hnb⟩ := find_some h
  exact ⟨b, by simp [bucketFor, hf], hb, hnb⟩

theorem bucketStrict_some {n : Nat} {l : List Nat} (h : ∃ b ∈ l, n ≤ b) :
    ∃ b, bucketStrict n l = some b ∧ b ∈ l ∧ n ≤ b := find_some h

/-- For a chunk of at most `cmax` tokens, `k ≤ maxRun` decode rows, a longest decode
row with `m + 1 ≤ maxLen`, and a prefix with `p + 1 ≤ maxLen`, the runner finds a
compiled graph. -/
theorem pick_compiled {c : Cfg} {rc : RCfg} (h : RunnerOk c rc) {n p k m : Nat}
    (hn : n ≤ c.cmax) (hk : k ≤ c.maxRun) (hm : m + 1 ≤ c.maxLen) (hp : p + 1 ≤ c.maxLen) :
    ∃ g, pick rc n p k m = some g ∧ Compiled rc g := by
  obtain ⟨C, hC, hCm, _⟩ := bucketFor_some ⟨_, h.cmax_mem, hn⟩
  obtain ⟨B, hB, hBm, _⟩ :=
    bucketStrict_some (let ⟨b, hb, hkb⟩ := h.dec_cover; ⟨b, hb, Nat.le_trans hk hkb⟩)
  obtain ⟨S, hS, hSm, _⟩ := bucketFor_some ⟨_, h.len_mem, hm⟩
  by_cases hp0 : p = 0
  · refine ⟨(C, B, S, 0), ?_, hCm, h.dec_sub _ hBm, hBm, hSm, Or.inl rfl⟩
    simp [pick, hC, hB, hS, hp0]
  · obtain ⟨V, hV, hVm, _⟩ :=
      bucketStrict_some (n := p) (let ⟨b, hb, hpb⟩ := h.prior_cover; ⟨b, hb, by omega⟩)
    refine ⟨(C, B, S, V), ?_, hCm, h.dec_sub _ hBm, hBm, hSm, Or.inr hVm⟩
    simp [pick, hC, hB, hS, hp0, hV]

/-- The longest decode row of a step (computed tokens). -/
def maxDecDone (rs : List (Req × Nat)) : Nat :=
  ((rs.filter (fun p => !p.1.pre)).map (fun p => p.1.done)).foldr max 0

theorem maxDecDone_le {rs : List (Req × Nat)} {L : Nat}
    (h : ∀ p ∈ rs, p.1.done + 1 ≤ L) (hL : 0 < L) : maxDecDone rs + 1 ≤ L := by
  unfold maxDecDone
  induction rs with
  | nil => simp; omega
  | cons q rs ih =>
    have ih := ih (fun p hp => h p (List.mem_cons_of_mem _ hp))
    have hq := h q (by simp)
    cases hpre : q.1.pre <;> simp [List.filter_cons, hpre] at ih ⊢ <;> omega

/-- **Totality.** Every mixed step of a reachable state runs a compiled graph: the
runner's (C, B, S, V) exists and is in the worker's compile set. -/
theorem total {c : Cfg} {rc : RCfg} (hv : Valid c) (hr : RunnerOk c rc) {s : St}
    (hs : Reach c s) (hm : Mixed (rows c s)) :
    ∀ q ∈ rows c s, q.1.pre = true →
      ∃ g, pick rc q.2 q.1.done ((rows c s).filter (fun p => !p.1.pre)).length
        (maxDecDone (rows c s)) = some g ∧ Compiled rc g := by
  intro q hq hpre
  have hlen := row_len hv hs
  obtain ⟨hn, _⟩ := mixed_chunk hv hs hm q hq hpre
  have hL : 0 < c.maxLen := by have := hlen q hq; omega
  exact pick_compiled hr hn (decode_rows_le hv hs) (maxDecDone_le hlen hL) (hlen q hq)

/-! ## The default prior buckets cover every prefix -/

/-- `_static_prefix_prior_buckets` without a configured list: `chunk`, `2 chunk`, ...
below `top`, then `top = ceil(max(maxLen - 1, 1) / chunk) * chunk`. -/
def defaultPriors (chunk maxLen : Nat) : List Nat :=
  let maxPrior := max (maxLen - 1) 1
  let top := (maxPrior + chunk - 1) / chunk * chunk
  let rec go : Nat → Nat → List Nat
    | 0, _ => []
    | fuel + 1, b => if b < top then b :: go fuel (2 * b) else []
  go top chunk ++ [top]

theorem defaultPriors_cover (chunk maxLen : Nat) (hc : 0 < chunk) :
    ∃ b ∈ defaultPriors chunk maxLen, maxLen - 1 ≤ b := by
  refine ⟨(max (maxLen - 1) 1 + chunk - 1) / chunk * chunk, by simp [defaultPriors], ?_⟩
  -- ceil(x / chunk) * chunk ≥ x
  have h := Nat.lt_div_mul_add (a := max (maxLen - 1) 1 + chunk - 1) hc
  have := Nat.le_max_left (maxLen - 1) 1
  omega

end MixedSched
