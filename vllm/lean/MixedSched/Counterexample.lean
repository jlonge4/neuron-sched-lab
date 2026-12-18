import MixedSched.Runner

/-! # The two unchecked preconditions are needed

1. `Valid.room` (`maxRun + lcm(128, block_size) ≤ max_num_batched_tokens`). With more
   running decodes than the budget leaves room for, `_mixed_chunk_cap` returns None,
   the step keeps the configured budget, and the prefill takes what the decodes leave:
   here 127 tokens, which does not end on a 16-token block. The next step is mixed
   and its chunk starts at token 127. On the real scheduler
   `_mixed_chunk_padded_count` raises at the first of these steps.

2. `RunnerOk.prior_cover`. A configured `prefix_prior_buckets` shorter than
   `max_model_len - 1` passes `NeuronConfig` validation, and the runner raises
   (`prefix_prior_bucket`) on the first chunk after a longer prefix.
-/

namespace MixedSched

/-- Valid except `room`: the budget 130 cannot hold 3 decodes and a 128 chunk. -/
def ceCfg : Cfg := { budget := 130, thr := 130, bs := 16, cmax := 128, maxRun := 4,
                     maxLen := 1000 }

def short (i : Nat) : Req := { id := i, done := 0, pend := 1, outLeft := 50 }
def long : Req := { id := 3, done := 0, pend := 300, outLeft := 5 }

/-- Three one-token prompts become decodes, then a 300-token prompt arrives. -/
def ceTrace : St :=
  let s := step ceCfg (arrive ⟨[], []⟩ (short 0))
  let s := step ceCfg (arrive s (short 1))
  let s := step ceCfg (arrive s (short 2))
  step ceCfg (arrive s long)

theorem ce_reach : Reach ceCfg ceTrace := by
  unfold ceTrace
  refine .step (.arrive (.step (.arrive (.step (.arrive (.step (.arrive .init ?_)) ?_))
    ?_)) ?_) <;> (unfold WfNew; decide)

theorem ce_not_room : ¬ (ceCfg.maxRun + align ceCfg ≤ ceCfg.budget) := by decide

/-- The step after the long prompt's first chunk is mixed and its chunk starts at 127. -/
theorem ce_unaligned :
    Mixed (rows ceCfg ceTrace) ∧
      ∃ p ∈ rows ceCfg ceTrace, p.1.pre = true ∧ p.1.done % ceCfg.bs ≠ 0 := by
  unfold Mixed; decide

/-- A configured prior list `[4096]` at `max_model_len = 9216`: a chunk after an
8192-token prefix finds no prior graph. -/
def ceRc : RCfg :=
  { chunkB := [4096], seqB := [32], decB := [32], ctxB := [9216], priorB := [4096] }

theorem ce_prior : pick ceRc 1024 8192 8 5000 = none := by decide

end MixedSched
