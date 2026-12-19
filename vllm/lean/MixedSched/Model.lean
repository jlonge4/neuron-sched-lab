/-!
# The mixed-batching scheduler of vllm-neuron `mixed-fused-attn`, as a function

Source: `vllm_neuron/vllm/core/scheduler.py` at `498e5f1` (`NeuronScheduler.schedule`,
`_mixed_chunk_cap`, `can_schedule`) and the vLLM 0.32 base `Scheduler.schedule` it delegates to.

Scope: the configuration of the README bench (mixed batching, segmented variants on,
`mixed_pack_prompts = 1`, no speculative decoding, structured output, LoRA, KV connector
or preemption; synchronous scheduling). KV allocation is assumed to succeed: the KV
admission cap (`_max_kv_concurrent`) is folded into `maxRun`.

One step:
1. `D` = running decodes. With `D > 0` the chunk cap is
   `cc = min(cmax, (budget - D) / a * a)`, `a = lcm(128, block_size)`; the step's
   budget is `cc + D` and its per-request threshold `cc` (`_mixed_chunk_cap`, the
   narrowing block in `schedule`). Otherwise the configured budget and threshold.
2. The base walks the running list in order; each request gets
   `min(cost, budget left)` where `cost` is its need capped at the threshold. vLLM 0.32
   applies the threshold only when the call sees more than one request.
3. If no running request is a prefill and the running list is below the admission
   cap, the head of the waiting queue is admitted with what budget is left
   (`can_schedule`: one prefill at a time).
-/

namespace MixedSched

structure Cfg where
  budget : Nat   -- max_num_batched_tokens
  thr    : Nat   -- long_prefill_token_threshold
  bs     : Nat   -- KV block size
  cmax   : Nat   -- largest mixed chunk bucket
  maxRun : Nat   -- admission cap: min(max_num_active_reqs, KV concurrency cap)
  maxLen : Nat   -- max_model_len
deriving Repr

structure Req where
  id      : Nat
  done    : Nat  -- num_computed_tokens
  pend    : Nat  -- prefill end (prompt length)
  outLeft : Nat  -- tokens still to sample
deriving Repr, DecidableEq

structure St where
  run  : List Req
  wait : List Req
deriving Repr

/-- A request is a prefill while its computed count is below its prefill end. -/
def Req.pre (r : Req) : Bool := decide (r.done < r.pend)

def Req.need (r : Req) : Nat := if r.pre then r.pend - r.done else 1

def align (c : Cfg) : Nat := Nat.lcm 128 c.bs

def nDec (run : List Req) : Nat := (run.filter (fun r => !r.pre)).length

/-- `_mixed_chunk_cap`. Python's `room // a * a` with a negative room is negative,
and then the cap is None; Nat subtraction gives 0, and then the cap is 0 and None. -/
def chunkCap (c : Cfg) (run : List Req) : Option Nat :=
  if nDec run = 0 then none
  else
    let cc := min c.cmax ((c.budget - nDec run) / align c * align c)
    if cc = 0 then none else some cc

/-- The budget and threshold of the base call (the narrowing in `schedule`). -/
def limits (c : Cfg) (run : List Req) : Nat × Nat :=
  match chunkCap c run with
  | none => (c.budget, c.thr)
  | some cc => (cc + nDec run, cc)

/-- Base: `if 0 < threshold < num_new_tokens: num_new_tokens = threshold`. -/
def cost (thr : Nat) (r : Req) : Nat :=
  if 0 < thr ∧ thr < r.need then thr else r.need

/-- Base running pass: one grant per running request, in list order. -/
def runPass (thr : Nat) : Nat → List Req → List Nat
  | _, [] => []
  | b, r :: rs => min (cost thr r) b :: runPass thr (b - min (cost thr r) b) rs

def sumL : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumL xs

/-- Admission of the head waiter (`can_schedule` plus the base waiting loop). -/
def admit (c : Cfg) (thr b : Nat) (run wait : List Req) : Option (Req × Nat) :=
  match wait with
  | [] => none
  | w :: _ =>
    if run.any Req.pre ∨ c.maxRun ≤ run.length ∨ b = 0 then none
    else if min (cost thr w) b = 0 then none
    else some (w, min (cost thr w) b)

/-- Apply one grant; a step that reaches the prefill end samples a token. -/
def upd (r : Req) (n : Nat) : Req :=
  if n = 0 then r
  else if r.pend ≤ r.done + n then { r with done := r.done + n, outLeft := r.outLeft - 1 }
  else { r with done := r.done + n }

def alive (r : Req) : Bool := decide (0 < r.outLeft)

def advance (L : List (Req × Nat)) : List Req :=
  (L.map (fun p => upd p.1 p.2)).filter alive

/-- `can_schedule` shows the head waiter to the base call: no prefill running and the
running list below the admission cap. -/
def visible (c : Cfg) (s : St) : Bool :=
  !s.wait.isEmpty && !s.run.any Req.pre && decide (s.run.length < c.maxRun)

/-- The base applies the threshold only when it sees more than one request
(running plus visible waiting); a lone request may use the whole budget. -/
def thrOf (c : Cfg) (s : St) : Nat :=
  if 1 < s.run.length + (if visible c s then 1 else 0) then (limits c s.run).2 else 0

/-- The grants of the base call to the running list. -/
def grants (c : Cfg) (s : St) : List Nat :=
  runPass (thrOf c s) (limits c s.run).1 s.run

/-- The budget left after the running list. -/
def left (c : Cfg) (s : St) : Nat := (limits c s.run).1 - sumL (grants c s)

/-- The admitted waiter of the step, if any. -/
def adm (c : Cfg) (s : St) : Option (Req × Nat) :=
  admit c (thrOf c s) (left c s) s.run s.wait

/-- A request with a nonzero grant is scheduled. -/
def nz (p : Req × Nat) : Bool := p.2 != 0

/-- The rows of a step: each scheduled request before the step, with its tokens. -/
def rows (c : Cfg) (s : St) : List (Req × Nat) :=
  ((s.run.zip (grants c s)).filter nz) ++ (adm c s).toList

def step (c : Cfg) (s : St) : St :=
  match adm c s with
  | none => { run := advance (s.run.zip (grants c s)), wait := s.wait }
  | some x => { run := advance (s.run.zip (grants c s)) ++ advance [x],
                wait := s.wait.tail }

def arrive (s : St) (w : Req) : St := { s with wait := s.wait ++ [w] }

/-- A well-formed new request: its cached prefix ends on a KV block (0 without
prefix caching), it has prompt left to compute, and it fits `max_model_len`. -/
def WfNew (c : Cfg) (w : Req) : Prop :=
  w.done % c.bs = 0 ∧ w.done < w.pend ∧ 0 < w.outLeft ∧ w.pend + w.outLeft ≤ c.maxLen

inductive Reach (c : Cfg) : St → Prop
  | init : Reach c ⟨[], []⟩
  | step {s} : Reach c s → Reach c (step c s)
  | arrive {s w} : Reach c s → WfNew c w → Reach c (arrive s w)

/-- A mixed step: it schedules a prefill row and a decode row. -/
def Mixed (rs : List (Req × Nat)) : Prop :=
  (∃ p ∈ rs, p.1.pre) ∧ (∃ p ∈ rs, !p.1.pre)

end MixedSched
