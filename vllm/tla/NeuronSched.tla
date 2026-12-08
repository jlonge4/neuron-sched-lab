---------------------------- MODULE NeuronSched ----------------------------
(* Abstract model of the vllm-neuron NeuronScheduler step policy.

   Each scheduler step is either one prefill chunk of one request, or one
   decode token for every running decode. Never both (Neuron requirement).

   Admission (can_schedule): running < MaxSeqs, running < KvCap
   (KvCap = KV tokens / max_model_len), and no prefill already in running.
   Prefill priority: whenever a prefill chunk can run, the step is a prefill
   step and every running decode is hidden.                                *)
EXTENDS Naturals, FiniteSets

CONSTANTS Req,         \* requests, all arrive at once (a burst)
          MaxSeqs,     \* max_num_seqs
          KvCap,       \* KV blocks / blocks per max_model_len request
          Chunks,      \* prefill chunks per prompt (prompt / max_num_batched_tokens)
          OutLen,      \* output tokens per request (>= 2)
          StallBound   \* allowed consecutive prefill steps while decodes wait

VARIABLES phase,       \* "waiting" | "prefill" | "decode" | "done"
          chunks,      \* prefill chunks done per request
          out,         \* output tokens produced per request
          consec       \* consecutive prefill steps while decodes existed

vars == <<phase, chunks, out, consec>>

Running          == {r \in Req : phase[r] \in {"prefill", "decode"}}
Decodes          == {r \in Req : phase[r] = "decode"}
PrefillInRunning == \E r \in Req : phase[r] = "prefill"
CanAdmit         == /\ Cardinality(Running) < MaxSeqs
                    /\ Cardinality(Running) < KvCap
                    /\ ~PrefillInRunning
PrefillPossible  == \/ PrefillInRunning
                    \/ (\E r \in Req : phase[r] = "waiting") /\ CanAdmit

Init == /\ phase  = [r \in Req |-> "waiting"]
        /\ chunks = [r \in Req |-> 0]
        /\ out    = [r \in Req |-> 0]
        /\ consec = 0

\* One prefill chunk of r: either the prefill already in running continues,
\* or a waiting request is admitted. The first token is sampled at the end.
PrefillStep(r) ==
    /\ \/ phase[r] = "prefill"
       \/ phase[r] = "waiting" /\ CanAdmit
    /\ chunks' = [chunks EXCEPT ![r] = @ + 1]
    /\ phase'  = [phase EXCEPT ![r] = IF chunks[r] + 1 = Chunks THEN "decode" ELSE "prefill"]
    /\ out'    = IF chunks[r] + 1 = Chunks THEN [out EXCEPT ![r] = 1] ELSE out
    /\ consec' = IF Decodes # {} THEN consec + 1 ELSE 0

\* One decode token for every running decode. Allowed only when no prefill
\* can run (strict prefill priority).
DecodeStep ==
    /\ Decodes # {}
    /\ ~PrefillPossible
    /\ out'    = [q \in Req |-> IF phase[q] = "decode" THEN out[q] + 1 ELSE out[q]]
    /\ phase'  = [q \in Req |-> IF phase[q] = "decode" /\ out[q] + 1 >= OutLen
                                THEN "done" ELSE phase[q]]
    /\ consec' = 0
    /\ UNCHANGED chunks

Terminated == /\ \A r \in Req : phase[r] = "done"
              /\ UNCHANGED vars

Next == (\E r \in Req : PrefillStep(r)) \/ DecodeStep \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

---------------------------------------------------------------------------
TypeOK == /\ phase  \in [Req -> {"waiting", "prefill", "decode", "done"}]
          /\ chunks \in [Req -> 0..Chunks]
          /\ out    \in [Req -> 0..OutLen]
          /\ consec \in Nat

\* Safety: at most one prefill in flight, caps respected.
OnePrefill == Cardinality({r \in Req : phase[r] = "prefill"}) <= 1
WithinCaps == Cardinality(Running) <= MaxSeqs /\ Cardinality(Running) <= KvCap

\* Latency: running decodes never wait more than StallBound prefill steps.
BoundedDecodeStall == consec <= StallBound

\* Liveness: every request finishes.
AllDone == <>(\A r \in Req : phase[r] = "done")
=============================================================================
