---------------------------- MODULE NeuronSched ----------------------------
(* Abstract model of the step policy of vllm-neuron's NeuronScheduler
   (vllm-neuron 77f7d03, vllm_neuron/vllm/core/scheduler.py), sync scheduler.

   Each schedule() call returns either one prefill chunk of one request or
   one decode token for every running decode, never both.

   * Arrive: add_request() appends to waiting (FCFS).
   * Admission, can_schedule() (L1541): the queue head only (step 2 stops at
     the first refusal); not at_capacity (running < max_num_active_reqs,
     default max_num_seqs); no prefill in running (has_prefill_in_running);
     running < _max_kv_concurrent (KV tokens / max_model_len).
     max_prefills_per_batch = 1: one admission per call.
   * Prefill priority, schedule() step 3 (L2120-2160): with a prefill in
     running, the decodes are hidden; else if a request can be admitted, all
     running requests are hidden and the base schedules the new prefill;
     else a decode step.
   * The first output token is sampled with the last prefill chunk.

   KV block allocation is modelled only as a possibility. With KvRefusal:
   * a prefill may be refused while decodes run (the base scheduler could not
     allocate its blocks, or _prefill_waits_for_kv_blocks holds admission
     back), and the decodes run instead;
   * a running request may be preempted (the base scheduler frees its blocks
     to make room): it goes to the front of the waiting queue, keeps its
     output, and later prefills again (a new life, with its own chunk count).

   Not modelled: token budgets (each request's chunk count is the input
   NChunks), LoRA, structured output, KV connectors, jump-forward, async
   scheduling. A run that hits any of these does not fit the model, and
   trace validation reports it.                                            *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Req,         \* request ids
          NChunks,     \* [Req -> Seq(Nat)]: prefill chunks of each request, per life
          OutLen,      \* [Req -> Nat]: output tokens of each request (>= 1)
          MaxSeqs,     \* max_num_seqs (max_num_active_reqs)
          KvCap,       \* _max_kv_concurrent
          KvRefusal,   \* TRUE: KV allocation may refuse a prefill or preempt
          StallBound   \* allowed consecutive prefill steps while decodes wait

VARIABLES phase,       \* "absent" | "waiting" | "prefill" | "decode" | "done"
          chunks,      \* prefill chunks done per request
          out,         \* output tokens produced per request
          life,        \* prefill lives per request: 1, plus 1 per preemption
          queue,       \* the waiting queue, in order
          consec       \* ghost: consecutive prefill steps while decodes existed

vars == <<phase, chunks, out, life, queue, consec>>

Running          == {r \in Req : phase[r] \in {"prefill", "decode"}}
Decodes          == {r \in Req : phase[r] = "decode"}
PrefillInRunning == \E r \in Req : phase[r] = "prefill"
CanAdmit         == /\ Cardinality(Running) < MaxSeqs
                    /\ Cardinality(Running) < KvCap
                    /\ ~PrefillInRunning
PrefillPossible  == PrefillInRunning \/ (queue # <<>> /\ CanAdmit)

Init == /\ phase  = [r \in Req |-> "absent"]
        /\ chunks = [r \in Req |-> 0]
        /\ out    = [r \in Req |-> 0]
        /\ life   = [r \in Req |-> 1]
        /\ queue  = <<>>
        /\ consec = 0

Arrive(r) ==
    /\ phase[r] = "absent"
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ queue' = Append(queue, r)
    /\ UNCHANGED <<chunks, out, life, consec>>

\* One prefill chunk of r: the prefill in running continues, or the queue head
\* is admitted. The last chunk samples the first token.
PrefillStep(r) ==
    /\ \/ phase[r] = "prefill"
       \/ queue # <<>> /\ Head(queue) = r /\ CanAdmit
    /\ LET last == chunks[r] + 1 = NChunks[r][life[r]] IN
       /\ chunks' = [chunks EXCEPT ![r] = @ + 1]
       /\ out'    = IF last THEN [out EXCEPT ![r] = @ + 1] ELSE out
       /\ phase'  = [phase EXCEPT ![r] = IF ~last THEN "prefill"
                                         ELSE IF out[r] + 1 >= OutLen[r] THEN "done" ELSE "decode"]
    /\ queue'  = IF phase[r] = "waiting" THEN Tail(queue) ELSE queue
    /\ UNCHANGED life
    /\ consec' = IF Decodes # {} THEN consec + 1 ELSE 0

\* One decode token for every running decode.
DecodeTokens ==
    /\ out'    = [q \in Req |-> IF phase[q] = "decode" THEN out[q] + 1 ELSE out[q]]
    /\ phase'  = [q \in Req |-> IF phase[q] = "decode" /\ out[q] + 1 >= OutLen[q]
                                THEN "done" ELSE phase[q]]
    /\ consec' = 0
    /\ UNCHANGED <<chunks, life, queue>>

\* No prefill can run: decode.
DecodeStep ==
    /\ Decodes # {}
    /\ ~PrefillPossible
    /\ DecodeTokens

\* KV allocation refused the prefill a new admission would start: decode.
KvRefusedDecode ==
    /\ KvRefusal /\ Decodes # {}
    /\ ~PrefillInRunning /\ queue # <<>> /\ CanAdmit
    /\ DecodeTokens

\* KV allocation preempted r: front of the waiting queue, prefills again.
Preempt(r) ==
    /\ KvRefusal /\ phase[r] \in {"prefill", "decode"} /\ life[r] < Len(NChunks[r])
    /\ phase'  = [phase EXCEPT ![r] = "waiting"]
    /\ queue'  = <<r>> \o queue
    /\ chunks' = [chunks EXCEPT ![r] = 0]
    /\ life'   = [life EXCEPT ![r] = @ + 1]
    /\ UNCHANGED <<out, consec>>

Terminated == /\ \A r \in Req : phase[r] = "done"
              /\ UNCHANGED vars

Next == \/ \E r \in Req : Arrive(r) \/ PrefillStep(r) \/ Preempt(r)
        \/ DecodeStep
        \/ KvRefusedDecode
        \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

---------------------------------------------------------------------------
TypeOK == /\ phase  \in [Req -> {"absent", "waiting", "prefill", "decode", "done"}]
          /\ chunks \in [Req -> Nat]
          /\ out    \in [Req -> Nat]
          /\ life   \in [Req -> Nat]
          /\ queue  \in Seq(Req)
          /\ consec \in Nat
          /\ \A r \in Req : /\ life[r] \in 1..Len(NChunks[r])
                            /\ chunks[r] <= NChunks[r][life[r]]
                            /\ out[r] <= OutLen[r]

\* The queue holds exactly the waiting requests, each once.
QueueOK == /\ {queue[k] : k \in 1..Len(queue)} = {r \in Req : phase[r] = "waiting"}
           /\ Len(queue) = Cardinality({r \in Req : phase[r] = "waiting"})

\* Safety: at most one prefill in flight, caps respected.
OnePrefill == Cardinality({r \in Req : phase[r] = "prefill"}) <= 1
WithinCaps == Cardinality(Running) <= MaxSeqs /\ Cardinality(Running) <= KvCap

\* Latency: running decodes never wait more than StallBound prefill steps.
BoundedDecodeStall == consec <= StallBound

\* Liveness: every request finishes.
AllDone == <>(\A r \in Req : phase[r] = "done")
=============================================================================
