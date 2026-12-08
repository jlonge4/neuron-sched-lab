------------------------- MODULE SGLangNeuronSched -------------------------
(* Abstract model of SGLang's step policy (SGLang 43881a7,
   python/sglang/srt/managers/scheduler.py) with sglang-neuron's PrefillAdder
   hooks (sglang-neuron 4e24326), normal (non-overlap) loop.

   One pass of get_next_batch_to_run (L4166):
   * _should_defer_prefill (L1453): if remaining > 0 and the running batch has
     at least MinBs requests, count down and skip prefill; below MinBs, clear
     remaining and do not skip.
   * Otherwise _get_new_batch_prefill_raw (L4353) builds a prefill batch if
     it can. sglang-neuron's hooks (general_plugin._one_request_per_prefill,
     prefill_chunk_grid) make it one request: the chunked request's next
     chunk if there is one, else the head of the waiting queue (FCFS),
     admitted while the running batch has fewer than MaxRunning requests
     (get_num_allocatable_reqs, batch_is_full).
   * "Run prefill first if possible": a prefill batch runs; otherwise the
     running batch decodes; with nothing to run the pass is idle.
   * _arm_prefill_decode_interval: a prefill pass sets remaining to Interval.
   * The chunked request is kept out of the running batch until its last
     chunk; the last chunk samples the first token.

   The KV budget is modelled only as a possibility: with KvRefusal, a pass
   may build no prefill batch while decodes run (PrefillAdder's token budget
   refused the admission, or the chunk grid's continuation did not fit), and
   the running batch decodes instead. With Fcfs FALSE (lpm and the other
   priority policies), any waiting request may be admitted; the priority
   order itself is not modelled.

   Retraction (update_running_batch, KV full while decoding) is modelled as
   Retract: under KvRefusal a running decode goes back to the end of the
   waiting queue, keeps its output, and later prefills again (a new life,
   with its own chunk count). One code pass that retracts several requests
   is logged as one Retract per request.

   Not modelled: token counts (each request's chunk count is the input
   NChunks), LoRA, HiCache, PD, DP attention, speculative decoding, grammar,
   the overlap loop. A run that hits any of these does not fit the model,
   and trace validation reports it.                                        *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Req,         \* request ids
          NChunks,     \* [Req -> Seq(Nat)]: prefill chunks of each request, per life
          OutLen,      \* [Req -> Nat]: output tokens of each request (>= 1)
          MaxRunning,  \* --max-running-requests
          Interval,    \* --prefill-decode-interval (0 = off, the default)
          MinBs,       \* --prefill-decode-interval-min-bs (default 0)
          Fcfs,        \* TRUE for --schedule-policy fcfs (default)
          KvRefusal,   \* TRUE: the KV budget may refuse a prefill while decodes run
          StallBound   \* allowed consecutive prefill steps while decodes wait

VARIABLES phase,       \* "absent" | "waiting" | "prefill" | "decode" | "done"
          chunks,      \* prefill chunks done per request
          out,         \* output tokens produced per request
          life,        \* prefill lives per request: 1, plus 1 per retraction
          queue,       \* waiting_queue, in order
          remaining,   \* _prefill_decode_interval_remaining
          consec       \* ghost: consecutive prefill steps while decodes existed

vars == <<phase, chunks, out, life, queue, remaining, consec>>

Decodes == {r \in Req : phase[r] = "decode"}
Chunked == {r \in Req : phase[r] = "prefill"}
Running == Decodes       \* the running batch; the chunked request is kept out

Defers     == remaining > 0 /\ Cardinality(Running) >= MinBs
CanPrefill == \/ Chunked # {}
              \/ Chunked = {} /\ queue # <<>> /\ Cardinality(Running) < MaxRunning

InQueue(r) == \E k \in 1..Len(queue) : queue[k] = r
\* the request a new prefill takes: the head under fcfs, else any waiting one
Admissible(r) == /\ Chunked = {} /\ Cardinality(Running) < MaxRunning
                 /\ IF Fcfs THEN queue # <<>> /\ Head(queue) = r ELSE InQueue(r)

Init == /\ phase     = [r \in Req |-> "absent"]
        /\ chunks    = [r \in Req |-> 0]
        /\ out       = [r \in Req |-> 0]
        /\ life      = [r \in Req |-> 1]
        /\ queue     = <<>>
        /\ remaining = 0
        /\ consec    = 0

Arrive(r) ==
    /\ phase[r] = "absent"
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ queue' = Append(queue, r)
    /\ UNCHANGED <<chunks, out, life, remaining, consec>>

\* One prefill forward: the chunked request's next chunk, or an admissible waiting request.
PrefillStep(r) ==
    /\ ~Defers
    /\ phase[r] = "prefill" \/ Admissible(r)
    /\ LET last == chunks[r] + 1 = NChunks[r][life[r]] IN
       /\ chunks' = [chunks EXCEPT ![r] = @ + 1]
       /\ out'    = IF last THEN [out EXCEPT ![r] = @ + 1] ELSE out
       /\ phase'  = [phase EXCEPT ![r] = IF ~last THEN "prefill"
                                         ELSE IF out[r] + 1 >= OutLen[r] THEN "done" ELSE "decode"]
    /\ UNCHANGED life
    /\ queue'     = SelectSeq(queue, LAMBDA x : x # r)
    /\ remaining' = Interval
    /\ consec'    = IF Decodes # {} THEN consec + 1 ELSE 0

\* One decode token for every running decode.
DecodeTokens ==
    /\ out'    = [q \in Req |-> IF phase[q] = "decode" THEN out[q] + 1 ELSE out[q]]
    /\ phase'  = [q \in Req |-> IF phase[q] = "decode" /\ out[q] + 1 >= OutLen[q]
                                THEN "done" ELSE phase[q]]
    /\ consec' = 0
    /\ UNCHANGED <<chunks, life, queue>>

\* No deferral and no prefill batch: the running batch decodes.
DecodeStep ==
    /\ ~Defers /\ ~CanPrefill /\ Decodes # {}
    /\ remaining' = 0      \* cleared below MinBs, or already 0
    /\ DecodeTokens

\* KV full while decoding: r is retracted to the end of the waiting queue and
\* will prefill again.
Retract(r) ==
    /\ KvRefusal /\ phase[r] = "decode" /\ life[r] < Len(NChunks[r])
    /\ phase'  = [phase EXCEPT ![r] = "waiting"]
    /\ queue'  = Append(queue, r)
    /\ chunks' = [chunks EXCEPT ![r] = 0]
    /\ life'   = [life EXCEPT ![r] = @ + 1]
    /\ UNCHANGED <<out, remaining, consec>>

\* The KV budget refused the prefill batch this pass could have built: decode.
KvRefusedDecode ==
    /\ KvRefusal /\ ~Defers /\ CanPrefill /\ Decodes # {}
    /\ remaining' = 0
    /\ DecodeTokens

\* Deferred pass: count down, then decode if anything decodes, else idle.
DeferredPass ==
    /\ Defers
    /\ remaining' = remaining - 1
    /\ IF Decodes # {} THEN DecodeTokens
                       ELSE UNCHANGED <<phase, chunks, out, life, queue, consec>>

\* Below MinBs with nothing to run: _should_defer_prefill clears remaining and
\* the pass is idle.
IdleClear ==
    /\ remaining > 0 /\ ~Defers /\ ~CanPrefill /\ Decodes = {}
    /\ remaining' = 0
    /\ UNCHANGED <<phase, chunks, out, life, queue, consec>>

Terminated == /\ \A r \in Req : phase[r] = "done"
              /\ UNCHANGED vars

Next == \/ \E r \in Req : Arrive(r) \/ PrefillStep(r) \/ Retract(r)
        \/ DecodeStep
        \/ KvRefusedDecode
        \/ DeferredPass
        \/ IdleClear
        \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

---------------------------------------------------------------------------
TypeOK == /\ phase     \in [Req -> {"absent", "waiting", "prefill", "decode", "done"}]
          /\ chunks    \in [Req -> Nat]
          /\ out       \in [Req -> Nat]
          /\ life      \in [Req -> Nat]
          /\ queue     \in Seq(Req)
          /\ remaining \in 0..Interval
          /\ consec    \in Nat
          /\ \A r \in Req : /\ life[r] \in 1..Len(NChunks[r])
                            /\ chunks[r] <= NChunks[r][life[r]]
                            /\ out[r] <= OutLen[r]

\* The queue holds exactly the waiting requests, each once.
QueueOK == /\ {queue[k] : k \in 1..Len(queue)} = {r \in Req : phase[r] = "waiting"}
           /\ Len(queue) = Cardinality({r \in Req : phase[r] = "waiting"})

\* Safety: one chunked request at a time, running cap respected.
OneChunked == Cardinality(Chunked) <= 1
WithinCap  == Cardinality(Running) <= MaxRunning

\* Latency: running decodes never wait behind more than StallBound prefills.
BoundedDecodeStall == consec <= StallBound

\* Liveness: every request finishes.
AllDone == <>(\A r \in Req : phase[r] = "done")
=============================================================================
