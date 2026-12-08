------------------------- MODULE SGLangNeuronSched -------------------------
(* Abstract model of SGLang's step policy (Scheduler.get_next_batch_to_run,
   SGLang 43881a7) with sglang-neuron's PrefillAdder hooks.

   * A step runs a prefill batch if one can be built, else the decode batch
     ("Run prefill first if possible").
   * sglang-neuron: a prefill forward runs one request, and a pass that
     carries a chunked request admits nothing else (general_plugin
     _one_request_per_prefill, prefill_chunk_grid).
   * Admission: running requests < MaxRunning (--max-running-requests).
     KV is not modelled.
   * --prefill-decode-interval N (upstream SGLang, Scheduler
     _should_defer_prefill / _arm_prefill_decode_interval): every prefill
     arms a countdown of N; while it is above 0 each pass skips prefill and
     counts down, running the decode batch if there is one, else nothing
     (an idle pass). Below MinBs running requests
     (--prefill-decode-interval-min-bs) the countdown is cleared instead.
     Interval = 0 is the default: the option is off.

   This is written by hand from the Python; TLC checks the model, not the
   code.                                                                    *)
EXTENDS Naturals, FiniteSets

CONSTANTS Req,         \* requests, all arrive at once (a burst)
          MaxRunning,  \* --max-running-requests
          Chunks,      \* prefill chunks per prompt
          OutLen,      \* output tokens per request (>= 2)
          Interval,    \* --prefill-decode-interval (0 = off, the default)
          MinBs,       \* --prefill-decode-interval-min-bs (default 0)
          StallBound   \* allowed consecutive prefill steps while decodes wait

VARIABLES phase,       \* "waiting" | "prefill" | "decode" | "done"
          chunks,      \* prefill chunks done per request
          out,         \* output tokens produced per request
          remaining,   \* _prefill_decode_interval_remaining
          consec       \* consecutive prefill steps while decodes existed

vars == <<phase, chunks, out, remaining, consec>>

Decodes   == {r \in Req : phase[r] = "decode"}
Chunked   == {r \in Req : phase[r] = "prefill"}
Waiting   == {r \in Req : phase[r] = "waiting"}
\* running_batch holds the decoding requests; the chunked request is kept out
Running   == Decodes

\* _should_defer_prefill: clears the countdown below MinBs, else defers
Defers    == remaining > 0 /\ Cardinality(Running) >= MinBs
\* a prefill batch can be built: the chunked request continues, or (with no
\* chunked request) the queue head is admitted under the running cap
CanPrefill == \/ Chunked # {}
              \/ Chunked = {} /\ Waiting # {} /\ Cardinality(Running) < MaxRunning

Init == /\ phase     = [r \in Req |-> "waiting"]
        /\ chunks    = [r \in Req |-> 0]
        /\ out       = [r \in Req |-> 0]
        /\ remaining = 0
        /\ consec    = 0

\* One prefill forward: one request's next chunk. The first token is sampled
\* with the last chunk.
PrefillStep(r) ==
    /\ ~Defers
    /\ \/ phase[r] = "prefill"
       \/ phase[r] = "waiting" /\ Chunked = {} /\ Cardinality(Running) < MaxRunning
    /\ chunks'    = [chunks EXCEPT ![r] = @ + 1]
    /\ phase'     = [phase EXCEPT ![r] = IF chunks[r] + 1 = Chunks THEN "decode" ELSE "prefill"]
    /\ out'       = IF chunks[r] + 1 = Chunks THEN [out EXCEPT ![r] = 1] ELSE out
    /\ remaining' = Interval
    /\ consec'    = IF Decodes # {} THEN consec + 1 ELSE 0

\* One decode token for every running decode.
DecodeTokens ==
    /\ out'    = [q \in Req |-> IF phase[q] = "decode" THEN out[q] + 1 ELSE out[q]]
    /\ phase'  = [q \in Req |-> IF phase[q] = "decode" /\ out[q] + 1 >= OutLen
                                THEN "done" ELSE phase[q]]
    /\ consec' = 0
    /\ UNCHANGED chunks

\* No deferral: decode only when no prefill batch can be built.
DecodeStep ==
    /\ ~Defers /\ ~CanPrefill /\ Decodes # {}
    /\ remaining' = IF remaining > 0 THEN 0 ELSE remaining   \* cleared below MinBs
    /\ DecodeTokens

\* Deferred pass: count down, then decode if anything decodes, else idle.
DeferredPass ==
    /\ Defers
    /\ remaining' = remaining - 1
    /\ IF Decodes # {} THEN DecodeTokens
                       ELSE UNCHANGED <<phase, chunks, out, consec>>

Terminated == /\ \A r \in Req : phase[r] = "done"
              /\ UNCHANGED vars

Next == (\E r \in Req : PrefillStep(r)) \/ DecodeStep \/ DeferredPass \/ Terminated

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

---------------------------------------------------------------------------
TypeOK == /\ phase     \in [Req -> {"waiting", "prefill", "decode", "done"}]
          /\ chunks    \in [Req -> 0..Chunks]
          /\ out       \in [Req -> 0..OutLen]
          /\ remaining \in 0..Interval
          /\ consec    \in Nat

\* Safety: one chunked request at a time, running cap respected.
OneChunked == Cardinality(Chunked) <= 1
WithinCap  == Cardinality(Running) <= MaxRunning

\* Latency: running decodes never wait behind more than StallBound prefills.
BoundedDecodeStall == consec <= StallBound

\* Liveness: every request finishes.
AllDone == <>(\A r \in Req : phase[r] = "done")
=============================================================================
