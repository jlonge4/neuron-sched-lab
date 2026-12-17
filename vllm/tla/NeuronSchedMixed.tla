------------------------- MODULE NeuronSchedMixed -------------------------
(* Step policy of NeuronScheduler with mixed batching on (vllm-neuron branch
   mixed-fused-attn, vllm_neuron/vllm/core/scheduler.py: mixed_batching and
   mixed_segmented_variants true, mixed_pack_prompts 1).

   Same admission as NeuronSched (can_schedule: the queue head only, the
   running and KV caps, no prefill in running). What changes is step 3:

   * 3.1 mixed: with a prefill in running, its next chunk shares the step
     with the running decodes; no decode is hidden.
   * 3.2 mixed: a new prefill that can be admitted also shares the step with
     the running decodes; no decode is hidden.
   * With no decode running, a prefill step runs alone (the full token budget,
     _mixed_chunk_cap is None), as in NeuronSched.
   * With no prefill possible, a decode step.

   So every step that runs while decodes exist gives each of them a token:
   BoundedDecodeStall holds with StallBound = 0. KV refusal and preemption are
   off (KvRefusal = FALSE in every config of this module).            *)
EXTENDS NeuronSched

\* One chunk of r and one token for every running decode, in one step.
MixedStep(r) ==
    /\ Decodes # {}
    /\ \/ phase[r] = "prefill"
       \/ queue # <<>> /\ Head(queue) = r /\ CanAdmit
    /\ LET last == chunks[r] + 1 = NChunks[r][life[r]]
           out1 == [q \in Req |-> IF phase[q] = "decode" \/ (q = r /\ last)
                                  THEN out[q] + 1 ELSE out[q]]
       IN /\ chunks' = [chunks EXCEPT ![r] = @ + 1]
          /\ out'    = out1
          /\ phase'  = [q \in Req |->
                          IF q = r THEN (IF ~last THEN "prefill"
                                         ELSE IF out1[r] >= OutLen[r] THEN "done" ELSE "decode")
                          ELSE IF phase[q] = "decode" /\ out1[q] >= OutLen[q] THEN "done"
                          ELSE phase[q]]
    /\ queue'  = IF phase[r] = "waiting" THEN Tail(queue) ELSE queue
    /\ UNCHANGED life
    /\ consec' = 0

\* A prefill step runs alone only when no decode is running.
LonePrefill(r) == Decodes = {} /\ PrefillStep(r)

MixedNext == \/ \E r \in Req : Arrive(r) \/ LonePrefill(r) \/ MixedStep(r)
             \/ DecodeStep
             \/ Terminated

MixedSpec == Init /\ [][MixedNext]_vars /\ WF_vars(MixedNext)

\* Every step that runs a prefill chunk while decodes exist gives each of them a token.
NoDecodeLeftOut == [][(\E r \in Req : chunks'[r] # chunks[r]) /\ Decodes # {}
                      => \A q \in Decodes : out'[q] = out[q] + 1]_vars
=============================================================================
