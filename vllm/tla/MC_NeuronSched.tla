--------------------------- MODULE MC_NeuronSched ---------------------------
(* Model-checking constants for NeuronSched: 4 requests that arrive in any
   order and at any time, 2 chunks and 3 output tokens each. *)
EXTENDS NeuronSched

MCReq     == 1..4
MCNChunks == [r \in MCReq |-> <<2>>]   \* one prefill life: no preemption
MCOutLen  == [r \in MCReq |-> 3]
=============================================================================
