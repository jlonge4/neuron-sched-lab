------------------------ MODULE MC_SGLangNeuronSched ------------------------
(* Model-checking constants for SGLangNeuronSched: 4 requests that arrive in
   any order and at any time, 2 chunks and 3 output tokens each. *)
EXTENDS SGLangNeuronSched

MCReq     == 1..4
MCNChunks == [r \in MCReq |-> <<2>>]   \* one prefill life: no retraction
MCOutLen  == [r \in MCReq |-> 3]
=============================================================================
