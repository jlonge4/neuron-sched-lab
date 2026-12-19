------------------------ MODULE MC_NeuronSchedMixed ------------------------
(* Model-checking constants for NeuronSchedMixed: 5 requests that arrive in
   any order and at any time, 2 chunks and 3 output tokens each. *)
EXTENDS NeuronSchedMixed

MCReq     == 1..5
MCNChunks == [r \in MCReq |-> <<2>>]
MCOutLen  == [r \in MCReq |-> 3]
=============================================================================
