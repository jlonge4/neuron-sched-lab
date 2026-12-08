---------------------- MODULE SGLangNeuronSchedTrace ----------------------
(* Trace validation: replay a run of SGLang's real scheduler (with the
   sglang-neuron hooks) against SGLangNeuronSched. TrLog is the run as a
   sequence of abstract states, one per event (an arrival, or one pass of
   get_next_batch_to_run with its batch result processed; under the overlap
   loop a launch and a result processed are separate events), logged by
   simlab/trace_export.py from the scheduler's own queues and requests.

   Each log entry must follow from the previous one by one Next step of the
   spec, or equal it (a code step the abstraction does not see, such as an
   empty schedule() while finished requests are released). If the code
   takes a step the spec does not allow, no
   TraceNext step is enabled and TLC reports a deadlock; the state it prints
   carries i, the log line that failed. consec is the spec's ghost and is
   not logged. *)
EXTENDS SGLangNeuronSched

CONSTANT TrLog

VARIABLE i

tvars == <<vars, i>>

Logged(j) == /\ phase     = TrLog[j].phase
             /\ chunks    = TrLog[j].chunks
             /\ out       = TrLog[j].out
             /\ life      = TrLog[j].life
             /\ queue     = TrLog[j].queue
             /\ remaining = TrLog[j].remaining
             /\ pending   = TrLog[j].pending
             /\ mid       = TrLog[j].mid

TraceInit == /\ Init
             /\ i = 1
             /\ Logged(1)

TraceStep == /\ i < Len(TrLog)
             /\ i' = i + 1
             /\ phase'     = TrLog[i + 1].phase
             /\ chunks'    = TrLog[i + 1].chunks
             /\ out'       = TrLog[i + 1].out
             /\ life'      = TrLog[i + 1].life
             /\ queue'     = TrLog[i + 1].queue
             /\ remaining' = TrLog[i + 1].remaining
             /\ pending'   = TrLog[i + 1].pending
             /\ mid'       = TrLog[i + 1].mid
             /\ [Next]_vars        \* the logged change is one step of the spec, or none

\* The whole log was replayed: stay here, so TLC reports no deadlock.
TraceEnd == /\ i = Len(TrLog)
            /\ UNCHANGED tvars

TraceNext == TraceStep \/ TraceEnd
=============================================================================
