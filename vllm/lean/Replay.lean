import MixedSched

/-! Replay a trace of the real scheduler through the Lean model and diff every step.

Trace lines (from `replay_real.py`):
* `C budget thr bs cmax maxRun maxLen`: the configuration (first line);
* `A id pend out`: a request arrives;
* `S k`: the real scheduler's step, followed by `k` lines `R id done n`
  (request, computed tokens before the step, scheduled tokens).

Exit code 0 when every step matches. -/

open MixedSched

def parseNats (ws : List String) : Option (List Nat) := ws.mapM String.toNat?

def showRows (rs : List (Nat × Nat × Nat)) : String :=
  String.intercalate " " (rs.map fun (i, d, n) => s!"{i}@{d}+{n}")

def main (args : List String) : IO UInt32 := do
  let path := args.headD "trace.txt"
  let lines := (← IO.FS.lines path).toList.filter (· ≠ "")
  let some (cl :: rest) := (some lines : Option (List String)) | return 2
  let some [b, t, bs, cm, mr, ml] := parseNats ((cl.splitOn " ").drop 1)
    | IO.eprintln "bad config line"; return 2
  let c : Cfg := ⟨b, t, bs, cm, mr, ml⟩
  let mut s : St := ⟨[], []⟩
  let mut steps := 0
  let mut mixed := 0
  let mut ls := rest
  while true do
    match ls with
    | [] => break
    | l :: tl =>
      ls := tl
      let ws := l.splitOn " "
      match ws with
      | "A" :: xs =>
        let some [i, p, o] := parseNats xs | IO.eprintln s!"bad line {l}"; return 2
        s := arrive s ⟨i, 0, p, o⟩
      | ["S", k] =>
        let k := k.toNat!
        let exp := (ls.take k).filterMap fun r =>
          match parseNats ((r.splitOn " ").drop 1) with
          | some [i, d, n] => some (i, d, n)
          | _ => none
        ls := ls.drop k
        let got := (rows c s).map fun (r, n) => (r.id, r.done, n)
        let key := fun (x : Nat × Nat × Nat) => x.1
        let sortRows := fun (xs : List (Nat × Nat × Nat)) => xs.mergeSort (fun a b => key a ≤ key b)
        if sortRows got != sortRows exp then
          IO.println s!"MISMATCH at step {steps}"
          IO.println s!"  real : {showRows exp}"
          IO.println s!"  model: {showRows got}"
          return 1
        if (got.any fun (i, _, _) => (s.run.find? (·.id = i)).any (·.pre)) &&
           (got.any fun (i, _, _) => (s.run.find? (·.id = i)).any (!·.pre)) ||
           (got.length > 1 && (adm c s).isSome) then
          mixed := mixed + 1
        s := step c s
        steps := steps + 1
      | _ => IO.eprintln s!"bad line {l}"; return 2
  IO.println s!"OK {steps} steps match ({mixed} mixed)"
  return 0
