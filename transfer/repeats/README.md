# Record replies that repeat (issue 121, for issue 122)

On the Mac, about 25 minutes alone. Work in a new folder R = /Users/diego/code/lwie/.build/issue-121/repeats.
Change nothing in the evidence folders. Needs 16 GiB of free disk.

1. Start Diego's launch (`serve.sh`, defaults, port 8123) as in benchmarks/results/qwen4-splash-baseline/README.md;
   look for "6614 slots" in its log. `repeats.py generate requests.json R`. Stop the server.
2. `run.sh` beside this file does the rest: `texts`, `capture`, `drafts`, `replay`, `pack`. It scores on the Mac, so only the report has to come back.
3. For K in sampled, greedy: `fidelity.py capture R/K/texts R/K/captures --captures --binary ... --metallib ... --model-root ...`
   (benchmarks/qwen4-fidelity.md), then `drafts.py best R/K/captures`, then delete every logits.f32 in R/K/captures.
4. For K: `dflash.py MODEL INCOAI R/K/texts R/K/captures R/K/incoai`, then
   `draft_lattices.py MODEL INCOAI R/K/texts R/K/captures R/K/incoai R/K/lattice`. Only the CPU works here.
5. Delete the captures.f32 files. Pack R without them as repeats.tgz and give its size and SHA-256.
6. In the same turn, for issue 140: `bash pick-rows.sh > refused-rows.txt` (../../issue-140/wrong-guesses-80/pick-rows.sh, reads one file, a second).
   80 lines, 17,982 bytes, SHA-256 d65672d81c742ae4fda3dbc6b2c6d114ca2311a4d5b47b0c3a0702ba5a1f8b91. Bring it back with the pack.
