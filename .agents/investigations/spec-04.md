# SPEC-04 · Do eight requests gain from drafts in passes of sixteen rows?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Eight simultaneous requests with MTP, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-26

## Reason

[Issue #224](https://github.com/ddonofrio/lwie/issues/224). With MTP on, eight requests of 10K generated at 127 tokens/s in LWIE and 199 in llama.cpp ([STOCK-03](stock-03.md)). A pass held eight rows, so eight requests carried no drafts. llama.cpp puts five rows of each request in one batch.

## Explanation

| Field | Record |
| --- | --- |
| Observation | `passes_by_rows` of every request shows 1,023 passes of one row and no draft |
| Mechanism | In the matrix units sixteen rows cost little more than eight ([SPEC-03](spec-03.md)), so a second row for each request nearly doubles the tokens of a pass if its draft is right. Drafts made in one read of the head for all requests keep their cost low |
| Prediction | About 230 tokens/s with one draft for each request |
| Control | The same session with the matrix units off, and llama.cpp with its MTP at a depth of four, in mirrored order |
| Invariants | Sessions of fewer than eight sequences keep their passes. With the exact products, the catch-up and drafts of a group equal, bit for bit, those of each sequence alone. In the matrix units the group rounds from five columns on, and only the guesses can change |
| Falsifier | Generation at or under llama.cpp's in any pair, or a reply that leaves the reference |

## Evidence

Revision `25737f4b`, steady testbed, every process accepted, 2026-12-26.

- **Bits of the head.** `group_tails_of_eight_sequences_match_each_sequence_alone` and `d02_paired_draft_tails_keep_lanes_independent_after_unequal_verdicts` pass.
- **Whole steps** at 10,000 tokens, two processes: 50.0 to 50.2 ms with eight rows, and 54.0 with sixteen in both.
- **First choices.** After 512 tokens, 99.90% of 2,048 positions keep the choice of plain steps in passes of sixteen rows, and 99.85% in those of eight.
- **Beside llama.cpp**, eight requests of 10,000 tokens and 1,024 more each. Every reply equals the reference:

| Process | Engine | Request, s | Tokens/s |
| ---: | --- | ---: | ---: |
| 1 | LWIE, wide passes | 91.459 | 235.61 |
| 2 | llama.cpp `7b923e60`, MTP | 123.061 | 199.08 |
| 3 | LWIE, matrix units off | 120.190 | 129.16 |
| 4 | LWIE, matrix units off | 120.054 | 129.29 |
| 5 | llama.cpp `7b923e60`, MTP | 123.095 | 199.09 |
| 6 | LWIE, wide passes | 91.569 | 235.52 |

  LWIE generates 18% faster than llama.cpp and the whole request takes 26% less time.
- **Fewer live requests.** The eight requests do not end together. In the runs above one takes 143 passes, two 306, two about 420 and three 527, because the plan gives it most drafts. The rates include that stretch of seven and fewer. A gate that counted live requests, at `0ff14e7d`, went back to passes of eight columns there: one accepted process fell to 143.1 tokens/s, with equal replies. So the gate counts the session's sequences.
- **Short replies that end one after another**, `0ff14e7d`: eight requests over both texts, of 40 to 208 tokens, give the replies of each request alone. That check ran with the gate on live requests.
- **Limits.** The text is code, where most drafts are right. Prose with eight requests, and two and four requests, have no measurement. The revision allowed wide passes from three sequences on. The engine now asks for a session of eight. The cut of FP16 positions at 65,504 came later too.

## History

- 2026-12-26 · **Confirmed.** Both pairs of processes pass llama.cpp, near the predicted 230 tokens/s.
- 2026-12-26 · Opened with the passes, the plan of drafts and the head's group, untimed.

## Next step

[Issue #232](https://github.com/ddonofrio/lwie/issues/232) times fewer requests and prose, and the plan with the costs that whole steps give: 1.31 and 1.42 plain steps for eight and sixteen columns, where the plan uses 1.18 and 1.35. [Issue #233](https://github.com/ddonofrio/lwie/issues/233) asks for passes past sixteen rows, which hold more drafts for each request.
