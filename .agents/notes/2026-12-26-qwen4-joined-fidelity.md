# Measure the joined Qwen4 engine after long prompts

Date: 2026-12-26

[The report](../../benchmarks/results/qwen4-long-context/README.md#the-joined-engine-and-state_joined) judges the engine with every open piece in one tree, as it is and with `state_joined`. Both pass on the usual texts and after 8,000 and 32,000 tokens.

- **The effect of a form is a mean over replies and prompt rows.** One pair of arms by one route left `state_rounded` open. Each route is still held to the limit alone, because a loss in one can hide in a mean.
- **`score.py` keeps the first choice of each position**, so two arms can be compared with each other and not only with Splash.
- **Splash gives the same dumps to the bit in another session.** A later run can take its agreement with itself from an earlier one, and `forms.py same` checks that.
- **The run does not test the output head as it is used.** `plain_step score` computes every score, and in use the head skips tokens out of reach.
